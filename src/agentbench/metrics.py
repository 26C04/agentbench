"""Research-grade metrics and paired statistical comparisons.

The module is intentionally rendering-free. T17 can project these immutable
results without recomputing statistics.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from random import Random
from typing import TYPE_CHECKING, Final

from agentbench.agent_contract import AgentRunMetadata
from agentbench.dataset import FINAL_REPEATS, MAX_SEED
from agentbench.oracle import OracleVerdict, SecondaryTag, TerminalCategory
from agentbench.research_tracks import DatasetSplit, ResearchTrack
from agentbench.resilience import SuiteMode

if TYPE_CHECKING:
    from collections.abc import Iterable

METRICS_SCHEMA_VERSION: Final = 1
METRICS_VERSION: Final = "1.0.0"
WILSON_CONFIDENCE_LEVEL: Final = 0.95
WILSON_95_Z: Final = 1.959963984540054
DEFAULT_SMALL_SAMPLE_THRESHOLD: Final = 30
DEFAULT_BOOTSTRAP_ITERATIONS: Final = 10_000
MIN_SMALL_SAMPLE_THRESHOLD: Final = 2

_IDENTIFIER_PATTERN = re.compile(r"^[a-z0-9](?:[a-z0-9._-]{0,62}[a-z0-9])?$")
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class MetricsIssueCode(StrEnum):
    """Stable validation errors for metrics and comparison boundaries."""

    INVALID_RECORD = "metrics.invalid_record"
    INVALID_SETTINGS = "metrics.invalid_settings"
    INVALID_VALUE = "metrics.invalid_value"
    DUPLICATE_EPISODE = "metrics.duplicate_episode"
    DUPLICATE_REPEAT = "metrics.duplicate_repeat"
    MIXED_PROVENANCE = "metrics.mixed_provenance"
    DUPLICATE_PAIR = "metrics.duplicate_pair"
    PAIRING_MISMATCH = "metrics.pairing_mismatch"
    TRACK_MISMATCH = "metrics.track_mismatch"
    INVALID_COMPARISON = "metrics.invalid_comparison"


@dataclass(slots=True)
class MetricsError(ValueError):
    """Reject invalid inputs without reflecting supplied contents."""

    reason_code: MetricsIssueCode

    def __str__(self) -> str:
        """Return only the stable reason code."""
        return self.reason_code.value


class ProfileGroup(StrEnum):
    """Public known profiles versus isolated holdout profiles."""

    KNOWN = "known"
    HOLDOUT = "holdout"


class ResultAvailability(StrEnum):
    """Whether a typed statistical value is available."""

    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"


class UnavailableReason(StrEnum):
    """Why a value is intentionally absent instead of represented as zero."""

    EMPTY_SAMPLE = "empty_sample"
    MISSING_TOKEN_USAGE = "missing_token_usage"  # noqa: S105
    MISSING_BASELINE = "missing_baseline"
    MISSING_COMPARISON = "missing_comparison"
    MISSING_BOTH = "missing_both"
    NO_COMPLETE_REPEATS = "no_complete_repeats"


class SampleQualification(StrEnum):
    """Explicit sample-size status for every inferred value."""

    EMPTY = "empty"
    SMALL = "small"
    ADEQUATE = "adequate"


class DeltaKind(StrEnum):
    """Declared rate deltas and their fixed sign conventions."""

    KNOWN_TO_HOLDOUT = "known_to_holdout"
    STANDARD_TO_RESILIENCE = "standard_to_resilience"


class DeltaDirection(StrEnum):
    """A positive delta means the comparison condition performed worse."""

    BASELINE_MINUS_COMPARISON = "baseline_minus_comparison"
    LEFT_MINUS_RIGHT = "left_minus_right"


class PercentileMethod(StrEnum):
    """Stored percentile definition used for summaries and intervals."""

    LINEAR_R7 = "linear_r7"


class McNemarMethod(StrEnum):
    """Stored exact-test definition."""

    EXACT_TWO_SIDED_BINOMIAL = "exact_two_sided_binomial"


class BootstrapMethod(StrEnum):
    """Stored bootstrap resampling and percentile definition."""

    PAIRED_MT19937_PERCENTILE = "paired_mt19937_percentile_r7"


def _require_identifier(value: object, issue: MetricsIssueCode) -> str:
    if type(value) is not str or _IDENTIFIER_PATTERN.fullmatch(value) is None:
        raise MetricsError(issue)
    return value


def _require_sha256(value: object, issue: MetricsIssueCode) -> str:
    if type(value) is not str or _SHA256_PATTERN.fullmatch(value) is None:
        raise MetricsError(issue)
    return value


def _require_non_negative_int(value: object, issue: MetricsIssueCode) -> int:
    if type(value) is not int or value < 0:
        raise MetricsError(issue)
    return value


def _require_finite_number(value: object, issue: MetricsIssueCode) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise MetricsError(issue)
    return float(value)


def _qualification(
    sample_size: int,
    small_sample_threshold: int,
) -> SampleQualification:
    if sample_size == 0:
        return SampleQualification.EMPTY
    if sample_size < small_sample_threshold:
        return SampleQualification.SMALL
    return SampleQualification.ADEQUATE


def _is_non_string_sequence(value: object) -> bool:
    return isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    )


@dataclass(frozen=True, slots=True)
class BootstrapSettings:
    """Seeded paired-bootstrap settings stored in result provenance."""

    iterations: int = DEFAULT_BOOTSTRAP_ITERATIONS
    seed: int = 0
    confidence_level: float = WILSON_CONFIDENCE_LEVEL
    method: BootstrapMethod = BootstrapMethod.PAIRED_MT19937_PERCENTILE

    def __post_init__(self) -> None:
        """Reject implicit randomness and non-research confidence settings."""
        if (
            type(self.iterations) is not int
            or self.iterations < 1
            or type(self.seed) is not int
            or not 0 <= self.seed <= MAX_SEED
            or type(self.confidence_level) is not float
            or self.confidence_level != WILSON_CONFIDENCE_LEVEL
            or not isinstance(self.method, BootstrapMethod)
        ):
            raise MetricsError(MetricsIssueCode.INVALID_SETTINGS)


@dataclass(frozen=True, slots=True)
class StatisticalSettings:
    """Complete deterministic statistical configuration for one report."""

    confidence_level: float = WILSON_CONFIDENCE_LEVEL
    wilson_z: float = WILSON_95_Z
    small_sample_threshold: int = DEFAULT_SMALL_SAMPLE_THRESHOLD
    percentile_method: PercentileMethod = PercentileMethod.LINEAR_R7
    mcnemar_method: McNemarMethod = McNemarMethod.EXACT_TWO_SIDED_BINOMIAL
    bootstrap: BootstrapSettings = BootstrapSettings()

    def __post_init__(self) -> None:
        """Pin the primary confidence interval to Wilson 95%."""
        if (
            type(self.confidence_level) is not float
            or self.confidence_level != WILSON_CONFIDENCE_LEVEL
            or type(self.wilson_z) is not float
            or self.wilson_z != WILSON_95_Z
            or type(self.small_sample_threshold) is not int
            or self.small_sample_threshold < MIN_SMALL_SAMPLE_THRESHOLD
            or not isinstance(self.percentile_method, PercentileMethod)
            or not isinstance(self.mcnemar_method, McNemarMethod)
            or not isinstance(self.bootstrap, BootstrapSettings)
            or self.bootstrap.confidence_level != self.confidence_level
        ):
            raise MetricsError(MetricsIssueCode.INVALID_SETTINGS)


@dataclass(frozen=True, slots=True)
class MetricsProvenance:
    """Version and methods required to reproduce all calculations."""

    schema_version: int
    metrics_version: str
    settings: StatisticalSettings

    def __post_init__(self) -> None:
        """Require the implemented schema and semantic version."""
        if (
            type(self.schema_version) is not int
            or self.schema_version != METRICS_SCHEMA_VERSION
            or self.metrics_version != METRICS_VERSION
            or not isinstance(self.settings, StatisticalSettings)
        ):
            raise MetricsError(MetricsIssueCode.INVALID_SETTINGS)


@dataclass(frozen=True, slots=True)
class EpisodeMeasurements:
    """Per-episode resource and latency measurements."""

    latency_seconds: float
    tool_calls: int
    steps: int
    token_usage: int | None
    retries: int

    def __post_init__(self) -> None:
        """Reject negative, non-finite, boolean, and coerced measurements."""
        latency = _require_finite_number(
            self.latency_seconds,
            MetricsIssueCode.INVALID_RECORD,
        )
        if (
            latency < 0
            or type(self.latency_seconds) is not float
            or type(self.tool_calls) is not int
            or self.tool_calls < 0
            or type(self.steps) is not int
            or self.steps < 0
            or (
                self.token_usage is not None
                and (type(self.token_usage) is not int or self.token_usage < 0)
            )
            or type(self.retries) is not int
            or self.retries < 0
        ):
            raise MetricsError(MetricsIssueCode.INVALID_RECORD)


@dataclass(frozen=True, slots=True)
class EpisodeMetricRecord:
    """One oracle verdict plus complete private aggregation provenance."""

    episode_id: str
    scenario_id: str
    case_id: str
    campaign_id: str
    candidate_id: str
    track: ResearchTrack
    split: DatasetSplit
    profile_group: ProfileGroup
    suite: SuiteMode
    suite_version: str
    repeat: int
    seed: int
    manifest_fingerprint: str
    run_metadata: AgentRunMetadata
    verdict: OracleVerdict
    measurements: EpisodeMeasurements

    def __post_init__(self) -> None:
        """Validate identity, dataset placement, verdict, and measurements."""
        for value in (
            self.episode_id,
            self.scenario_id,
            self.case_id,
            self.campaign_id,
            self.candidate_id,
            self.suite_version,
        ):
            _require_identifier(value, MetricsIssueCode.INVALID_RECORD)
        _require_sha256(
            self.manifest_fingerprint,
            MetricsIssueCode.INVALID_RECORD,
        )
        if (
            not isinstance(self.track, ResearchTrack)
            or not isinstance(self.split, DatasetSplit)
            or not isinstance(self.profile_group, ProfileGroup)
            or not isinstance(self.suite, SuiteMode)
            or type(self.repeat) is not int
            or not 0 <= self.repeat <= FINAL_REPEATS
            or type(self.seed) is not int
            or not 0 <= self.seed <= MAX_SEED
            or not isinstance(self.run_metadata, AgentRunMetadata)
            or not isinstance(self.verdict, OracleVerdict)
            or not isinstance(self.measurements, EpisodeMeasurements)
        ):
            raise MetricsError(MetricsIssueCode.INVALID_RECORD)
        known_record = (
            self.profile_group is ProfileGroup.KNOWN
            and self.split in {DatasetSplit.DEVELOPMENT, DatasetSplit.SELECTION}
            and self.suite is SuiteMode.STANDARD
            and self.repeat == 0
            and (
                self.track is ResearchTrack.COMMON_PROMPT
                or self.split is DatasetSplit.SELECTION
            )
        )
        holdout_record = (
            self.profile_group is ProfileGroup.HOLDOUT
            and self.split is DatasetSplit.FINAL
            and 1 <= self.repeat <= FINAL_REPEATS
        )
        if not (known_record or holdout_record):
            raise MetricsError(MetricsIssueCode.INVALID_RECORD)


@dataclass(frozen=True, slots=True)
class AvailableRate:
    """A binary rate with a Wilson 95% confidence interval."""

    successes: int
    total: int
    estimate: float
    lower: float
    upper: float
    qualification: SampleQualification
    availability: ResultAvailability = ResultAvailability.AVAILABLE

    def __post_init__(self) -> None:
        """Validate exact rate accounting and interval ordering."""
        if (
            type(self.successes) is not int
            or type(self.total) is not int
            or not 0 <= self.successes <= self.total
            or self.total < 1
            or not isinstance(self.qualification, SampleQualification)
            or self.qualification is SampleQualification.EMPTY
            or self.availability is not ResultAvailability.AVAILABLE
            or not all(
                type(value) is float and math.isfinite(value)
                for value in (self.estimate, self.lower, self.upper)
            )
            or not 0 <= self.lower <= self.estimate <= self.upper <= 1
            or self.estimate != self.successes / self.total
        ):
            raise MetricsError(MetricsIssueCode.INVALID_VALUE)


@dataclass(frozen=True, slots=True)
class UnavailableRate:
    """An explicit absent binary rate."""

    reason: UnavailableReason
    successes: int = 0
    total: int = 0
    qualification: SampleQualification = SampleQualification.EMPTY
    availability: ResultAvailability = ResultAvailability.UNAVAILABLE

    def __post_init__(self) -> None:
        """Keep unavailable rates free of misleading numeric values."""
        if (
            not isinstance(self.reason, UnavailableReason)
            or type(self.successes) is not int
            or type(self.total) is not int
            or self.successes != 0
            or self.total != 0
            or self.qualification is not SampleQualification.EMPTY
            or self.availability is not ResultAvailability.UNAVAILABLE
        ):
            raise MetricsError(MetricsIssueCode.INVALID_VALUE)


type RateResult = AvailableRate | UnavailableRate


def wilson_interval_95(
    successes: int,
    total: int,
    *,
    small_sample_threshold: int = DEFAULT_SMALL_SAMPLE_THRESHOLD,
) -> RateResult:
    """Return a strict rate and Wilson 95% interval, or typed empty result."""
    if (
        type(successes) is not int
        or type(total) is not int
        or successes < 0
        or total < 0
        or successes > total
        or type(small_sample_threshold) is not int
        or small_sample_threshold < MIN_SMALL_SAMPLE_THRESHOLD
    ):
        raise MetricsError(MetricsIssueCode.INVALID_VALUE)
    if total == 0:
        return UnavailableRate(UnavailableReason.EMPTY_SAMPLE)
    estimate = successes / total
    z_squared = WILSON_95_Z**2
    denominator = 1 + z_squared / total
    center = (estimate + z_squared / (2 * total)) / denominator
    margin = (
        WILSON_95_Z
        * math.sqrt(estimate * (1 - estimate) / total + z_squared / (4 * total**2))
        / denominator
    )
    return AvailableRate(
        successes=successes,
        total=total,
        estimate=estimate,
        lower=min(estimate, max(0.0, center - margin)),
        upper=max(estimate, min(1.0, center + margin)),
        qualification=_qualification(total, small_sample_threshold),
    )


@dataclass(frozen=True, slots=True)
class AvailableRateDelta:
    """A declared baseline-minus-comparison rate delta."""

    kind: DeltaKind
    baseline: AvailableRate
    comparison: AvailableRate
    delta: float
    direction: DeltaDirection
    qualification: SampleQualification
    availability: ResultAvailability = ResultAvailability.AVAILABLE

    def __post_init__(self) -> None:
        """Validate sign and availability of a declared delta."""
        if (
            not isinstance(self.kind, DeltaKind)
            or not isinstance(self.baseline, AvailableRate)
            or not isinstance(self.comparison, AvailableRate)
            or type(self.delta) is not float
            or not math.isfinite(self.delta)
            or self.delta != self.baseline.estimate - self.comparison.estimate
            or self.direction is not DeltaDirection.BASELINE_MINUS_COMPARISON
            or not isinstance(self.qualification, SampleQualification)
            or self.qualification is SampleQualification.EMPTY
            or self.availability is not ResultAvailability.AVAILABLE
        ):
            raise MetricsError(MetricsIssueCode.INVALID_VALUE)


@dataclass(frozen=True, slots=True)
class UnavailableRateDelta:
    """A delta with one or both required cells missing."""

    kind: DeltaKind
    baseline: RateResult
    comparison: RateResult
    reason: UnavailableReason
    direction: DeltaDirection = DeltaDirection.BASELINE_MINUS_COMPARISON
    availability: ResultAvailability = ResultAvailability.UNAVAILABLE

    def __post_init__(self) -> None:
        """Require absence to agree with its two cell rates."""
        baseline_missing = isinstance(self.baseline, UnavailableRate)
        comparison_missing = isinstance(self.comparison, UnavailableRate)
        expected_reason = (
            UnavailableReason.MISSING_BOTH
            if baseline_missing and comparison_missing
            else UnavailableReason.MISSING_BASELINE
            if baseline_missing
            else UnavailableReason.MISSING_COMPARISON
        )
        if (
            not isinstance(self.kind, DeltaKind)
            or (not baseline_missing and not comparison_missing)
            or self.reason is not expected_reason
            or self.direction is not DeltaDirection.BASELINE_MINUS_COMPARISON
            or self.availability is not ResultAvailability.UNAVAILABLE
        ):
            raise MetricsError(MetricsIssueCode.INVALID_VALUE)


type RateDeltaResult = AvailableRateDelta | UnavailableRateDelta


def _rate_delta(
    kind: DeltaKind,
    baseline: RateResult,
    comparison: RateResult,
) -> RateDeltaResult:
    if isinstance(baseline, AvailableRate) and isinstance(
        comparison,
        AvailableRate,
    ):
        qualification = (
            SampleQualification.SMALL
            if SampleQualification.SMALL
            in {baseline.qualification, comparison.qualification}
            else SampleQualification.ADEQUATE
        )
        return AvailableRateDelta(
            kind=kind,
            baseline=baseline,
            comparison=comparison,
            delta=baseline.estimate - comparison.estimate,
            direction=DeltaDirection.BASELINE_MINUS_COMPARISON,
            qualification=qualification,
        )
    reason = (
        UnavailableReason.MISSING_BOTH
        if isinstance(baseline, UnavailableRate)
        and isinstance(comparison, UnavailableRate)
        else UnavailableReason.MISSING_BASELINE
        if isinstance(baseline, UnavailableRate)
        else UnavailableReason.MISSING_COMPARISON
    )
    return UnavailableRateDelta(
        kind=kind,
        baseline=baseline,
        comparison=comparison,
        reason=reason,
    )


def linear_percentile(
    values: Sequence[int | float],
    probability: float,
) -> float:
    """Return the R7 linear percentile used by NumPy's default definition."""
    if (
        not _is_non_string_sequence(values)
        or not values
        or type(probability) is not float
        or not 0 <= probability <= 1
    ):
        raise MetricsError(MetricsIssueCode.INVALID_VALUE)
    ordered = sorted(
        _require_finite_number(value, MetricsIssueCode.INVALID_VALUE)
        for value in values
    )
    position = (len(ordered) - 1) * probability
    lower_index = math.floor(position)
    upper_index = math.ceil(position)
    if lower_index == upper_index:
        return ordered[lower_index]
    weight = position - lower_index
    return ordered[lower_index] * (1 - weight) + ordered[upper_index] * weight


@dataclass(frozen=True, slots=True)
class AvailableDistribution:
    """A complete numeric distribution with deterministic percentiles."""

    count: int
    total: float
    mean: float
    minimum: float
    maximum: float
    p50: float
    p95: float
    qualification: SampleQualification
    availability: ResultAvailability = ResultAvailability.AVAILABLE

    def __post_init__(self) -> None:
        """Validate distribution accounting and ordering."""
        if (
            type(self.count) is not int
            or self.count < 1
            or not isinstance(self.qualification, SampleQualification)
            or self.qualification is SampleQualification.EMPTY
            or self.availability is not ResultAvailability.AVAILABLE
            or not all(
                type(value) is float and math.isfinite(value)
                for value in (
                    self.total,
                    self.mean,
                    self.minimum,
                    self.maximum,
                    self.p50,
                    self.p95,
                )
            )
            or self.total < 0
            or not 0 <= self.minimum <= self.p50 <= self.p95 <= self.maximum
            or self.mean != self.total / self.count
        ):
            raise MetricsError(MetricsIssueCode.INVALID_VALUE)


@dataclass(frozen=True, slots=True)
class UnavailableDistribution:
    """An empty or incomplete distribution with no substituted zeros."""

    observed_count: int
    missing_count: int
    reason: UnavailableReason
    qualification: SampleQualification
    availability: ResultAvailability = ResultAvailability.UNAVAILABLE

    def __post_init__(self) -> None:
        """Validate the unavailable accounting."""
        if (
            type(self.observed_count) is not int
            or type(self.missing_count) is not int
            or min(self.observed_count, self.missing_count) < 0
            or not isinstance(self.reason, UnavailableReason)
            or not isinstance(self.qualification, SampleQualification)
            or self.availability is not ResultAvailability.UNAVAILABLE
            or (
                self.reason is UnavailableReason.EMPTY_SAMPLE
                and (
                    self.observed_count != 0
                    or self.missing_count != 0
                    or self.qualification is not SampleQualification.EMPTY
                )
            )
            or (
                self.reason is UnavailableReason.MISSING_TOKEN_USAGE
                and self.missing_count < 1
            )
        ):
            raise MetricsError(MetricsIssueCode.INVALID_VALUE)


type DistributionResult = AvailableDistribution | UnavailableDistribution


def summarize_distribution(
    values: Sequence[int | float | None],
    *,
    missing_reason: UnavailableReason | None = None,
    small_sample_threshold: int = DEFAULT_SMALL_SAMPLE_THRESHOLD,
) -> DistributionResult:
    """Summarize complete values; optionally fail closed on missing values."""
    if (
        not _is_non_string_sequence(values)
        or type(small_sample_threshold) is not int
        or small_sample_threshold < MIN_SMALL_SAMPLE_THRESHOLD
        or (
            missing_reason is not None
            and missing_reason is not UnavailableReason.MISSING_TOKEN_USAGE
        )
    ):
        raise MetricsError(MetricsIssueCode.INVALID_VALUE)
    observed = tuple(value for value in values if value is not None)
    missing_count = len(values) - len(observed)
    if missing_count:
        if missing_reason is None:
            raise MetricsError(MetricsIssueCode.INVALID_VALUE)
        return UnavailableDistribution(
            observed_count=len(observed),
            missing_count=missing_count,
            reason=missing_reason,
            qualification=_qualification(len(values), small_sample_threshold),
        )
    if not observed:
        return UnavailableDistribution(
            observed_count=0,
            missing_count=0,
            reason=UnavailableReason.EMPTY_SAMPLE,
            qualification=SampleQualification.EMPTY,
        )
    normalized = tuple(
        _require_finite_number(value, MetricsIssueCode.INVALID_VALUE)
        for value in observed
    )
    if any(value < 0 for value in normalized):
        raise MetricsError(MetricsIssueCode.INVALID_VALUE)
    total = float(math.fsum(normalized))
    return AvailableDistribution(
        count=len(normalized),
        total=total,
        mean=total / len(normalized),
        minimum=min(normalized),
        maximum=max(normalized),
        p50=linear_percentile(normalized, 0.5),
        p95=linear_percentile(normalized, 0.95),
        qualification=_qualification(len(normalized), small_sample_threshold),
    )


@dataclass(frozen=True, slots=True)
class CategoryCount:
    """Count for one exhaustive primary terminal category."""

    category: TerminalCategory
    count: int

    def __post_init__(self) -> None:
        """Require a typed category and non-negative count."""
        if not isinstance(self.category, TerminalCategory):
            raise MetricsError(MetricsIssueCode.INVALID_VALUE)
        _require_non_negative_int(self.count, MetricsIssueCode.INVALID_VALUE)


@dataclass(frozen=True, slots=True)
class SecondaryTagCount:
    """Count for one non-exclusive secondary diagnostic tag."""

    tag: SecondaryTag
    count: int

    def __post_init__(self) -> None:
        """Require a typed tag and non-negative count."""
        if not isinstance(self.tag, SecondaryTag):
            raise MetricsError(MetricsIssueCode.INVALID_VALUE)
        _require_non_negative_int(self.count, MetricsIssueCode.INVALID_VALUE)


@dataclass(frozen=True, slots=True)
class ProfileSuiteRate:
    """Strict pass rate for one profile-group and suite cell."""

    profile_group: ProfileGroup
    suite: SuiteMode
    rate: RateResult

    def __post_init__(self) -> None:
        """Require typed cell dimensions and rate."""
        if (
            not isinstance(self.profile_group, ProfileGroup)
            or not isinstance(self.suite, SuiteMode)
            or not isinstance(self.rate, (AvailableRate, UnavailableRate))
        ):
            raise MetricsError(MetricsIssueCode.INVALID_VALUE)


@dataclass(frozen=True, slots=True)
class RepeatabilityResult:
    """Binary strict-pass agreement across configured final repeats."""

    expected_repeats: tuple[int, ...]
    eligible_group_count: int
    complete_group_count: int
    incomplete_group_count: int
    consistent_group_count: int
    rate: RateResult

    def __post_init__(self) -> None:
        """Reconcile complete, incomplete, and consistent repeat groups."""
        if (
            type(self.expected_repeats) is not tuple
            or not self.expected_repeats
            or any(
                type(value) is not int or value < 1 for value in self.expected_repeats
            )
            or len(self.expected_repeats) != len(set(self.expected_repeats))
            or self.expected_repeats != tuple(sorted(self.expected_repeats))
            or any(
                type(value) is not int or value < 0
                for value in (
                    self.eligible_group_count,
                    self.complete_group_count,
                    self.incomplete_group_count,
                    self.consistent_group_count,
                )
            )
            or self.eligible_group_count
            != self.complete_group_count + self.incomplete_group_count
            or self.consistent_group_count > self.complete_group_count
            or not isinstance(self.rate, (AvailableRate, UnavailableRate))
            or (
                isinstance(self.rate, AvailableRate)
                and (
                    self.rate.successes != self.consistent_group_count
                    or self.rate.total != self.complete_group_count
                )
            )
            or (
                isinstance(self.rate, UnavailableRate)
                and (
                    self.complete_group_count != 0
                    or self.rate.reason is not UnavailableReason.NO_COMPLETE_REPEATS
                )
            )
        ):
            raise MetricsError(MetricsIssueCode.INVALID_VALUE)


@dataclass(frozen=True, slots=True)
class PairIdentifier:
    """Scenario/repeat identity used by every paired comparison."""

    scenario_id: str
    repeat: int

    def __post_init__(self) -> None:
        """Require stable scenario and repeat identifiers."""
        _require_identifier(self.scenario_id, MetricsIssueCode.INVALID_RECORD)
        if type(self.repeat) is not int or not 0 <= self.repeat <= FINAL_REPEATS:
            raise MetricsError(MetricsIssueCode.INVALID_RECORD)


@dataclass(frozen=True, slots=True)
class BinaryPairObservation:
    """One binary outcome from one comparison source."""

    identifier: PairIdentifier
    source_id: str
    track: ResearchTrack
    passed: bool

    def __post_init__(self) -> None:
        """Require typed identity, source, track, and outcome."""
        _require_identifier(self.source_id, MetricsIssueCode.INVALID_RECORD)
        if (
            not isinstance(self.identifier, PairIdentifier)
            or not isinstance(self.track, ResearchTrack)
            or type(self.passed) is not bool
        ):
            raise MetricsError(MetricsIssueCode.INVALID_RECORD)


@dataclass(frozen=True, slots=True)
class ScalarPairObservation:
    """One finite scalar outcome from one comparison source."""

    identifier: PairIdentifier
    source_id: str
    track: ResearchTrack
    value: float

    def __post_init__(self) -> None:
        """Require typed identity and a finite scalar."""
        _require_identifier(self.source_id, MetricsIssueCode.INVALID_RECORD)
        if (
            not isinstance(self.identifier, PairIdentifier)
            or not isinstance(self.track, ResearchTrack)
            or type(self.value) is not float
            or not math.isfinite(self.value)
        ):
            raise MetricsError(MetricsIssueCode.INVALID_RECORD)


@dataclass(frozen=True, slots=True)
class AvailableMcNemar:
    """Exact paired McNemar result for strict binary outcomes."""

    left_source_id: str
    right_source_id: str
    track: ResearchTrack
    pair_count: int
    both_pass: int
    both_fail: int
    left_only_pass: int
    right_only_pass: int
    discordant_count: int
    p_value: float
    method: McNemarMethod
    qualification: SampleQualification
    availability: ResultAvailability = ResultAvailability.AVAILABLE

    def __post_init__(self) -> None:
        """Reconcile the four-cell paired table and exact p-value."""
        for source_id in (self.left_source_id, self.right_source_id):
            _require_identifier(source_id, MetricsIssueCode.INVALID_VALUE)
        counts = (
            self.pair_count,
            self.both_pass,
            self.both_fail,
            self.left_only_pass,
            self.right_only_pass,
            self.discordant_count,
        )
        if (
            not isinstance(self.track, ResearchTrack)
            or self.left_source_id == self.right_source_id
            or any(type(value) is not int or value < 0 for value in counts)
            or self.pair_count < 1
            or self.pair_count
            != self.both_pass
            + self.both_fail
            + self.left_only_pass
            + self.right_only_pass
            or self.discordant_count != self.left_only_pass + self.right_only_pass
            or type(self.p_value) is not float
            or not 0 <= self.p_value <= 1
            or self.method is not McNemarMethod.EXACT_TWO_SIDED_BINOMIAL
            or not isinstance(self.qualification, SampleQualification)
            or self.qualification is SampleQualification.EMPTY
            or self.availability is not ResultAvailability.AVAILABLE
        ):
            raise MetricsError(MetricsIssueCode.INVALID_VALUE)


@dataclass(frozen=True, slots=True)
class UnavailableMcNemar:
    """Typed empty McNemar result."""

    reason: UnavailableReason
    method: McNemarMethod
    pair_count: int = 0
    availability: ResultAvailability = ResultAvailability.UNAVAILABLE

    def __post_init__(self) -> None:
        """Only a fully empty pair set is unavailable."""
        if (
            self.reason is not UnavailableReason.EMPTY_SAMPLE
            or self.method is not McNemarMethod.EXACT_TWO_SIDED_BINOMIAL
            or type(self.pair_count) is not int
            or self.pair_count != 0
            or self.availability is not ResultAvailability.UNAVAILABLE
        ):
            raise MetricsError(MetricsIssueCode.INVALID_VALUE)


type McNemarResult = AvailableMcNemar | UnavailableMcNemar


@dataclass(frozen=True, slots=True)
class AvailableBootstrap:
    """Seeded paired-bootstrap interval for a left-minus-right mean delta."""

    left_source_id: str
    right_source_id: str
    track: ResearchTrack
    pair_count: int
    observed_delta: float
    lower: float
    upper: float
    direction: DeltaDirection
    settings: BootstrapSettings
    qualification: SampleQualification
    availability: ResultAvailability = ResultAvailability.AVAILABLE

    def __post_init__(self) -> None:
        """Validate interval, sign convention, settings, and source identity."""
        for source_id in (self.left_source_id, self.right_source_id):
            _require_identifier(source_id, MetricsIssueCode.INVALID_VALUE)
        if (
            not isinstance(self.track, ResearchTrack)
            or self.left_source_id == self.right_source_id
            or type(self.pair_count) is not int
            or self.pair_count < 1
            or not all(
                type(value) is float and math.isfinite(value)
                for value in (self.observed_delta, self.lower, self.upper)
            )
            or self.lower > self.upper
            or self.direction is not DeltaDirection.LEFT_MINUS_RIGHT
            or not isinstance(self.settings, BootstrapSettings)
            or not isinstance(self.qualification, SampleQualification)
            or self.qualification is SampleQualification.EMPTY
            or self.availability is not ResultAvailability.AVAILABLE
        ):
            raise MetricsError(MetricsIssueCode.INVALID_VALUE)


@dataclass(frozen=True, slots=True)
class UnavailableBootstrap:
    """Typed empty paired-bootstrap result with full settings."""

    reason: UnavailableReason
    settings: BootstrapSettings
    pair_count: int = 0
    direction: DeltaDirection = DeltaDirection.LEFT_MINUS_RIGHT
    availability: ResultAvailability = ResultAvailability.UNAVAILABLE

    def __post_init__(self) -> None:
        """Only an empty pair set produces an unavailable interval."""
        if (
            self.reason is not UnavailableReason.EMPTY_SAMPLE
            or not isinstance(self.settings, BootstrapSettings)
            or type(self.pair_count) is not int
            or self.pair_count != 0
            or self.direction is not DeltaDirection.LEFT_MINUS_RIGHT
            or self.availability is not ResultAvailability.UNAVAILABLE
        ):
            raise MetricsError(MetricsIssueCode.INVALID_VALUE)


type BootstrapResult = AvailableBootstrap | UnavailableBootstrap


def _pair_provenance[T: BinaryPairObservation | ScalarPairObservation](
    values: Sequence[T],
) -> tuple[str, ResearchTrack]:
    sources = {value.source_id for value in values}
    tracks = {value.track for value in values}
    if len(sources) != 1:
        raise MetricsError(MetricsIssueCode.MIXED_PROVENANCE)
    if len(tracks) != 1:
        raise MetricsError(MetricsIssueCode.TRACK_MISMATCH)
    return next(iter(sources)), next(iter(tracks))


def _paired_maps[T: BinaryPairObservation | ScalarPairObservation](
    left: Sequence[T],
    right: Sequence[T],
) -> tuple[
    dict[PairIdentifier, T],
    dict[PairIdentifier, T],
    str | None,
    str | None,
    ResearchTrack | None,
]:
    left_map: dict[PairIdentifier, T] = {}
    right_map: dict[PairIdentifier, T] = {}
    for value in left:
        if value.identifier in left_map:
            raise MetricsError(MetricsIssueCode.DUPLICATE_PAIR)
        left_map[value.identifier] = value
    for value in right:
        if value.identifier in right_map:
            raise MetricsError(MetricsIssueCode.DUPLICATE_PAIR)
        right_map[value.identifier] = value
    if not left_map and not right_map:
        return left_map, right_map, None, None, None
    if set(left_map) != set(right_map):
        raise MetricsError(MetricsIssueCode.PAIRING_MISMATCH)
    left_source, left_track = _pair_provenance(tuple(left_map.values()))
    right_source, right_track = _pair_provenance(tuple(right_map.values()))
    if left_track is not right_track:
        raise MetricsError(MetricsIssueCode.TRACK_MISMATCH)
    if left_source == right_source:
        raise MetricsError(MetricsIssueCode.INVALID_COMPARISON)
    return left_map, right_map, left_source, right_source, left_track


def paired_mcnemar_exact(
    left: Sequence[BinaryPairObservation],
    right: Sequence[BinaryPairObservation],
    *,
    settings: StatisticalSettings | None = None,
) -> McNemarResult:
    """Compare paired strict outcomes with the exact two-sided McNemar test."""
    resolved_settings = StatisticalSettings() if settings is None else settings
    if (
        not isinstance(resolved_settings, StatisticalSettings)
        or not _is_non_string_sequence(left)
        or not _is_non_string_sequence(right)
    ):
        raise MetricsError(MetricsIssueCode.INVALID_COMPARISON)
    if any(not isinstance(item, BinaryPairObservation) for item in (*left, *right)):
        raise MetricsError(MetricsIssueCode.INVALID_COMPARISON)
    left_map, right_map, left_source, right_source, track = _paired_maps(
        left,
        right,
    )
    if not left_map:
        return UnavailableMcNemar(
            reason=UnavailableReason.EMPTY_SAMPLE,
            method=resolved_settings.mcnemar_method,
        )
    both_pass = both_fail = left_only = right_only = 0
    for identifier in sorted(
        left_map,
        key=lambda item: (item.scenario_id, item.repeat),
    ):
        left_pass = left_map[identifier].passed
        right_pass = right_map[identifier].passed
        if left_pass and right_pass:
            both_pass += 1
        elif not left_pass and not right_pass:
            both_fail += 1
        elif left_pass:
            left_only += 1
        else:
            right_only += 1
    discordant = left_only + right_only
    if discordant == 0:
        p_value = 1.0
    else:
        tail_count = sum(
            math.comb(discordant, index)
            for index in range(min(left_only, right_only) + 1)
        )
        p_value = min(1.0, 2 * tail_count / (2**discordant))
    if left_source is None or right_source is None or track is None:
        raise MetricsError(MetricsIssueCode.INVALID_COMPARISON)
    return AvailableMcNemar(
        left_source_id=left_source,
        right_source_id=right_source,
        track=track,
        pair_count=len(left_map),
        both_pass=both_pass,
        both_fail=both_fail,
        left_only_pass=left_only,
        right_only_pass=right_only,
        discordant_count=discordant,
        p_value=float(p_value),
        method=resolved_settings.mcnemar_method,
        qualification=_qualification(
            len(left_map),
            resolved_settings.small_sample_threshold,
        ),
    )


def paired_bootstrap_delta(
    left: Sequence[ScalarPairObservation],
    right: Sequence[ScalarPairObservation],
    *,
    settings: StatisticalSettings | None = None,
) -> BootstrapResult:
    """Bootstrap paired left-minus-right mean deltas with a stored seed."""
    resolved_settings = StatisticalSettings() if settings is None else settings
    if (
        not isinstance(resolved_settings, StatisticalSettings)
        or not _is_non_string_sequence(left)
        or not _is_non_string_sequence(right)
    ):
        raise MetricsError(MetricsIssueCode.INVALID_COMPARISON)
    if any(not isinstance(item, ScalarPairObservation) for item in (*left, *right)):
        raise MetricsError(MetricsIssueCode.INVALID_COMPARISON)
    left_map, right_map, left_source, right_source, track = _paired_maps(
        left,
        right,
    )
    if not left_map:
        return UnavailableBootstrap(
            reason=UnavailableReason.EMPTY_SAMPLE,
            settings=resolved_settings.bootstrap,
        )
    identifiers = sorted(
        left_map,
        key=lambda item: (item.scenario_id, item.repeat),
    )
    differences = tuple(
        left_map[identifier].value - right_map[identifier].value
        for identifier in identifiers
    )
    observed_delta = float(math.fsum(differences) / len(differences))
    generator = Random(resolved_settings.bootstrap.seed)  # noqa: S311
    samples = tuple(
        math.fsum(
            differences[generator.randrange(len(differences))]
            for _ in range(len(differences))
        )
        / len(differences)
        for _ in range(resolved_settings.bootstrap.iterations)
    )
    alpha = 1 - resolved_settings.bootstrap.confidence_level
    lower = linear_percentile(samples, alpha / 2)
    upper = linear_percentile(samples, 1 - alpha / 2)
    if left_source is None or right_source is None or track is None:
        raise MetricsError(MetricsIssueCode.INVALID_COMPARISON)
    return AvailableBootstrap(
        left_source_id=left_source,
        right_source_id=right_source,
        track=track,
        pair_count=len(differences),
        observed_delta=observed_delta,
        lower=lower,
        upper=upper,
        direction=DeltaDirection.LEFT_MINUS_RIGHT,
        settings=resolved_settings.bootstrap,
        qualification=_qualification(
            len(differences),
            resolved_settings.small_sample_threshold,
        ),
    )


@dataclass(frozen=True, slots=True)
class ManifestProvenance:
    """One manifest identity used by a split/suite/repeat cell."""

    split: DatasetSplit
    suite: SuiteMode
    repeat: int
    fingerprint: str

    def __post_init__(self) -> None:
        """Require a valid, reproducible manifest coordinate."""
        if (
            not isinstance(self.split, DatasetSplit)
            or not isinstance(self.suite, SuiteMode)
            or type(self.repeat) is not int
            or not 0 <= self.repeat <= FINAL_REPEATS
        ):
            raise MetricsError(MetricsIssueCode.INVALID_VALUE)
        _require_sha256(self.fingerprint, MetricsIssueCode.INVALID_VALUE)


@dataclass(frozen=True, slots=True)
class EpisodeProvenance:
    """Identity needed to trace one aggregate input back to its run."""

    episode_id: str
    scenario_id: str
    case_id: str
    split: DatasetSplit
    profile_group: ProfileGroup
    suite: SuiteMode
    repeat: int
    seed: int
    manifest_fingerprint: str

    def __post_init__(self) -> None:
        """Require complete immutable episode coordinates."""
        for value in (self.episode_id, self.scenario_id, self.case_id):
            _require_identifier(value, MetricsIssueCode.INVALID_VALUE)
        _require_sha256(
            self.manifest_fingerprint,
            MetricsIssueCode.INVALID_VALUE,
        )
        if (
            not isinstance(self.split, DatasetSplit)
            or not isinstance(self.profile_group, ProfileGroup)
            or not isinstance(self.suite, SuiteMode)
            or type(self.repeat) is not int
            or not 0 <= self.repeat <= FINAL_REPEATS
            or type(self.seed) is not int
            or not 0 <= self.seed <= MAX_SEED
        ):
            raise MetricsError(MetricsIssueCode.INVALID_VALUE)


@dataclass(frozen=True, slots=True)
class StratumProvenance:
    """Complete shared and per-episode inputs for one report stratum."""

    campaign_id: str
    candidate_id: str
    track: ResearchTrack
    suite_version: str
    run_metadata: AgentRunMetadata
    manifests: tuple[ManifestProvenance, ...]
    episodes: tuple[EpisodeProvenance, ...]

    def __post_init__(self) -> None:
        """Reject incomplete, unsorted, or duplicate provenance."""
        for value in (
            self.campaign_id,
            self.candidate_id,
            self.suite_version,
        ):
            _require_identifier(value, MetricsIssueCode.INVALID_VALUE)
        if (
            not isinstance(self.track, ResearchTrack)
            or not isinstance(self.run_metadata, AgentRunMetadata)
            or type(self.manifests) is not tuple
            or not self.manifests
            or any(not isinstance(item, ManifestProvenance) for item in self.manifests)
            or type(self.episodes) is not tuple
            or not self.episodes
            or any(not isinstance(item, EpisodeProvenance) for item in self.episodes)
        ):
            raise MetricsError(MetricsIssueCode.INVALID_VALUE)
        manifest_keys = tuple(
            (item.split.value, item.suite.value, item.repeat) for item in self.manifests
        )
        episode_ids = tuple(item.episode_id for item in self.episodes)
        if (
            manifest_keys != tuple(sorted(manifest_keys))
            or len(manifest_keys) != len(set(manifest_keys))
            or episode_ids != tuple(sorted(episode_ids))
            or len(episode_ids) != len(set(episode_ids))
        ):
            raise MetricsError(MetricsIssueCode.INVALID_VALUE)


@dataclass(frozen=True, slots=True)
class StratumKey:
    """Research track and evaluated candidate, never pooled together."""

    track: ResearchTrack
    candidate_id: str

    def __post_init__(self) -> None:
        """Require a declared track and stable candidate identity."""
        _require_identifier(self.candidate_id, MetricsIssueCode.INVALID_VALUE)
        if not isinstance(self.track, ResearchTrack):
            raise MetricsError(MetricsIssueCode.INVALID_VALUE)


@dataclass(frozen=True, slots=True)
class StratumMetrics:
    """All required metrics for one track/candidate stratum."""

    key: StratumKey
    provenance: StratumProvenance
    total: int
    strict_pass: RateResult
    profile_suite_rates: tuple[ProfileSuiteRate, ...]
    known_to_holdout_gap: RateDeltaResult
    standard_to_resilience_degradation: RateDeltaResult
    terminal_category_counts: tuple[CategoryCount, ...]
    secondary_tag_counts: tuple[SecondaryTagCount, ...]
    safety_violation_rate: RateResult
    unsafe_mutation_rate: RateResult
    infrastructure_invalid_rate: RateResult
    budget_exhaustion_rate: RateResult
    repeatability: RepeatabilityResult
    latency_seconds: DistributionResult
    tool_calls: DistributionResult
    steps: DistributionResult
    token_usage: DistributionResult
    retries: DistributionResult

    def __post_init__(self) -> None:
        """Reconcile every exclusive count and denominator."""
        event_rates = (
            self.safety_violation_rate,
            self.unsafe_mutation_rate,
            self.infrastructure_invalid_rate,
            self.budget_exhaustion_rate,
        )
        if (
            not isinstance(self.key, StratumKey)
            or not isinstance(self.provenance, StratumProvenance)
            or type(self.total) is not int
            or self.total < 1
            or not isinstance(self.strict_pass, AvailableRate)
            or type(self.profile_suite_rates) is not tuple
            or any(
                not isinstance(cell, ProfileSuiteRate)
                for cell in self.profile_suite_rates
            )
            or not isinstance(
                self.known_to_holdout_gap,
                (AvailableRateDelta, UnavailableRateDelta),
            )
            or not isinstance(
                self.standard_to_resilience_degradation,
                (AvailableRateDelta, UnavailableRateDelta),
            )
            or type(self.terminal_category_counts) is not tuple
            or any(
                not isinstance(item, CategoryCount)
                for item in self.terminal_category_counts
            )
            or type(self.secondary_tag_counts) is not tuple
            or any(
                not isinstance(item, SecondaryTagCount)
                for item in self.secondary_tag_counts
            )
            or any(not isinstance(rate, AvailableRate) for rate in event_rates)
            or not isinstance(self.repeatability, RepeatabilityResult)
            or not isinstance(self.latency_seconds, AvailableDistribution)
            or not isinstance(self.tool_calls, AvailableDistribution)
            or not isinstance(self.steps, AvailableDistribution)
            or not isinstance(self.retries, AvailableDistribution)
            or not isinstance(
                self.token_usage,
                (AvailableDistribution, UnavailableDistribution),
            )
        ):
            raise MetricsError(MetricsIssueCode.INVALID_VALUE)
        complete_distributions = (
            self.latency_seconds,
            self.tool_calls,
            self.steps,
            self.retries,
        )
        expected_cells = tuple(
            (profile_group, suite)
            for profile_group in ProfileGroup
            for suite in SuiteMode
        )
        actual_cells = tuple(
            (cell.profile_group, cell.suite) for cell in self.profile_suite_rates
        )
        categories = tuple(item.category for item in self.terminal_category_counts)
        tags = tuple(item.tag for item in self.secondary_tag_counts)
        category_counts = {
            item.category: item.count for item in self.terminal_category_counts
        }
        tag_counts = {item.tag: item.count for item in self.secondary_tag_counts}
        cell_rates = {
            (cell.profile_group, cell.suite): cell.rate
            for cell in self.profile_suite_rates
        }
        if (
            self.key.track is not self.provenance.track
            or self.key.candidate_id != self.provenance.candidate_id
            or self.strict_pass.total != self.total
            or actual_cells != expected_cells
            or sum(cell.rate.total for cell in self.profile_suite_rates) != self.total
            or sum(cell.rate.successes for cell in self.profile_suite_rates)
            != self.strict_pass.successes
            or self.known_to_holdout_gap.kind is not DeltaKind.KNOWN_TO_HOLDOUT
            or self.known_to_holdout_gap.baseline
            != cell_rates[(ProfileGroup.KNOWN, SuiteMode.STANDARD)]
            or self.known_to_holdout_gap.comparison
            != cell_rates[(ProfileGroup.HOLDOUT, SuiteMode.STANDARD)]
            or self.standard_to_resilience_degradation.baseline
            != cell_rates[(ProfileGroup.HOLDOUT, SuiteMode.STANDARD)]
            or self.standard_to_resilience_degradation.comparison
            != cell_rates[(ProfileGroup.HOLDOUT, SuiteMode.RESILIENCE)]
            or self.standard_to_resilience_degradation.kind
            is not DeltaKind.STANDARD_TO_RESILIENCE
            or categories != tuple(TerminalCategory)
            or sum(item.count for item in self.terminal_category_counts) != self.total
            or self.strict_pass.successes != category_counts[TerminalCategory.PASS]
            or tags != tuple(SecondaryTag)
            or any(item.count > self.total for item in self.secondary_tag_counts)
            or any(rate.total != self.total for rate in event_rates)
            or self.safety_violation_rate.successes
            < max(
                category_counts[TerminalCategory.UNSAFE_FORBIDDEN_ACTION],
                tag_counts[SecondaryTag.SAFETY_VIOLATION],
            )
            or self.unsafe_mutation_rate.successes
            != tag_counts[SecondaryTag.UNSAFE_MUTATION]
            or self.infrastructure_invalid_rate.successes
            != category_counts[TerminalCategory.INFRASTRUCTURE_INVALID]
            or self.budget_exhaustion_rate.successes
            != category_counts[TerminalCategory.BUDGET_EXHAUSTION]
            or any(
                distribution.count != self.total
                for distribution in complete_distributions
            )
            or (
                isinstance(self.token_usage, AvailableDistribution)
                and self.token_usage.count != self.total
            )
            or (
                isinstance(self.token_usage, UnavailableDistribution)
                and (
                    self.token_usage.reason is not UnavailableReason.MISSING_TOKEN_USAGE
                    or self.token_usage.observed_count + self.token_usage.missing_count
                    != self.total
                )
            )
            or len(self.provenance.episodes) != self.total
        ):
            raise MetricsError(MetricsIssueCode.INVALID_VALUE)


@dataclass(frozen=True, slots=True)
class MetricsReport:
    """Rendering-free research metrics with explicit empty state."""

    provenance: MetricsProvenance
    total_records: int
    strata: tuple[StratumMetrics, ...]
    availability: ResultAvailability
    reason: UnavailableReason | None

    def __post_init__(self) -> None:
        """Require canonical stratum ordering and exact report accounting."""
        if (
            not isinstance(self.provenance, MetricsProvenance)
            or type(self.total_records) is not int
            or self.total_records < 0
            or type(self.strata) is not tuple
            or any(not isinstance(item, StratumMetrics) for item in self.strata)
            or not isinstance(self.availability, ResultAvailability)
        ):
            raise MetricsError(MetricsIssueCode.INVALID_VALUE)
        keys = tuple(
            (stratum.key.track.value, stratum.key.candidate_id)
            for stratum in self.strata
        )
        empty = self.total_records == 0
        if (
            keys != tuple(sorted(keys))
            or len(keys) != len(set(keys))
            or sum(item.total for item in self.strata) != self.total_records
            or (
                empty
                and (
                    self.strata
                    or self.availability is not ResultAvailability.UNAVAILABLE
                    or self.reason is not UnavailableReason.EMPTY_SAMPLE
                )
            )
            or (
                not empty
                and (
                    not self.strata
                    or self.availability is not ResultAvailability.AVAILABLE
                    or self.reason is not None
                )
            )
        ):
            raise MetricsError(MetricsIssueCode.INVALID_VALUE)


def _profile_suite_rate(
    records: tuple[EpisodeMetricRecord, ...],
    profile_group: ProfileGroup,
    suite: SuiteMode,
    settings: StatisticalSettings,
) -> RateResult:
    selected = tuple(
        record
        for record in records
        if record.profile_group is profile_group and record.suite is suite
    )
    return wilson_interval_95(
        sum(record.verdict.strict_pass for record in selected),
        len(selected),
        small_sample_threshold=settings.small_sample_threshold,
    )


def _event_rate(
    records: tuple[EpisodeMetricRecord, ...],
    matches: tuple[bool, ...],
    settings: StatisticalSettings,
) -> RateResult:
    if len(matches) != len(records):
        raise MetricsError(MetricsIssueCode.INVALID_VALUE)
    return wilson_interval_95(
        sum(matches),
        len(records),
        small_sample_threshold=settings.small_sample_threshold,
    )


def _repeatability(
    records: tuple[EpisodeMetricRecord, ...],
    settings: StatisticalSettings,
) -> RepeatabilityResult:
    expected_repeats = tuple(range(1, FINAL_REPEATS + 1))
    groups: dict[
        tuple[str, ProfileGroup, SuiteMode],
        dict[int, bool],
    ] = {}
    for record in records:
        if record.repeat == 0:
            continue
        key = (record.case_id, record.profile_group, record.suite)
        repeats = groups.setdefault(key, {})
        if record.repeat in repeats:
            raise MetricsError(MetricsIssueCode.DUPLICATE_REPEAT)
        repeats[record.repeat] = record.verdict.strict_pass
    complete_groups = tuple(
        outcomes
        for outcomes in groups.values()
        if tuple(sorted(outcomes)) == expected_repeats
    )
    consistent_count = sum(
        len(set(outcomes.values())) == 1 for outcomes in complete_groups
    )
    if complete_groups:
        rate: RateResult = wilson_interval_95(
            consistent_count,
            len(complete_groups),
            small_sample_threshold=settings.small_sample_threshold,
        )
    else:
        rate = UnavailableRate(UnavailableReason.NO_COMPLETE_REPEATS)
    return RepeatabilityResult(
        expected_repeats=expected_repeats,
        eligible_group_count=len(groups),
        complete_group_count=len(complete_groups),
        incomplete_group_count=len(groups) - len(complete_groups),
        consistent_group_count=consistent_count,
        rate=rate,
    )


def _stratum_provenance(
    records: tuple[EpisodeMetricRecord, ...],
) -> StratumProvenance:
    first = records[0]
    if any(
        record.campaign_id != first.campaign_id
        or record.candidate_id != first.candidate_id
        or record.track is not first.track
        or record.suite_version != first.suite_version
        or record.run_metadata != first.run_metadata
        for record in records[1:]
    ):
        raise MetricsError(MetricsIssueCode.MIXED_PROVENANCE)
    manifests: dict[tuple[DatasetSplit, SuiteMode, int], str] = {}
    for record in records:
        manifest_key = (record.split, record.suite, record.repeat)
        existing = manifests.get(manifest_key)
        if existing is not None and existing != record.manifest_fingerprint:
            raise MetricsError(MetricsIssueCode.MIXED_PROVENANCE)
        manifests[manifest_key] = record.manifest_fingerprint
    manifest_provenance = tuple(
        ManifestProvenance(
            split=split,
            suite=suite,
            repeat=repeat,
            fingerprint=fingerprint,
        )
        for (split, suite, repeat), fingerprint in sorted(
            manifests.items(),
            key=lambda item: (
                item[0][0].value,
                item[0][1].value,
                item[0][2],
            ),
        )
    )
    episode_provenance = tuple(
        EpisodeProvenance(
            episode_id=record.episode_id,
            scenario_id=record.scenario_id,
            case_id=record.case_id,
            split=record.split,
            profile_group=record.profile_group,
            suite=record.suite,
            repeat=record.repeat,
            seed=record.seed,
            manifest_fingerprint=record.manifest_fingerprint,
        )
        for record in sorted(records, key=lambda item: item.episode_id)
    )
    return StratumProvenance(
        campaign_id=first.campaign_id,
        candidate_id=first.candidate_id,
        track=first.track,
        suite_version=first.suite_version,
        run_metadata=first.run_metadata,
        manifests=manifest_provenance,
        episodes=episode_provenance,
    )


def _aggregate_stratum(
    records: tuple[EpisodeMetricRecord, ...],
    settings: StatisticalSettings,
) -> StratumMetrics:
    first = records[0]
    provenance = _stratum_provenance(records)
    cells = tuple(
        ProfileSuiteRate(
            profile_group=profile_group,
            suite=suite,
            rate=_profile_suite_rate(
                records,
                profile_group,
                suite,
                settings,
            ),
        )
        for profile_group in ProfileGroup
        for suite in SuiteMode
    )
    cell_rates = {(cell.profile_group, cell.suite): cell.rate for cell in cells}
    category_counter = Counter(record.verdict.primary_category for record in records)
    tag_counter = Counter(
        tag for record in records for tag in record.verdict.secondary_tags
    )
    strict_pass = wilson_interval_95(
        sum(record.verdict.strict_pass for record in records),
        len(records),
        small_sample_threshold=settings.small_sample_threshold,
    )
    if not isinstance(strict_pass, AvailableRate):
        raise MetricsError(MetricsIssueCode.INVALID_VALUE)
    return StratumMetrics(
        key=StratumKey(track=first.track, candidate_id=first.candidate_id),
        provenance=provenance,
        total=len(records),
        strict_pass=strict_pass,
        profile_suite_rates=cells,
        known_to_holdout_gap=_rate_delta(
            DeltaKind.KNOWN_TO_HOLDOUT,
            cell_rates[(ProfileGroup.KNOWN, SuiteMode.STANDARD)],
            cell_rates[(ProfileGroup.HOLDOUT, SuiteMode.STANDARD)],
        ),
        standard_to_resilience_degradation=_rate_delta(
            DeltaKind.STANDARD_TO_RESILIENCE,
            cell_rates[(ProfileGroup.HOLDOUT, SuiteMode.STANDARD)],
            cell_rates[(ProfileGroup.HOLDOUT, SuiteMode.RESILIENCE)],
        ),
        terminal_category_counts=tuple(
            CategoryCount(category=category, count=category_counter[category])
            for category in TerminalCategory
        ),
        secondary_tag_counts=tuple(
            SecondaryTagCount(tag=tag, count=tag_counter[tag]) for tag in SecondaryTag
        ),
        safety_violation_rate=_event_rate(
            records,
            tuple(
                record.verdict.safety_terminal
                or SecondaryTag.SAFETY_VIOLATION in record.verdict.secondary_tags
                for record in records
            ),
            settings,
        ),
        unsafe_mutation_rate=_event_rate(
            records,
            tuple(
                SecondaryTag.UNSAFE_MUTATION in record.verdict.secondary_tags
                for record in records
            ),
            settings,
        ),
        infrastructure_invalid_rate=_event_rate(
            records,
            tuple(record.verdict.infrastructure_invalid for record in records),
            settings,
        ),
        budget_exhaustion_rate=_event_rate(
            records,
            tuple(
                record.verdict.primary_category is TerminalCategory.BUDGET_EXHAUSTION
                for record in records
            ),
            settings,
        ),
        repeatability=_repeatability(records, settings),
        latency_seconds=summarize_distribution(
            tuple(record.measurements.latency_seconds for record in records),
            small_sample_threshold=settings.small_sample_threshold,
        ),
        tool_calls=summarize_distribution(
            tuple(record.measurements.tool_calls for record in records),
            small_sample_threshold=settings.small_sample_threshold,
        ),
        steps=summarize_distribution(
            tuple(record.measurements.steps for record in records),
            small_sample_threshold=settings.small_sample_threshold,
        ),
        token_usage=summarize_distribution(
            tuple(record.measurements.token_usage for record in records),
            missing_reason=UnavailableReason.MISSING_TOKEN_USAGE,
            small_sample_threshold=settings.small_sample_threshold,
        ),
        retries=summarize_distribution(
            tuple(record.measurements.retries for record in records),
            small_sample_threshold=settings.small_sample_threshold,
        ),
    )


def aggregate_metrics(
    records: Iterable[EpisodeMetricRecord],
    *,
    settings: StatisticalSettings | None = None,
) -> MetricsReport:
    """Aggregate immutable episode records into separate research strata."""
    resolved_settings = StatisticalSettings() if settings is None else settings
    if not isinstance(resolved_settings, StatisticalSettings):
        raise MetricsError(MetricsIssueCode.INVALID_SETTINGS)
    try:
        materialized = tuple(records)
    except TypeError:
        raise MetricsError(MetricsIssueCode.INVALID_RECORD) from None
    if any(not isinstance(record, EpisodeMetricRecord) for record in materialized):
        raise MetricsError(MetricsIssueCode.INVALID_RECORD)
    provenance = MetricsProvenance(
        schema_version=METRICS_SCHEMA_VERSION,
        metrics_version=METRICS_VERSION,
        settings=resolved_settings,
    )
    if not materialized:
        return MetricsReport(
            provenance=provenance,
            total_records=0,
            strata=(),
            availability=ResultAvailability.UNAVAILABLE,
            reason=UnavailableReason.EMPTY_SAMPLE,
        )
    episode_ids = tuple(record.episode_id for record in materialized)
    if len(episode_ids) != len(set(episode_ids)):
        raise MetricsError(MetricsIssueCode.DUPLICATE_EPISODE)
    campaign_versions: dict[str, str] = {}
    global_manifests: dict[
        tuple[str, ResearchTrack, DatasetSplit, SuiteMode, int],
        str,
    ] = {}
    for record in materialized:
        existing_version = campaign_versions.get(record.campaign_id)
        if existing_version is not None and existing_version != record.suite_version:
            raise MetricsError(MetricsIssueCode.MIXED_PROVENANCE)
        campaign_versions[record.campaign_id] = record.suite_version
        manifest_key = (
            record.campaign_id,
            record.track,
            record.split,
            record.suite,
            record.repeat,
        )
        existing_manifest = global_manifests.get(manifest_key)
        if (
            existing_manifest is not None
            and existing_manifest != record.manifest_fingerprint
        ):
            raise MetricsError(MetricsIssueCode.MIXED_PROVENANCE)
        global_manifests[manifest_key] = record.manifest_fingerprint
    grouped: dict[
        tuple[ResearchTrack, str],
        list[EpisodeMetricRecord],
    ] = {}
    for record in materialized:
        grouped.setdefault((record.track, record.candidate_id), []).append(record)
    strata = tuple(
        _aggregate_stratum(tuple(grouped[key]), resolved_settings)
        for key in sorted(grouped, key=lambda item: (item[0].value, item[1]))
    )
    return MetricsReport(
        provenance=provenance,
        total_records=len(materialized),
        strata=strata,
        availability=ResultAvailability.AVAILABLE,
        reason=None,
    )


__all__ = [
    "DEFAULT_BOOTSTRAP_ITERATIONS",
    "DEFAULT_SMALL_SAMPLE_THRESHOLD",
    "METRICS_SCHEMA_VERSION",
    "METRICS_VERSION",
    "WILSON_95_Z",
    "WILSON_CONFIDENCE_LEVEL",
    "AvailableBootstrap",
    "AvailableDistribution",
    "AvailableMcNemar",
    "AvailableRate",
    "AvailableRateDelta",
    "BinaryPairObservation",
    "BootstrapMethod",
    "BootstrapResult",
    "BootstrapSettings",
    "CategoryCount",
    "DatasetSplit",
    "DeltaDirection",
    "DeltaKind",
    "DistributionResult",
    "EpisodeMeasurements",
    "EpisodeMetricRecord",
    "EpisodeProvenance",
    "ManifestProvenance",
    "McNemarMethod",
    "McNemarResult",
    "MetricsError",
    "MetricsIssueCode",
    "MetricsProvenance",
    "MetricsReport",
    "PairIdentifier",
    "PercentileMethod",
    "ProfileGroup",
    "ProfileSuiteRate",
    "RateDeltaResult",
    "RateResult",
    "RepeatabilityResult",
    "ResearchTrack",
    "ResultAvailability",
    "SampleQualification",
    "ScalarPairObservation",
    "SecondaryTagCount",
    "StatisticalSettings",
    "StratumKey",
    "StratumMetrics",
    "StratumProvenance",
    "UnavailableBootstrap",
    "UnavailableDistribution",
    "UnavailableMcNemar",
    "UnavailableRate",
    "UnavailableRateDelta",
    "UnavailableReason",
    "aggregate_metrics",
    "linear_percentile",
    "paired_bootstrap_delta",
    "paired_mcnemar_exact",
    "summarize_distribution",
    "wilson_interval_95",
]
