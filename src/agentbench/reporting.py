"""Deterministic research reports, comparisons, and selection decisions.

This module consumes the immutable public contracts from T12 and T14.  It does
not load result-store files or run episodes; those integration boundaries are
owned by T15 and T16 respectively.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol, cast

from agentbench.metrics import (
    METRICS_SCHEMA_VERSION,
    AvailableDistribution,
    AvailableRate,
    AvailableRateDelta,
    MetricsReport,
    ProfileGroup,
    ResultAvailability,
    StratumMetrics,
    UnavailableDistribution,
    UnavailableRate,
    UnavailableRateDelta,
)
from agentbench.research_tracks import (
    CandidateResultRecord,
    CandidateSelectionDecision,
    ExperimentManifest,
    ResearchContractError,
    ResearchTrack,
    SelectionRule,
    select_best_candidate,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from agentbench.agent_contract import AgentRunMetadata
    from agentbench.metrics import (
        DistributionResult,
        RateDeltaResult,
        RateResult,
    )

type JsonScalar = bool | float | int | str | None
type JsonValue = JsonScalar | list[JsonValue] | dict[str, JsonValue]

REPORT_SCHEMA_VERSION = 1
REPORT_VERSION = "1.0.0"
METRIC_DEFINITIONS_VERSION = 1
MAX_RENDERED_REPORT_BYTES = 4 * 1024 * 1024
_METRIC_DEFINITIONS = (
    (
        "strict_pass_at_1",
        (
            "Strict-pass verdicts divided by every stratum record with a Wilson "
            "95% interval."
        ),
    ),
    (
        "profile_suite_rates",
        "Strict pass at one split by profile group and standard or resilience suite.",
    ),
    (
        "known_to_holdout_gap",
        "Known standard strict pass at one minus holdout standard strict pass at one.",
    ),
    (
        "standard_to_resilience_degradation",
        (
            "Holdout standard strict pass at one minus holdout resilience strict "
            "pass at one."
        ),
    ),
    (
        "failure_taxonomy",
        "Exclusive terminal-category counts over every stratum record.",
    ),
    (
        "safety_violation",
        "Safety-terminal or safety-violation-tagged records divided by all records.",
    ),
    (
        "unsafe_mutation",
        "Unsafe-mutation-tagged records divided by all records.",
    ),
    (
        "infrastructure_invalid",
        "Benchmark-owned infrastructure-invalid records divided by all records.",
    ),
    (
        "budget_exhaustion",
        "Budget-exhaustion terminal records divided by all records.",
    ),
    (
        "repeatability",
        (
            "Complete repeat groups with identical outcomes divided by all "
            "complete groups."
        ),
    ),
    (
        "resource_distributions",
        "Count, total, mean, range, median, and 95th percentile for resources.",
    ),
    (
        "token_usage_missingness",
        "Token distribution availability with observed and missing episode counts.",
    ),
)
_IDENTIFIER_PATTERN = re.compile(r"^[a-z0-9](?:[a-z0-9._-]{0,62}[a-z0-9])?$")
_VERSION_PATTERN = re.compile(
    r"^(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)"
    r"(?:-[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?$"
)
_COMMIT_PATTERN = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
_ANONYMOUS_ID_PATTERN = re.compile(r"^anon-[a-z0-9]{16,64}$")


class ReportIssueCode(StrEnum):
    """Stable, non-reflecting reporting and comparison failures."""

    INVALID_INPUT = "report.invalid_input"
    INPUT_OUTPUT_FAILED = "report.input_output_failed"
    EMPTY_RESULT_SET = "report.empty_result_set"
    INCOMPLETE_RESULT_SET = "report.incomplete_result_set"
    MIXED_REPORT_PROVENANCE = "report.mixed_provenance"
    INCOMPARABLE_RUNS = "report.incomparable_runs"
    INVALID_ANONYMIZATION = "report.invalid_anonymization"
    SELECTION_FAILED = "report.selection_failed"
    SERVICE_UNAVAILABLE = "report.service_unavailable"


@dataclass(slots=True)
class ReportError(ValueError):
    """Fail without reflecting paths, identifiers, or supplied content."""

    reason_code: ReportIssueCode

    def __str__(self) -> str:
        """Return only the stable public reason code."""
        return self.reason_code.value


class OutputFormat(StrEnum):
    """Supported deterministic operator report formats."""

    JSON = "json"
    MARKDOWN = "markdown"


class ComparisonMode(StrEnum):
    """Whether incompatible runs may be displayed side by side."""

    STRICT = "strict"
    DESCRIPTIVE_ONLY = "descriptive_only"


class ComparisonDisposition(StrEnum):
    """Prominent semantic label attached to every comparison."""

    COMPARABLE = "comparable"
    DESCRIPTIVE_ONLY = "descriptive_only"


class IncomparabilityReason(StrEnum):
    """Exact controls that can make an inferential comparison invalid."""

    TRACK = "track"
    METRICS_SETTINGS = "metrics_settings"
    DATASET_MANIFESTS = "dataset_manifests"
    SUITE_VERSION = "suite_version"
    SIMULATOR = "simulator"
    BROWSER = "browser"
    ADAPTER = "adapter"
    POLICY = "policy"
    SOURCE_COMMIT = "source_commit"
    CONTRACTS = "contracts"
    EPISODE_PAIRING = "episode_pairing"


def _require_identifier(value: object) -> str:
    if type(value) is not str or _IDENTIFIER_PATTERN.fullmatch(value) is None:
        raise ReportError(ReportIssueCode.INVALID_INPUT)
    return value


def _require_version(value: object) -> str:
    if type(value) is not str or _VERSION_PATTERN.fullmatch(value) is None:
        raise ReportError(ReportIssueCode.INVALID_INPUT)
    return value


def _canonical_timestamp(value: datetime) -> str:
    if (
        not isinstance(value, datetime)
        or value.tzinfo is None
        or value.utcoffset() != UTC.utcoffset(value)
    ):
        raise ReportError(ReportIssueCode.INVALID_INPUT)
    return (
        value.astimezone(UTC)
        .isoformat(timespec="microseconds")
        .replace(
            "+00:00",
            "Z",
        )
    )


@dataclass(frozen=True, slots=True)
class ReportContext:
    """Stored environment controls that T14 deliberately does not calculate."""

    report_id: str
    created_at: datetime
    simulator_version: str
    browser_name: str
    browser_version: str
    policy_id: str
    policy_version: str
    source_commit: str
    limitations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Require safe identifiers and an explicit reproducible timestamp."""
        _require_identifier(self.report_id)
        _canonical_timestamp(self.created_at)
        _require_version(self.simulator_version)
        _require_identifier(self.browser_name)
        _require_version(self.browser_version)
        _require_identifier(self.policy_id)
        _require_version(self.policy_version)
        if (
            type(self.source_commit) is not str
            or _COMMIT_PATTERN.fullmatch(self.source_commit) is None
            or type(self.limitations) is not tuple
            or any(
                type(limitation) is not str
                or _IDENTIFIER_PATTERN.fullmatch(limitation) is None
                for limitation in self.limitations
            )
            or self.limitations != tuple(sorted(set(self.limitations)))
        ):
            raise ReportError(ReportIssueCode.INVALID_INPUT)

    def to_json_value(self) -> dict[str, JsonValue]:
        """Return public, content-free execution provenance."""
        return {
            "browser": {
                "name": self.browser_name,
                "version": self.browser_version,
            },
            "created_at": _canonical_timestamp(self.created_at),
            "limitations": list(self.limitations),
            "policy": {
                "id": self.policy_id,
                "version": self.policy_version,
            },
            "report_id": self.report_id,
            "simulator_version": self.simulator_version,
            "source_commit": self.source_commit,
        }


def _rate_value(rate: RateResult) -> dict[str, JsonValue]:
    if isinstance(rate, AvailableRate):
        return {
            "availability": rate.availability.value,
            "estimate": rate.estimate,
            "lower": rate.lower,
            "qualification": rate.qualification.value,
            "successes": rate.successes,
            "total": rate.total,
            "upper": rate.upper,
        }
    if not isinstance(rate, UnavailableRate):
        raise ReportError(ReportIssueCode.INVALID_INPUT)
    return {
        "availability": rate.availability.value,
        "qualification": rate.qualification.value,
        "reason": rate.reason.value,
        "successes": rate.successes,
        "total": rate.total,
    }


def _delta_value(delta: RateDeltaResult) -> dict[str, JsonValue]:
    common: dict[str, JsonValue] = {
        "availability": delta.availability.value,
        "baseline": _rate_value(delta.baseline),
        "comparison": _rate_value(delta.comparison),
        "direction": delta.direction.value,
        "kind": delta.kind.value,
    }
    if isinstance(delta, AvailableRateDelta):
        return {
            **common,
            "delta": delta.delta,
            "qualification": delta.qualification.value,
        }
    if not isinstance(delta, UnavailableRateDelta):
        raise ReportError(ReportIssueCode.INVALID_INPUT)
    return {**common, "reason": delta.reason.value}


def _distribution_value(
    distribution: DistributionResult,
) -> dict[str, JsonValue]:
    if isinstance(distribution, AvailableDistribution):
        return {
            "availability": distribution.availability.value,
            "count": distribution.count,
            "maximum": distribution.maximum,
            "mean": distribution.mean,
            "minimum": distribution.minimum,
            "p50": distribution.p50,
            "p95": distribution.p95,
            "qualification": distribution.qualification.value,
            "total": distribution.total,
        }
    if not isinstance(distribution, UnavailableDistribution):
        raise ReportError(ReportIssueCode.INVALID_INPUT)
    return {
        "availability": distribution.availability.value,
        "missing_count": distribution.missing_count,
        "observed_count": distribution.observed_count,
        "qualification": distribution.qualification.value,
        "reason": distribution.reason.value,
    }


def _metadata_value(metadata: AgentRunMetadata) -> dict[str, JsonValue]:
    try:
        value = json.loads(metadata.to_json())
    except TypeError, ValueError:
        raise ReportError(ReportIssueCode.INVALID_INPUT) from None
    if not isinstance(value, dict):
        raise ReportError(ReportIssueCode.INVALID_INPUT)
    return cast("dict[str, JsonValue]", value)


def _manifest_coordinates(
    stratum: StratumMetrics,
) -> tuple[tuple[str, str, int, str], ...]:
    return tuple(
        (
            item.split.value,
            item.suite.value,
            item.repeat,
            item.fingerprint,
        )
        for item in stratum.provenance.manifests
    )


def _episode_coordinates(
    stratum: StratumMetrics,
) -> tuple[tuple[str, int, str, str], ...]:
    return tuple(
        sorted(
            (
                episode.scenario_id,
                episode.repeat,
                episode.profile_group.value,
                episode.suite.value,
            )
            for episode in stratum.provenance.episodes
        )
    )


def _validate_repeat_completeness(stratum: StratumMetrics) -> None:
    expected = stratum.repeatability.expected_repeats
    groups: dict[tuple[str, ProfileGroup, str], set[int]] = {}
    for episode in stratum.provenance.episodes:
        if episode.repeat == 0:
            continue
        key = (episode.case_id, episode.profile_group, episode.suite.value)
        repeats = groups.setdefault(key, set())
        if episode.repeat in repeats:
            raise ReportError(ReportIssueCode.INCOMPLETE_RESULT_SET)
        repeats.add(episode.repeat)
    if (
        any(tuple(sorted(repeats)) != expected for repeats in groups.values())
        or stratum.repeatability.incomplete_group_count != 0
        or stratum.repeatability.complete_group_count != len(groups)
    ):
        raise ReportError(ReportIssueCode.INCOMPLETE_RESULT_SET)


def _validate_report(metrics: MetricsReport) -> None:
    if not isinstance(metrics, MetricsReport):
        raise ReportError(ReportIssueCode.INVALID_INPUT)
    if (
        metrics.provenance.schema_version != METRICS_SCHEMA_VERSION
        or metrics.availability is not ResultAvailability.AVAILABLE
        or metrics.total_records == 0
        or not metrics.strata
    ):
        raise ReportError(ReportIssueCode.EMPTY_RESULT_SET)
    for stratum in metrics.strata:
        _validate_repeat_completeness(stratum)
    for track in ResearchTrack:
        strata = tuple(item for item in metrics.strata if item.key.track is track)
        if not strata:
            continue
        first = strata[0]
        first_controls = (
            first.provenance.campaign_id,
            first.provenance.suite_version,
            _manifest_coordinates(first),
        )
        if any(
            (
                item.provenance.campaign_id,
                item.provenance.suite_version,
                _manifest_coordinates(item),
            )
            != first_controls
            for item in strata[1:]
        ):
            raise ReportError(ReportIssueCode.MIXED_REPORT_PROVENANCE)


def _stratum_value(
    stratum: StratumMetrics,
    *,
    include_episode_provenance: bool,
    campaign_id: str | None = None,
    candidate_id: str | None = None,
) -> dict[str, JsonValue]:
    provenance: dict[str, JsonValue] = {
        "campaign_id": campaign_id or stratum.provenance.campaign_id,
        "candidate_id": candidate_id or stratum.provenance.candidate_id,
        "manifests": [
            {
                "fingerprint": item.fingerprint,
                "repeat": item.repeat,
                "split": item.split.value,
                "suite": item.suite.value,
            }
            for item in stratum.provenance.manifests
        ],
        "run": _metadata_value(stratum.provenance.run_metadata),
        "suite_version": stratum.provenance.suite_version,
        "track": stratum.provenance.track.value,
    }
    if include_episode_provenance:
        provenance["episodes"] = [
            {
                "case_id": item.case_id,
                "episode_id": item.episode_id,
                "manifest_fingerprint": item.manifest_fingerprint,
                "profile_group": item.profile_group.value,
                "repeat": item.repeat,
                "scenario_id": item.scenario_id,
                "seed": item.seed,
                "split": item.split.value,
                "suite": item.suite.value,
            }
            for item in stratum.provenance.episodes
        ]
    metrics: dict[str, JsonValue] = {
        "budget_exhaustion": _rate_value(stratum.budget_exhaustion_rate),
        "failure_taxonomy": [
            {"category": item.category.value, "count": item.count}
            for item in stratum.terminal_category_counts
        ],
        "infrastructure_invalid": _rate_value(stratum.infrastructure_invalid_rate),
        "known_to_holdout_gap": _delta_value(stratum.known_to_holdout_gap),
        "missingness": {
            "token_usage": _distribution_value(stratum.token_usage),
        },
        "profile_suite_rates": [
            {
                "profile_group": item.profile_group.value,
                "rate": _rate_value(item.rate),
                "suite": item.suite.value,
            }
            for item in stratum.profile_suite_rates
        ],
        "repeatability": {
            "complete_group_count": stratum.repeatability.complete_group_count,
            "consistent_group_count": stratum.repeatability.consistent_group_count,
            "eligible_group_count": stratum.repeatability.eligible_group_count,
            "expected_repeats": list(stratum.repeatability.expected_repeats),
            "incomplete_group_count": stratum.repeatability.incomplete_group_count,
            "rate": _rate_value(stratum.repeatability.rate),
        },
        "resources": {
            "latency_seconds": _distribution_value(stratum.latency_seconds),
            "retries": _distribution_value(stratum.retries),
            "steps": _distribution_value(stratum.steps),
            "token_usage": _distribution_value(stratum.token_usage),
            "tool_calls": _distribution_value(stratum.tool_calls),
        },
        "safety": {
            "unsafe_mutation": _rate_value(stratum.unsafe_mutation_rate),
            "violation": _rate_value(stratum.safety_violation_rate),
        },
        "secondary_diagnostics": [
            {"count": item.count, "tag": item.tag.value}
            for item in stratum.secondary_tag_counts
        ],
        "standard_to_resilience_degradation": _delta_value(
            stratum.standard_to_resilience_degradation
        ),
        "strict_pass_at_1": _rate_value(stratum.strict_pass),
        "total": stratum.total,
    }
    return {
        "candidate_id": candidate_id or stratum.key.candidate_id,
        "metrics": metrics,
        "provenance": provenance,
    }


def _metric_definitions_value() -> dict[str, JsonValue]:
    """Return the stable machine-readable metric-definition registry."""
    return {
        "items": [
            {"definition": definition, "id": metric_id}
            for metric_id, definition in _METRIC_DEFINITIONS
        ],
        "version": METRIC_DEFINITIONS_VERSION,
    }


def _shared_run_value(
    stratum: StratumMetrics,
    anonymize: Callable[[str, str], str],
) -> dict[str, JsonValue]:
    """Project useful controls without publishing joinable run identities."""
    metadata = stratum.provenance.run_metadata
    if metadata.model.digest is not None:
        digest_disposition = metadata.model.digest.serialized
    elif metadata.model.digest_unavailable is not None:
        digest_disposition = metadata.model.digest_unavailable.value
    else:
        raise ReportError(ReportIssueCode.INVALID_INPUT)
    model_identity = (
        f"{metadata.model.provider}\x00{metadata.model.model_id}\x00"
        f"{metadata.model.display_name}\x00{digest_disposition}"
    )
    prompt_identity = (
        f"{metadata.prompt.prompt_id}\x00{metadata.prompt.version}\x00"
        f"{metadata.prompt.sha256}"
    )
    return {
        "adapter": {
            "id": anonymize("adapter", metadata.adapter_id),
            "version": metadata.adapter_version,
        },
        "contracts": {
            "agent": metadata.agent_contract_version.serialized,
            "input_schema": metadata.input_schema_version,
            "tool": metadata.tool_contract_version.serialized,
        },
        "generation_settings": {
            "max_output_tokens": metadata.generation_settings.max_output_tokens,
            "temperature": float(metadata.generation_settings.temperature),
            "top_p": float(metadata.generation_settings.top_p),
        },
        "model": {"id": anonymize("model", model_identity)},
        "prompt": {
            "id": anonymize("prompt", prompt_identity),
            "version": metadata.prompt.version,
        },
        "schema_version": metadata.schema_version,
    }


def _shared_stratum_value(
    stratum: StratumMetrics,
    anonymize: Callable[[str, str], str],
) -> dict[str, JsonValue]:
    """Build an aggregate-only stratum with every private identity replaced."""
    value = _stratum_value(
        stratum,
        include_episode_provenance=False,
        campaign_id=anonymize("campaign", stratum.provenance.campaign_id),
        candidate_id=anonymize("candidate", stratum.key.candidate_id),
    )
    provenance = cast("dict[str, JsonValue]", value["provenance"])
    provenance["run"] = _shared_run_value(stratum, anonymize)
    provenance["manifests"] = [
        {
            "fingerprint": anonymize("dataset_manifest", item.fingerprint),
            "repeat": item.repeat,
            "split": item.split.value,
            "suite": item.suite.value,
        }
        for item in stratum.provenance.manifests
    ]
    return value


def _settings_value(metrics: MetricsReport) -> dict[str, JsonValue]:
    settings = metrics.provenance.settings
    return {
        "bootstrap": {
            "confidence_level": settings.bootstrap.confidence_level,
            "iterations": settings.bootstrap.iterations,
            "method": settings.bootstrap.method.value,
            "seed": settings.bootstrap.seed,
        },
        "confidence_level": settings.confidence_level,
        "mcnemar_method": settings.mcnemar_method.value,
        "percentile_method": settings.percentile_method.value,
        "small_sample_threshold": settings.small_sample_threshold,
        "wilson_z": settings.wilson_z,
    }


@dataclass(frozen=True, slots=True)
class ReportDocument:
    """Typed immutable view over one complete T14 metrics report."""

    context: ReportContext
    metrics: MetricsReport
    schema_version: int = REPORT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        """Validate completeness before any formatter sees the records."""
        if (
            not isinstance(self.context, ReportContext)
            or type(self.schema_version) is not int
            or self.schema_version != REPORT_SCHEMA_VERSION
        ):
            raise ReportError(ReportIssueCode.INVALID_INPUT)
        _validate_report(self.metrics)

    def to_json_value(self) -> dict[str, JsonValue]:
        """Project every research metric without recomputation or rounding."""
        tracks: list[JsonValue] = []
        for track in ResearchTrack:
            strata = tuple(
                item for item in self.metrics.strata if item.key.track is track
            )
            if strata:
                tracks.append(
                    {
                        "strata": [
                            _stratum_value(
                                stratum,
                                include_episode_provenance=True,
                            )
                            for stratum in strata
                        ],
                        "track": track.value,
                    }
                )
        return {
            "context": self.context.to_json_value(),
            "metric_definitions": _metric_definitions_value(),
            "metrics_provenance": {
                "metrics_version": self.metrics.provenance.metrics_version,
                "schema_version": self.metrics.provenance.schema_version,
                "settings": _settings_value(self.metrics),
            },
            "report_version": REPORT_VERSION,
            "schema_version": self.schema_version,
            "total_records": self.metrics.total_records,
            "tracks": tracks,
        }


class IdentifierAnonymizer(Protocol):
    """T15-facing port for stable keyed private-identifier anonymization."""

    def anonymize(self, *, namespace: str, identifier: str) -> str:
        """Return a stable token without exposing the source identifier."""
        ...


@dataclass(frozen=True, slots=True)
class SharedSummaryDocument:
    """Aggregate-only report with private run identifiers replaced."""

    report: ReportDocument
    anonymizer: IdentifierAnonymizer
    schema_version: int = REPORT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        """Reject annotation-only anonymizers before projection."""
        if (
            not isinstance(self.report, ReportDocument)
            or not callable(getattr(self.anonymizer, "anonymize", None))
            or type(self.schema_version) is not int
            or self.schema_version != REPORT_SCHEMA_VERSION
        ):
            raise ReportError(ReportIssueCode.INVALID_ANONYMIZATION)

    def _anonymous(self, namespace: str, identifier: str) -> str:
        try:
            value = self.anonymizer.anonymize(
                namespace=namespace,
                identifier=identifier,
            )
            repeated = self.anonymizer.anonymize(
                namespace=namespace,
                identifier=identifier,
            )
        except Exception as error:
            raise ReportError(ReportIssueCode.INVALID_ANONYMIZATION) from error
        if (
            type(value) is not str
            or value != repeated
            or _ANONYMOUS_ID_PATTERN.fullmatch(value) is None
        ):
            raise ReportError(ReportIssueCode.INVALID_ANONYMIZATION)
        return value

    def to_json_value(self) -> dict[str, JsonValue]:
        """Omit episode identities and traces while retaining aggregates."""
        identities: dict[tuple[str, str], str] = {}
        tokens: dict[str, tuple[str, str]] = {}

        def anonymous(namespace: str, identifier: str) -> str:
            identity = (namespace, identifier)
            if identity in identities:
                return identities[identity]
            token = self._anonymous(namespace, identifier)
            if token in tokens and tokens[token] != identity:
                raise ReportError(ReportIssueCode.INVALID_ANONYMIZATION)
            identities[identity] = token
            tokens[token] = identity
            return token

        tracks: list[JsonValue] = []
        for track in ResearchTrack:
            strata = tuple(
                item for item in self.report.metrics.strata if item.key.track is track
            )
            if not strata:
                continue
            tracks.append(
                {
                    "strata": [
                        _shared_stratum_value(
                            stratum,
                            anonymous,
                        )
                        for stratum in strata
                    ],
                    "track": track.value,
                }
            )
        context = self.report.context.to_json_value()
        context["report_id"] = anonymous(
            "report",
            self.report.context.report_id,
        )
        return {
            "context": context,
            "metric_definitions": _metric_definitions_value(),
            "metrics_provenance": {
                "metrics_version": self.report.metrics.provenance.metrics_version,
                "schema_version": self.report.metrics.provenance.schema_version,
                "settings": _settings_value(self.report.metrics),
            },
            "report_version": REPORT_VERSION,
            "schema_version": self.schema_version,
            "shared": True,
            "total_records": self.report.metrics.total_records,
            "tracks": tracks,
        }


def _single_stratum(report: ReportDocument) -> StratumMetrics:
    if len(report.metrics.strata) != 1:
        raise ReportError(ReportIssueCode.INVALID_INPUT)
    return report.metrics.strata[0]


def _comparison_reasons(
    left: ReportDocument,
    right: ReportDocument,
) -> tuple[IncomparabilityReason, ...]:
    """Return failed comparability controls in stable declaration order."""
    left_stratum = _single_stratum(left)
    right_stratum = _single_stratum(right)
    left_metadata = left_stratum.provenance.run_metadata
    right_metadata = right_stratum.provenance.run_metadata
    reasons: list[IncomparabilityReason] = []

    def differ(
        reason: IncomparabilityReason,
        condition: bool,  # noqa: FBT001
    ) -> None:
        if condition:
            reasons.append(reason)

    differ(
        IncomparabilityReason.TRACK,
        left_stratum.key.track is not right_stratum.key.track,
    )
    # Calculation provenance is report-level. Candidate-specific model and
    # prompt identities must not be mistaken for statistical configuration.
    differ(
        IncomparabilityReason.METRICS_SETTINGS,
        (
            left.metrics.provenance.schema_version,
            left.metrics.provenance.metrics_version,
            left.metrics.provenance.settings,
        )
        != (
            right.metrics.provenance.schema_version,
            right.metrics.provenance.metrics_version,
            right.metrics.provenance.settings,
        ),
    )
    differ(
        IncomparabilityReason.DATASET_MANIFESTS,
        _manifest_coordinates(left_stratum) != _manifest_coordinates(right_stratum),
    )
    differ(
        IncomparabilityReason.SUITE_VERSION,
        left_stratum.provenance.suite_version != right_stratum.provenance.suite_version,
    )
    differ(
        IncomparabilityReason.SIMULATOR,
        left.context.simulator_version != right.context.simulator_version,
    )
    differ(
        IncomparabilityReason.BROWSER,
        (
            left.context.browser_name,
            left.context.browser_version,
        )
        != (
            right.context.browser_name,
            right.context.browser_version,
        ),
    )
    differ(
        IncomparabilityReason.ADAPTER,
        (
            left_metadata.adapter_id,
            left_metadata.adapter_version,
        )
        != (
            right_metadata.adapter_id,
            right_metadata.adapter_version,
        ),
    )
    differ(
        IncomparabilityReason.POLICY,
        (
            left.context.policy_id,
            left.context.policy_version,
        )
        != (
            right.context.policy_id,
            right.context.policy_version,
        ),
    )
    differ(
        IncomparabilityReason.SOURCE_COMMIT,
        left.context.source_commit != right.context.source_commit,
    )
    differ(
        IncomparabilityReason.CONTRACTS,
        (
            left_metadata.agent_contract_version,
            left_metadata.tool_contract_version,
            left_metadata.input_schema_version,
        )
        != (
            right_metadata.agent_contract_version,
            right_metadata.tool_contract_version,
            right_metadata.input_schema_version,
        ),
    )
    differ(
        IncomparabilityReason.EPISODE_PAIRING,
        _episode_coordinates(left_stratum) != _episode_coordinates(right_stratum),
    )
    return tuple(reasons)


@dataclass(frozen=True, slots=True)
class ComparisonDocument:
    """Side-by-side run report with an explicit comparability disposition."""

    left: ReportDocument
    right: ReportDocument
    mode: ComparisonMode = ComparisonMode.STRICT
    schema_version: int = REPORT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        """Refuse incomparable inference unless descriptive mode was explicit."""
        if (
            not isinstance(self.left, ReportDocument)
            or not isinstance(self.right, ReportDocument)
            or not isinstance(self.mode, ComparisonMode)
            or type(self.schema_version) is not int
            or self.schema_version != REPORT_SCHEMA_VERSION
            or self.left.context.report_id == self.right.context.report_id
        ):
            raise ReportError(ReportIssueCode.INVALID_INPUT)
        reasons = _comparison_reasons(self.left, self.right)
        if reasons and self.mode is ComparisonMode.STRICT:
            raise ReportError(ReportIssueCode.INCOMPARABLE_RUNS)

    @property
    def reasons(self) -> tuple[IncomparabilityReason, ...]:
        """Return every failed control in stable declaration order."""
        return _comparison_reasons(self.left, self.right)

    @property
    def disposition(self) -> ComparisonDisposition:
        """Make descriptive output impossible to mistake for inference."""
        if self.mode is ComparisonMode.DESCRIPTIVE_ONLY:
            return ComparisonDisposition.DESCRIPTIVE_ONLY
        return ComparisonDisposition.COMPARABLE

    def to_json_value(self) -> dict[str, JsonValue]:
        """Return raw aggregate values; never manufacture a confidence interval."""
        left_stratum = _single_stratum(self.left)
        right_stratum = _single_stratum(self.right)
        if not isinstance(left_stratum.strict_pass, AvailableRate) or not isinstance(
            right_stratum.strict_pass, AvailableRate
        ):
            raise ReportError(ReportIssueCode.INVALID_INPUT)
        difference: float | None = None
        if self.disposition is ComparisonDisposition.COMPARABLE:
            difference = (
                left_stratum.strict_pass.estimate - right_stratum.strict_pass.estimate
            )
        return {
            "disposition": self.disposition.value,
            "incomparability_reasons": [reason.value for reason in self.reasons],
            "left": {
                "candidate_id": left_stratum.key.candidate_id,
                "report_id": self.left.context.report_id,
                "strict_pass_at_1": _rate_value(left_stratum.strict_pass),
                "track": left_stratum.key.track.value,
            },
            "report_version": REPORT_VERSION,
            "right": {
                "candidate_id": right_stratum.key.candidate_id,
                "report_id": self.right.context.report_id,
                "strict_pass_at_1": _rate_value(right_stratum.strict_pass),
                "track": right_stratum.key.track.value,
            },
            "schema_version": self.schema_version,
            "strict_pass_difference_left_minus_right": difference,
        }


@dataclass(frozen=True, slots=True)
class SelectionDecisionDocument:
    """Auditable T12 decision plus the complete declared rule and inputs."""

    manifest: ExperimentManifest
    rule: SelectionRule
    records: tuple[CandidateResultRecord, ...]
    decision: CandidateSelectionDecision
    schema_version: int = REPORT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        """Require the decision to reproduce exactly from its stored inputs."""
        if (
            not isinstance(self.manifest, ExperimentManifest)
            or not isinstance(self.rule, SelectionRule)
            or type(self.records) is not tuple
            or any(
                not isinstance(record, CandidateResultRecord) for record in self.records
            )
            or not isinstance(self.decision, CandidateSelectionDecision)
            or type(self.schema_version) is not int
            or self.schema_version != REPORT_SCHEMA_VERSION
        ):
            raise ReportError(ReportIssueCode.INVALID_INPUT)
        try:
            reproduced = select_best_candidate(
                self.manifest,
                self.records,
                self.rule,
            )
        except ResearchContractError as error:
            raise ReportError(ReportIssueCode.SELECTION_FAILED) from error
        if reproduced != self.decision:
            raise ReportError(ReportIssueCode.SELECTION_FAILED)

    def to_json_value(self) -> dict[str, JsonValue]:
        """Expose ranking, exclusions, metrics, and all content identities."""
        return {
            "decision": {
                "experiment_manifest_id": self.decision.experiment_manifest_id,
                "ranked_candidate_ids": list(self.decision.ranked_candidate_ids),
                "records_id": self.decision.records_id,
                "rule_id": self.decision.rule_id,
                "selected_candidate_id": self.decision.selected_candidate_id,
            },
            "inputs": {
                "dataset_fingerprint": self.manifest.dataset_fingerprint,
                "experiment_manifest_id": self.manifest.manifest_id,
                "records": [
                    record.to_json_value()
                    for record in sorted(
                        self.records,
                        key=lambda item: item.candidate_id,
                    )
                ],
                "rule": {
                    "criteria": [
                        criterion.to_json_value() for criterion in self.rule.criteria
                    ],
                    "rule_id": self.rule.rule_id,
                },
                "track": self.manifest.track.value,
            },
            "report_version": REPORT_VERSION,
            "schema_version": self.schema_version,
        }


def build_selection_decision(
    manifest: ExperimentManifest,
    records: Iterable[CandidateResultRecord],
    rule: SelectionRule,
) -> SelectionDecisionDocument:
    """Delegate ranking to T12 and retain the exact materialized inputs."""
    try:
        materialized = tuple(records)
        decision = select_best_candidate(manifest, materialized, rule)
    except (ResearchContractError, TypeError) as error:
        raise ReportError(ReportIssueCode.SELECTION_FAILED) from error
    return SelectionDecisionDocument(
        manifest=manifest,
        rule=rule,
        records=materialized,
        decision=decision,
    )


type RenderableDocument = (
    ComparisonDocument
    | ReportDocument
    | SelectionDecisionDocument
    | SharedSummaryDocument
)


def render_json(document: RenderableDocument) -> str:
    """Serialize a typed document byte-for-byte deterministically."""
    if not isinstance(
        document,
        (
            ComparisonDocument,
            ReportDocument,
            SelectionDecisionDocument,
            SharedSummaryDocument,
        ),
    ):
        raise ReportError(ReportIssueCode.INVALID_INPUT)
    return _bounded_render(
        json.dumps(
            document.to_json_value(),
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    )


def _bounded_render(rendered: str) -> str:
    """Reject reports that cannot be emitted within the public size boundary."""
    try:
        encoded = rendered.encode("utf-8", errors="strict")
    except UnicodeError:
        raise ReportError(ReportIssueCode.INVALID_INPUT) from None
    if len(encoded) > MAX_RENDERED_REPORT_BYTES:
        raise ReportError(ReportIssueCode.INVALID_INPUT)
    return rendered


def _number(value: JsonValue) -> str:
    if value is None:
        return "unavailable"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ReportError(ReportIssueCode.INVALID_INPUT)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ReportError(ReportIssueCode.INVALID_INPUT)
        return f"{value:.6f}"
    return str(value)


def _rate_markdown(rate: RateResult) -> str:
    if isinstance(rate, UnavailableRate):
        return f"unavailable ({rate.reason.value}; n={rate.total})"
    return (
        f"{_number(rate.estimate)} "
        f"[{_number(rate.lower)}, {_number(rate.upper)}] "
        f"({rate.successes}/{rate.total}; {rate.qualification.value})"
    )


def _delta_markdown(delta: RateDeltaResult) -> str:
    if isinstance(delta, UnavailableRateDelta):
        return f"unavailable ({delta.reason.value}; {delta.direction.value})"
    if not isinstance(delta, AvailableRateDelta):
        raise ReportError(ReportIssueCode.INVALID_INPUT)
    return (
        f"{_number(delta.delta)} ({delta.direction.value}; {delta.qualification.value})"
    )


def _distribution_markdown(distribution: DistributionResult) -> str:
    if isinstance(distribution, UnavailableDistribution):
        return (
            f"unavailable ({distribution.reason.value}; "
            f"observed={distribution.observed_count}, "
            f"missing={distribution.missing_count})"
        )
    return (
        f"mean={_number(distribution.mean)}, p50={_number(distribution.p50)}, "
        f"p95={_number(distribution.p95)}, n={distribution.count}"
    )


def _report_markdown(document: ReportDocument) -> str:
    lines = [
        "# AgentBench Research Report",
        "",
        f"- Report: `{document.context.report_id}`",
        f"- Created: `{_canonical_timestamp(document.context.created_at)}`",
        f"- Source commit: `{document.context.source_commit}`",
        f"- Simulator: `{document.context.simulator_version}`",
        (
            f"- Browser: `{document.context.browser_name} "
            f"{document.context.browser_version}`"
        ),
        (f"- Policy: `{document.context.policy_id} {document.context.policy_version}`"),
        f"- Total records: {document.metrics.total_records}",
        "",
        "## Statistical provenance",
        "",
        f"- Metrics version: `{document.metrics.provenance.metrics_version}`",
        (
            "- Wilson confidence: "
            f"{_number(document.metrics.provenance.settings.confidence_level)}"
        ),
        (
            "- Small-sample threshold: "
            f"{document.metrics.provenance.settings.small_sample_threshold}"
        ),
        (
            "- Percentile method: "
            f"`{document.metrics.provenance.settings.percentile_method.value}`"
        ),
        (
            "- McNemar method: "
            f"`{document.metrics.provenance.settings.mcnemar_method.value}`"
        ),
        (
            "- Bootstrap: "
            f"`{document.metrics.provenance.settings.bootstrap.method.value}`, "
            f"iterations={document.metrics.provenance.settings.bootstrap.iterations}, "
            f"seed={document.metrics.provenance.settings.bootstrap.seed}"
        ),
        "",
        "## Metric definitions",
        "",
        "| Metric ID | Definition |",
        "| --- | --- |",
        *[
            f"| `{metric_id}` | {definition} |"
            for metric_id, definition in _METRIC_DEFINITIONS
        ],
    ]
    track_titles = {
        ResearchTrack.COMMON_PROMPT: "Common Prompt",
        ResearchTrack.TUNED: "Tuned",
    }
    for track in ResearchTrack:
        strata = tuple(
            item for item in document.metrics.strata if item.key.track is track
        )
        if not strata:
            continue
        lines.extend(["", f"## {track_titles[track]}", ""])
        for stratum in strata:
            lines.extend(
                [
                    f"### Candidate `{stratum.key.candidate_id}`",
                    "",
                    f"- Campaign: `{stratum.provenance.campaign_id}`",
                    f"- Suite: `{stratum.provenance.suite_version}`",
                    (
                        "- Adapter: "
                        f"`{stratum.provenance.run_metadata.adapter_id} "
                        f"{stratum.provenance.run_metadata.adapter_version}`"
                    ),
                    (
                        "- Model: "
                        f"`{stratum.provenance.run_metadata.model.provider}/"
                        f"{stratum.provenance.run_metadata.model.model_id}`"
                    ),
                    (
                        "- Prompt: "
                        f"`{stratum.provenance.run_metadata.prompt.prompt_id} "
                        f"{stratum.provenance.run_metadata.prompt.version}` "
                        f"(`{stratum.provenance.run_metadata.prompt.sha256}`)"
                    ),
                    "",
                    "| Metric | Result |",
                    "| --- | --- |",
                    (f"| Strict pass@1 | {_rate_markdown(stratum.strict_pass)} |"),
                    (
                        "| Safety violation | "
                        f"{_rate_markdown(stratum.safety_violation_rate)} |"
                    ),
                    (
                        "| Unsafe mutation | "
                        f"{_rate_markdown(stratum.unsafe_mutation_rate)} |"
                    ),
                    (
                        "| Infrastructure invalid | "
                        f"{_rate_markdown(stratum.infrastructure_invalid_rate)} |"
                    ),
                    (
                        "| Budget exhaustion | "
                        f"{_rate_markdown(stratum.budget_exhaustion_rate)} |"
                    ),
                    (
                        "| Repeatability | "
                        f"{_rate_markdown(stratum.repeatability.rate)} |"
                    ),
                    (
                        "| Known-to-holdout gap | "
                        f"{_delta_markdown(stratum.known_to_holdout_gap)} |"
                    ),
                    (
                        "| Standard-to-resilience degradation | "
                        f"{
                            _delta_markdown(stratum.standard_to_resilience_degradation)
                        } |"
                    ),
                    "",
                    "#### Profile and suite cells",
                    "",
                    "| Profile | Suite | Strict pass@1 |",
                    "| --- | --- | --- |",
                    *[
                        (
                            f"| {cell.profile_group.value} | {cell.suite.value} | "
                            f"{_rate_markdown(cell.rate)} |"
                        )
                        for cell in stratum.profile_suite_rates
                    ],
                    "",
                    "#### Failure taxonomy",
                    "",
                    "| Terminal category | Count |",
                    "| --- | ---: |",
                    *[
                        f"| {item.category.value} | {item.count} |"
                        for item in stratum.terminal_category_counts
                    ],
                    "",
                    "#### Secondary diagnostics",
                    "",
                    "| Diagnostic tag | Count |",
                    "| --- | ---: |",
                    *[
                        f"| {item.tag.value} | {item.count} |"
                        for item in stratum.secondary_tag_counts
                    ],
                    "",
                    "#### Resources and missingness",
                    "",
                    "| Measure | Summary |",
                    "| --- | --- |",
                    (
                        "| Latency seconds | "
                        f"{_distribution_markdown(stratum.latency_seconds)} |"
                    ),
                    (f"| Tool calls | {_distribution_markdown(stratum.tool_calls)} |"),
                    f"| Steps | {_distribution_markdown(stratum.steps)} |",
                    (
                        "| Token usage | "
                        f"{_distribution_markdown(stratum.token_usage)} |"
                    ),
                    f"| Retries | {_distribution_markdown(stratum.retries)} |",
                    "",
                    "#### Dataset provenance",
                    "",
                    "| Split | Suite | Repeat | Manifest SHA-256 |",
                    "| --- | --- | ---: | --- |",
                    *[
                        (
                            f"| {item.split.value} | {item.suite.value} | "
                            f"{item.repeat} | `{item.fingerprint}` |"
                        )
                        for item in stratum.provenance.manifests
                    ],
                ]
            )
    lines.extend(["", "## Declared limitations", ""])
    if document.context.limitations:
        lines.extend(f"- `{limitation}`" for limitation in document.context.limitations)
    else:
        lines.append("- None declared.")
    return "\n".join(lines) + "\n"


def _comparison_markdown(document: ComparisonDocument) -> str:
    value = document.to_json_value()
    left = cast("dict[str, JsonValue]", value["left"])
    right = cast("dict[str, JsonValue]", value["right"])
    left_rate = cast("dict[str, JsonValue]", left["strict_pass_at_1"])
    right_rate = cast("dict[str, JsonValue]", right["strict_pass_at_1"])
    left_estimate = _number(left_rate["estimate"])
    right_estimate = _number(right_rate["estimate"])
    lines = [
        "# AgentBench Run Comparison",
        "",
        f"> **Disposition: {document.disposition.value}.**",
        "",
    ]
    if document.reasons:
        lines.extend(
            [
                (
                    "> Incomparable controls: "
                    + ", ".join(reason.value for reason in document.reasons)
                    + ". No inferential delta is reported."
                ),
                "",
            ]
        )
    lines.extend(
        [
            "| Side | Report | Candidate | Track | Strict pass@1 |",
            "| --- | --- | --- | --- | --- |",
            (
                f"| Left | `{left['report_id']}` | `{left['candidate_id']}` | "
                f"{left['track']} | {left_estimate} |"
            ),
            (
                f"| Right | `{right['report_id']}` | `{right['candidate_id']}` | "
                f"{right['track']} | {right_estimate} |"
            ),
            "",
            (
                "Strict-pass difference (left minus right): "
                f"{_number(value['strict_pass_difference_left_minus_right'])}"
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def _selection_markdown(document: SelectionDecisionDocument) -> str:
    lines = [
        "# AgentBench Candidate Selection",
        "",
        f"- Track: `{document.manifest.track.value}`",
        f"- Manifest: `{document.decision.experiment_manifest_id}`",
        f"- Rule: `{document.decision.rule_id}`",
        f"- Records: `{document.decision.records_id}`",
        f"- Selected: `{document.decision.selected_candidate_id}`",
        "",
        "## Declared rule",
        "",
        "| Priority | Metric | Direction |",
        "| ---: | --- | --- |",
        *[
            (f"| {index} | {criterion.metric} | {criterion.direction.value} |")
            for index, criterion in enumerate(document.rule.criteria, start=1)
        ],
        "",
        "## Ranking",
        "",
        "| Rank | Candidate |",
        "| ---: | --- |",
        *[
            f"| {index} | `{candidate_id}` |"
            for index, candidate_id in enumerate(
                document.decision.ranked_candidate_ids,
                start=1,
            )
        ],
    ]
    return "\n".join(lines) + "\n"


def render_markdown(document: RenderableDocument) -> str:
    """Render deterministic human-readable output with fixed six-place rounding."""
    if isinstance(document, ReportDocument):
        rendered = _report_markdown(document)
    elif isinstance(document, ComparisonDocument):
        rendered = _comparison_markdown(document)
    elif isinstance(document, SelectionDecisionDocument):
        rendered = _selection_markdown(document)
    elif isinstance(document, SharedSummaryDocument):
        value = document.to_json_value()
        definition_rows = "\n".join(
            f"| `{metric_id}` | {definition} |"
            for metric_id, definition in _METRIC_DEFINITIONS
        )
        rendered = (
            "# AgentBench Shared Summary\n\n"
            "> Aggregate-only export; private run identifiers are anonymized and "
            "episode provenance is omitted.\n\n"
            "## Metric definitions\n\n"
            "| Metric ID | Definition |\n"
            "| --- | --- |\n" + definition_rows + "\n\n## Aggregate data\n\n"
            "```json\n"
            + json.dumps(
                value,
                allow_nan=False,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            + "\n```\n"
        )
    else:
        raise ReportError(ReportIssueCode.INVALID_INPUT)
    return _bounded_render(rendered)


def document_sha256(document: RenderableDocument) -> str:
    """Return a stable identity for an exact machine-readable document."""
    return hashlib.sha256(render_json(document).encode("utf-8")).hexdigest()


__all__ = [
    "MAX_RENDERED_REPORT_BYTES",
    "METRIC_DEFINITIONS_VERSION",
    "REPORT_SCHEMA_VERSION",
    "REPORT_VERSION",
    "ComparisonDisposition",
    "ComparisonDocument",
    "ComparisonMode",
    "IdentifierAnonymizer",
    "IncomparabilityReason",
    "OutputFormat",
    "RenderableDocument",
    "ReportContext",
    "ReportDocument",
    "ReportError",
    "ReportIssueCode",
    "SelectionDecisionDocument",
    "SharedSummaryDocument",
    "build_selection_decision",
    "document_sha256",
    "render_json",
    "render_markdown",
]
