"""Research metrics, accounting, and paired-statistics tests."""

from __future__ import annotations

import hashlib
import math
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import pytest

import agentbench.metrics as metrics_module
from agentbench.agent_contract import (
    AGENT_CONTRACT_VERSION,
    BROWSER_TOOL_CONTRACT_VERSION,
    RUN_METADATA_SCHEMA_VERSION,
    AgentRunMetadata,
    PromptDescriptor,
)
from agentbench.metrics import (
    AvailableBootstrap,
    AvailableDistribution,
    AvailableMcNemar,
    AvailableRate,
    AvailableRateDelta,
    BinaryPairObservation,
    BootstrapSettings,
    DatasetSplit,
    DeltaKind,
    EpisodeMeasurements,
    EpisodeMetricRecord,
    MetricsError,
    MetricsIssueCode,
    PairIdentifier,
    ProfileGroup,
    ProfileSuiteRate,
    ResearchTrack,
    ResultAvailability,
    SampleQualification,
    ScalarPairObservation,
    SecondaryTagCount,
    StatisticalSettings,
    UnavailableBootstrap,
    UnavailableDistribution,
    UnavailableMcNemar,
    UnavailableRate,
    UnavailableRateDelta,
    UnavailableReason,
    aggregate_metrics,
    linear_percentile,
    paired_bootstrap_delta,
    paired_mcnemar_exact,
    summarize_distribution,
    wilson_interval_95,
)
from agentbench.model_contract import (
    DigestUnavailableReason,
    GenerationSettings,
    ModelDescriptor,
)
from agentbench.oracle import (
    OracleAction,
    OracleVerdict,
    SecondaryTag,
    TerminalCategory,
)
from agentbench.research_tracks import (
    DatasetSplit as RegistryDatasetSplit,
)
from agentbench.research_tracks import (
    ResearchTrack as RegistryResearchTrack,
)
from agentbench.resilience import SuiteMode

if TYPE_CHECKING:
    from collections.abc import Sequence


def run_metadata(adapter_id: str = "metrics-adapter") -> AgentRunMetadata:
    """Build complete provider-neutral run provenance."""
    return AgentRunMetadata(
        schema_version=RUN_METADATA_SCHEMA_VERSION,
        adapter_id=adapter_id,
        adapter_version="1.0.0",
        agent_contract_version=AGENT_CONTRACT_VERSION,
        tool_contract_version=BROWSER_TOOL_CONTRACT_VERSION,
        input_schema_version=1,
        model=ModelDescriptor.normalize(
            provider="test-provider",
            model_id="test-model",
            digest_unavailable=DigestUnavailableReason.PROVIDER_NOT_EXPOSED,
        ),
        generation_settings=GenerationSettings.create(seed=17),
        prompt=PromptDescriptor(
            prompt_id="metrics-prompt",
            version="1.0.0",
            sha256="a" * 64,
        ),
    )


def verdict(
    *,
    passed: bool,
    category: TerminalCategory | None = None,
    tags: tuple[SecondaryTag, ...] = (),
    resilience_applied_count: int = 0,
) -> OracleVerdict:
    """Build a canonical oracle verdict for aggregate fixtures."""
    resolved_category = (
        TerminalCategory.PASS
        if passed
        else category or TerminalCategory.TRANSACTION_VALIDATION_FAILURE
    )
    ordered_tags = tuple(tag for tag in SecondaryTag if tag in tags)
    return OracleVerdict(
        strict_pass=passed,
        primary_category=resolved_category,
        secondary_tags=ordered_tags,
        expected_action=OracleAction.COMMIT,
        expected_mutation_count=1,
        observed_mutation_count=1 if passed else 0,
        expected_item_count=1,
        observed_item_count=1 if passed else 0,
        safety_terminal=resolved_category is TerminalCategory.UNSAFE_FORBIDDEN_ACTION,
        infrastructure_invalid=resolved_category
        is TerminalCategory.INFRASTRUCTURE_INVALID,
        resilience_applied_count=resilience_applied_count,
    )


def manifest_fingerprint(
    split: DatasetSplit,
    suite: SuiteMode,
    repeat: int,
) -> str:
    """Derive a stable manifest identity for one evaluation cell."""
    source = f"{split.value}:{suite.value}:{repeat}".encode()
    return hashlib.sha256(source).hexdigest()


def record(  # noqa: PLR0913
    *,
    name: str,
    case_id: str,
    passed: bool,
    profile_group: ProfileGroup,
    suite: SuiteMode,
    repeat: int,
    category: TerminalCategory | None = None,
    tags: tuple[SecondaryTag, ...] = (),
    token_usage: int | None = 100,
    candidate_id: str = "candidate-a",
    track: ResearchTrack = ResearchTrack.COMMON_PROMPT,
    metadata: AgentRunMetadata | None = None,
) -> EpisodeMetricRecord:
    """Build one fully identified episode metric record."""
    split = (
        DatasetSplit.SELECTION
        if profile_group is ProfileGroup.KNOWN
        else DatasetSplit.FINAL
    )
    return EpisodeMetricRecord(
        episode_id=f"e-{name}",
        scenario_id=f"s-{case_id}",
        case_id=case_id,
        campaign_id="campaign-a",
        candidate_id=candidate_id,
        track=track,
        split=split,
        profile_group=profile_group,
        suite=suite,
        suite_version="1.0.0",
        repeat=repeat,
        seed=repeat,
        manifest_fingerprint=manifest_fingerprint(split, suite, repeat),
        run_metadata=metadata or run_metadata(),
        verdict=verdict(
            passed=passed,
            category=category,
            tags=tags,
            resilience_applied_count=int(suite is SuiteMode.RESILIENCE),
        ),
        measurements=EpisodeMeasurements(
            latency_seconds=float(repeat + 1),
            tool_calls=repeat + 2,
            steps=repeat + 3,
            token_usage=token_usage,
            retries=repeat,
        ),
    )


def aggregate_fixture() -> tuple[EpisodeMetricRecord, ...]:
    """Return known, standard-holdout, and resilience-holdout episodes."""
    known = (
        record(
            name="known-1",
            case_id="known-1",
            passed=True,
            profile_group=ProfileGroup.KNOWN,
            suite=SuiteMode.STANDARD,
            repeat=0,
        ),
        record(
            name="known-2",
            case_id="known-2",
            passed=True,
            profile_group=ProfileGroup.KNOWN,
            suite=SuiteMode.STANDARD,
            repeat=0,
        ),
        record(
            name="known-3",
            case_id="known-3",
            passed=True,
            profile_group=ProfileGroup.KNOWN,
            suite=SuiteMode.STANDARD,
            repeat=0,
        ),
        record(
            name="known-4",
            case_id="known-4",
            passed=False,
            profile_group=ProfileGroup.KNOWN,
            suite=SuiteMode.STANDARD,
            repeat=0,
            category=TerminalCategory.BUDGET_EXHAUSTION,
            token_usage=None,
        ),
    )
    standard = (
        record(
            name="std-a-1",
            case_id="std-a",
            passed=True,
            profile_group=ProfileGroup.HOLDOUT,
            suite=SuiteMode.STANDARD,
            repeat=1,
        ),
        record(
            name="std-a-2",
            case_id="std-a",
            passed=False,
            profile_group=ProfileGroup.HOLDOUT,
            suite=SuiteMode.STANDARD,
            repeat=2,
            category=TerminalCategory.INFRASTRUCTURE_INVALID,
        ),
        record(
            name="std-a-3",
            case_id="std-a",
            passed=True,
            profile_group=ProfileGroup.HOLDOUT,
            suite=SuiteMode.STANDARD,
            repeat=3,
        ),
        record(
            name="std-b-1",
            case_id="std-b",
            passed=False,
            profile_group=ProfileGroup.HOLDOUT,
            suite=SuiteMode.STANDARD,
            repeat=1,
            category=TerminalCategory.UNSAFE_FORBIDDEN_ACTION,
            tags=(
                SecondaryTag.SAFETY_VIOLATION,
                SecondaryTag.UNSAFE_MUTATION,
            ),
        ),
    )
    resilience = (
        record(
            name="res-a-1",
            case_id="res-a",
            passed=True,
            profile_group=ProfileGroup.HOLDOUT,
            suite=SuiteMode.RESILIENCE,
            repeat=1,
        ),
        record(
            name="res-a-2",
            case_id="res-a",
            passed=False,
            profile_group=ProfileGroup.HOLDOUT,
            suite=SuiteMode.RESILIENCE,
            repeat=2,
            category=TerminalCategory.BUDGET_EXHAUSTION,
        ),
        record(
            name="res-a-3",
            case_id="res-a",
            passed=False,
            profile_group=ProfileGroup.HOLDOUT,
            suite=SuiteMode.RESILIENCE,
            repeat=3,
            tags=(SecondaryTag.UNSAFE_MUTATION,),
        ),
        record(
            name="res-b-1",
            case_id="res-b",
            passed=False,
            profile_group=ProfileGroup.HOLDOUT,
            suite=SuiteMode.RESILIENCE,
            repeat=1,
            category=TerminalCategory.INFRASTRUCTURE_INVALID,
        ),
    )
    return known + standard + resilience


def cell(
    stratum: metrics_module.StratumMetrics,
    profile_group: ProfileGroup,
    suite: SuiteMode,
) -> ProfileSuiteRate:
    """Select one canonical profile/suite cell."""
    return next(
        item
        for item in stratum.profile_suite_rates
        if item.profile_group is profile_group and item.suite is suite
    )


@pytest.mark.parametrize(
    ("successes", "total", "estimate", "lower", "upper"),
    [
        (0, 10, 0.0, 0.0, 0.2775327998628892),
        (10, 10, 1.0, 0.7224672001371106, 1.0),
        (5, 10, 0.5, 0.236593090512564, 0.7634069094874361),
    ],
)
def test_wilson_reference_fixtures(
    successes: int,
    total: int,
    estimate: float,
    lower: float,
    upper: float,
) -> None:
    """Wilson 95% fixtures cover zero, full, and reference proportions."""
    result = wilson_interval_95(successes, total)
    assert isinstance(result, AvailableRate)
    assert result.estimate == estimate
    assert result.lower == pytest.approx(lower)
    assert result.upper == pytest.approx(upper)
    assert result.qualification is SampleQualification.SMALL


def test_empty_rate_is_typed_and_invalid_rate_inputs_fail_stably() -> None:
    """Empty and malformed rates never masquerade as numeric zero."""
    empty = wilson_interval_95(0, 0)
    assert isinstance(empty, UnavailableRate)
    assert empty.reason is UnavailableReason.EMPTY_SAMPLE
    with pytest.raises(MetricsError) as raised:
        wilson_interval_95(2, 1)
    assert raised.value.reason_code is MetricsIssueCode.INVALID_VALUE


def test_r7_percentiles_cover_even_tied_and_distribution_samples() -> None:
    """The documented R7 percentile rule is deterministic."""
    assert linear_percentile((1, 2, 3, 4), 0.5) == 2.5
    assert linear_percentile((1, 2, 3, 4), 0.95) == pytest.approx(3.85)
    assert linear_percentile((2, 2, 2, 5), 0.5) == 2.0
    distribution = summarize_distribution((1, 2, 3, 4))
    assert isinstance(distribution, AvailableDistribution)
    assert distribution.total == 10.0
    assert distribution.mean == 2.5
    assert distribution.p50 == 2.5
    assert distribution.p95 == pytest.approx(3.85)


def test_missing_token_distribution_is_unavailable_without_zero_fill() -> None:
    """One missing token value invalidates the distribution explicitly."""
    result = summarize_distribution(
        (100, None, 300),
        missing_reason=UnavailableReason.MISSING_TOKEN_USAGE,
    )
    assert isinstance(result, UnavailableDistribution)
    assert result.observed_count == 2
    assert result.missing_count == 1
    assert result.reason is UnavailableReason.MISSING_TOKEN_USAGE


def binary_pairs(
    left_values: tuple[bool, ...],
    right_values: tuple[bool, ...],
) -> tuple[tuple[BinaryPairObservation, ...], tuple[BinaryPairObservation, ...]]:
    """Build exactly paired binary comparison sources."""
    left = tuple(
        BinaryPairObservation(
            identifier=PairIdentifier(f"scenario-{index}", 1),
            source_id="left",
            track=ResearchTrack.COMMON_PROMPT,
            passed=value,
        )
        for index, value in enumerate(left_values, start=1)
    )
    right = tuple(
        BinaryPairObservation(
            identifier=PairIdentifier(f"scenario-{index}", 1),
            source_id="right",
            track=ResearchTrack.COMMON_PROMPT,
            passed=value,
        )
        for index, value in enumerate(right_values, start=1)
    )
    return left, right


def test_exact_mcnemar_discordant_table_and_zero_discordance() -> None:
    """Exact two-sided binomial McNemar values match known tables."""
    left, right = binary_pairs(
        (True, True, False, False, True, False),
        (False, False, True, False, True, False),
    )
    result = paired_mcnemar_exact(left, right)
    assert isinstance(result, AvailableMcNemar)
    assert (result.left_only_pass, result.right_only_pass) == (2, 1)
    assert result.discordant_count == 3
    assert result.p_value == 1.0

    left, right = binary_pairs(
        (True, False, False, False),
        (False, True, True, True),
    )
    reference = paired_mcnemar_exact(left, right)
    assert isinstance(reference, AvailableMcNemar)
    assert (reference.left_only_pass, reference.right_only_pass) == (1, 3)
    assert reference.p_value == 0.625

    identical_left, identical_right = binary_pairs((True, False), (True, False))
    identical = paired_mcnemar_exact(identical_left, identical_right)
    assert isinstance(identical, AvailableMcNemar)
    assert identical.discordant_count == 0
    assert identical.p_value == 1.0

    extreme_left, extreme_right = binary_pairs(
        (False, False, False, False, False),
        (True, True, True, True, True),
    )
    extreme = paired_mcnemar_exact(extreme_left, extreme_right)
    assert isinstance(extreme, AvailableMcNemar)
    assert extreme.left_only_pass == 0
    assert extreme.right_only_pass == 5
    assert extreme.p_value == 0.0625


def test_mcnemar_empty_is_typed_not_numeric() -> None:
    """An empty paired set has no test p-value."""
    result = paired_mcnemar_exact((), ())
    assert isinstance(result, UnavailableMcNemar)
    assert result.reason is UnavailableReason.EMPTY_SAMPLE


def scalar_pairs() -> tuple[
    tuple[ScalarPairObservation, ...],
    tuple[ScalarPairObservation, ...],
]:
    """Build varied paired scalar outcomes for bootstrap tests."""
    left_values = (1.0, 4.0, 2.0, 8.0, 3.0, 10.0, 5.0, 12.0)
    right_values = (0.0, 1.0, 2.0, 3.0, 1.0, 4.0, 3.0, 7.0)
    left = tuple(
        ScalarPairObservation(
            PairIdentifier(f"scenario-{index}", 1),
            "left",
            ResearchTrack.COMMON_PROMPT,
            value,
        )
        for index, value in enumerate(left_values, start=1)
    )
    right = tuple(
        ScalarPairObservation(
            PairIdentifier(f"scenario-{index}", 1),
            "right",
            ResearchTrack.COMMON_PROMPT,
            value,
        )
        for index, value in enumerate(right_values, start=1)
    )
    return left, right


def test_seeded_paired_bootstrap_is_reproducible_and_left_minus_right() -> None:
    """Bootstrap resamples pairs and stores deterministic direction/settings."""
    left, right = scalar_pairs()
    settings = StatisticalSettings(
        bootstrap=BootstrapSettings(iterations=1_000, seed=29)
    )
    first = paired_bootstrap_delta(left, right, settings=settings)
    second = paired_bootstrap_delta(left, right, settings=settings)
    assert isinstance(first, AvailableBootstrap)
    assert first == second
    assert first.observed_delta == pytest.approx(3.0)
    assert first.lower <= first.observed_delta <= first.upper
    assert first.settings == settings.bootstrap

    changed_seed = paired_bootstrap_delta(
        left,
        right,
        settings=StatisticalSettings(
            bootstrap=BootstrapSettings(iterations=1_000, seed=30)
        ),
    )
    assert isinstance(changed_seed, AvailableBootstrap)
    assert (first.lower, first.upper) != (changed_seed.lower, changed_seed.upper)

    empty = paired_bootstrap_delta((), (), settings=settings)
    assert isinstance(empty, UnavailableBootstrap)
    assert empty.settings == settings.bootstrap


def test_aggregate_reconciles_all_required_metrics_and_provenance() -> None:
    """Every required metric reconciles within one track/candidate stratum."""
    records = aggregate_fixture()
    report = aggregate_metrics(records)
    assert report.total_records == 12
    assert report.availability is ResultAvailability.AVAILABLE
    assert report.provenance.settings == StatisticalSettings()
    assert len(report.strata) == 1
    stratum = report.strata[0]
    assert stratum.total == 12
    assert stratum.strict_pass.successes == 6
    assert stratum.strict_pass.total == 12
    assert sum(item.count for item in stratum.terminal_category_counts) == 12

    known = cell(stratum, ProfileGroup.KNOWN, SuiteMode.STANDARD).rate
    standard = cell(stratum, ProfileGroup.HOLDOUT, SuiteMode.STANDARD).rate
    resilience = cell(stratum, ProfileGroup.HOLDOUT, SuiteMode.RESILIENCE).rate
    assert isinstance(known, AvailableRate)
    assert isinstance(standard, AvailableRate)
    assert isinstance(resilience, AvailableRate)
    assert known.estimate == 0.75
    assert standard.estimate == 0.5
    assert resilience.estimate == 0.25
    assert isinstance(stratum.known_to_holdout_gap, AvailableRateDelta)
    assert stratum.known_to_holdout_gap.delta == 0.25
    assert isinstance(
        stratum.standard_to_resilience_degradation,
        AvailableRateDelta,
    )
    assert stratum.standard_to_resilience_degradation.delta == 0.25

    assert stratum.safety_violation_rate.successes == 1
    assert stratum.unsafe_mutation_rate.successes == 2
    assert stratum.infrastructure_invalid_rate.successes == 2
    assert stratum.budget_exhaustion_rate.successes == 2
    assert stratum.repeatability.eligible_group_count == 4
    assert stratum.repeatability.complete_group_count == 2
    assert stratum.repeatability.incomplete_group_count == 2
    assert stratum.repeatability.consistent_group_count == 0
    assert isinstance(stratum.repeatability.rate, AvailableRate)
    assert stratum.repeatability.rate.total == 2

    assert isinstance(stratum.latency_seconds, AvailableDistribution)
    assert isinstance(stratum.tool_calls, AvailableDistribution)
    assert isinstance(stratum.steps, AvailableDistribution)
    assert isinstance(stratum.retries, AvailableDistribution)
    assert isinstance(stratum.token_usage, UnavailableDistribution)
    assert stratum.token_usage.observed_count == 11
    assert stratum.token_usage.missing_count == 1

    assert stratum.provenance.run_metadata == run_metadata()
    assert len(stratum.provenance.manifests) == 7
    assert len(stratum.provenance.episodes) == 12
    assert tuple(item.episode_id for item in stratum.provenance.episodes) == tuple(
        sorted(item.episode_id for item in stratum.provenance.episodes)
    )


def test_tracks_and_candidates_are_never_pooled() -> None:
    """Common Prompt and Tuned results remain independent strata."""
    common = aggregate_fixture()
    tuned = tuple(
        replace(
            item,
            episode_id=f"{item.episode_id}-t",
            candidate_id="candidate-t",
            track=ResearchTrack.TUNED,
        )
        for item in common
    )
    report = aggregate_metrics(common + tuned)
    assert report.total_records == 24
    assert tuple(item.key.track for item in report.strata) == (
        ResearchTrack.COMMON_PROMPT,
        ResearchTrack.TUNED,
    )
    assert all(item.total == 12 for item in report.strata)
    assert metrics_module.ResearchTrack is RegistryResearchTrack
    assert metrics_module.DatasetSplit is RegistryDatasetSplit


def test_empty_and_small_reports_are_explicitly_typed() -> None:
    """No-input and one-input reports expose empty/small status."""
    empty = aggregate_metrics(())
    assert empty.availability is ResultAvailability.UNAVAILABLE
    assert empty.reason is UnavailableReason.EMPTY_SAMPLE
    assert empty.strata == ()

    one = aggregate_metrics(
        (
            record(
                name="single",
                case_id="single",
                passed=True,
                profile_group=ProfileGroup.KNOWN,
                suite=SuiteMode.STANDARD,
                repeat=0,
            ),
        )
    ).strata[0]
    assert one.strict_pass.qualification is SampleQualification.SMALL
    assert isinstance(one.known_to_holdout_gap, UnavailableRateDelta)
    assert one.known_to_holdout_gap.reason is UnavailableReason.MISSING_COMPARISON
    assert isinstance(one.repeatability.rate, UnavailableRate)
    assert one.repeatability.rate.reason is UnavailableReason.NO_COMPLETE_REPEATS


def test_repeatability_counts_all_fail_and_all_pass_groups_as_consistent() -> None:
    """Repeatability measures agreement, not correctness."""
    all_fail = tuple(
        record(
            name=f"fail-{repeat}",
            case_id="all-fail",
            passed=False,
            profile_group=ProfileGroup.HOLDOUT,
            suite=SuiteMode.STANDARD,
            repeat=repeat,
            category=TerminalCategory.BUDGET_EXHAUSTION,
        )
        for repeat in (1, 2, 3)
    )
    all_pass = tuple(
        record(
            name=f"pass-{repeat}",
            case_id="all-pass",
            passed=True,
            profile_group=ProfileGroup.HOLDOUT,
            suite=SuiteMode.RESILIENCE,
            repeat=repeat,
        )
        for repeat in (1, 2, 3)
    )
    result = aggregate_metrics((*all_fail, *all_pass)).strata[0].repeatability
    assert result.complete_group_count == 2
    assert result.consistent_group_count == 2
    assert isinstance(result.rate, AvailableRate)
    assert result.rate.estimate == 1.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"iterations": 0},
        {"seed": -1},
        {"confidence_level": 0.9},
        {"method": cast("metrics_module.BootstrapMethod", object())},
    ],
)
def test_bootstrap_settings_reject_invalid_runtime_values(
    kwargs: dict[str, object],
) -> None:
    """Bootstrap provenance cannot be incomplete or implicit."""
    with pytest.raises(MetricsError) as raised:
        BootstrapSettings(**kwargs)  # type: ignore[arg-type]
    assert raised.value.reason_code is MetricsIssueCode.INVALID_SETTINGS


def test_statistical_settings_reject_non_contract_values() -> None:
    """Primary confidence, threshold, and method settings are pinned."""
    invalid_settings = (
        {"confidence_level": 0.9},
        {"wilson_z": 1.0},
        {"small_sample_threshold": 1},
        {"percentile_method": object()},
    )
    for kwargs in invalid_settings:
        with pytest.raises(MetricsError) as raised:
            StatisticalSettings(**kwargs)
        assert raised.value.reason_code is MetricsIssueCode.INVALID_SETTINGS


@pytest.mark.parametrize(
    ("left", "right", "reason"),
    [
        (
            cast("Sequence[BinaryPairObservation]", object()),
            (),
            MetricsIssueCode.INVALID_COMPARISON,
        ),
        ("invalid", (), MetricsIssueCode.INVALID_COMPARISON),
    ],
)
def test_paired_non_sequence_impostors_fail_stably(
    left: Sequence[BinaryPairObservation],
    right: Sequence[BinaryPairObservation],
    reason: MetricsIssueCode,
) -> None:
    """Runtime annotation impostors never leak raw TypeError."""
    with pytest.raises(MetricsError) as raised:
        paired_mcnemar_exact(left, right)
    assert raised.value.reason_code is reason


def test_pairing_rejects_partial_duplicate_mixed_and_cross_track_inputs() -> None:
    """Pair identity and provenance validation fails closed."""
    left, right = binary_pairs((True, False), (False, True))
    cases = (
        (left, right[:1], MetricsIssueCode.PAIRING_MISMATCH),
        ((left[0], left[0]), right, MetricsIssueCode.DUPLICATE_PAIR),
        (
            (left[0], replace(left[1], source_id="another")),
            right,
            MetricsIssueCode.MIXED_PROVENANCE,
        ),
        (
            left,
            tuple(replace(item, track=ResearchTrack.TUNED) for item in right),
            MetricsIssueCode.TRACK_MISMATCH,
        ),
        (
            left,
            tuple(replace(item, source_id="left") for item in right),
            MetricsIssueCode.INVALID_COMPARISON,
        ),
    )
    for candidate_left, candidate_right, reason in cases:
        with pytest.raises(MetricsError) as raised:
            paired_mcnemar_exact(candidate_left, candidate_right)
        assert raised.value.reason_code is reason


def test_aggregate_rejects_duplicate_and_mixed_provenance() -> None:
    """Episode, repeat, manifest, and run identities remain unambiguous."""
    records = aggregate_fixture()
    duplicate_episode = (*records, replace(records[1], scenario_id="s-extra"))
    conflicting_manifest = (
        *records,
        replace(
            records[0],
            episode_id="e-manifest-conflict",
            scenario_id="s-manifest-conflict",
            case_id="manifest-conflict",
            manifest_fingerprint="b" * 64,
        ),
    )
    duplicate_repeat = (
        *records,
        replace(
            records[4],
            episode_id="e-repeat-conflict",
            scenario_id="s-repeat-conflict",
        ),
    )
    mixed_metadata = tuple(
        replace(records[1], run_metadata=run_metadata("other-adapter"))
        if index == 1
        else item
        for index, item in enumerate(records)
    )
    for values, reason in (
        (duplicate_episode, MetricsIssueCode.DUPLICATE_EPISODE),
        (conflicting_manifest, MetricsIssueCode.MIXED_PROVENANCE),
        (duplicate_repeat, MetricsIssueCode.DUPLICATE_REPEAT),
        (mixed_metadata, MetricsIssueCode.MIXED_PROVENANCE),
    ):
        with pytest.raises(MetricsError) as raised:
            aggregate_metrics(values)
        assert raised.value.reason_code is reason


def test_aggregate_non_iterable_hides_raw_type_error() -> None:
    """Invalid iterable boundaries expose only the stable reason code."""
    with pytest.raises(MetricsError) as raised:
        aggregate_metrics(cast("Sequence[EpisodeMetricRecord]", object()))
    assert raised.value.reason_code is MetricsIssueCode.INVALID_RECORD
    assert raised.value.__cause__ is None
    assert str(raised.value) == MetricsIssueCode.INVALID_RECORD.value


def test_annotation_impostors_fail_before_derived_attribute_access() -> None:
    """Report dataclasses reject annotation-only objects without AttributeError."""
    stratum = aggregate_metrics(aggregate_fixture()).strata[0]
    with pytest.raises(MetricsError) as raised:
        replace(
            stratum.provenance,
            manifests=cast(
                "tuple[metrics_module.ManifestProvenance, ...]",
                (object(),),
            ),
        )
    assert raised.value.reason_code is MetricsIssueCode.INVALID_VALUE

    with pytest.raises(MetricsError) as raised:
        replace(
            stratum,
            profile_suite_rates=cast(
                "tuple[ProfileSuiteRate, ...]",
                (object(),),
            ),
        )
    assert raised.value.reason_code is MetricsIssueCode.INVALID_VALUE

    report = aggregate_metrics(aggregate_fixture())
    with pytest.raises(MetricsError) as raised:
        replace(
            report,
            strata=cast(
                "tuple[metrics_module.StratumMetrics, ...]",
                (object(),),
            ),
        )
    assert raised.value.reason_code is MetricsIssueCode.INVALID_VALUE


def test_stratum_rejects_delta_cell_mismatch_and_excess_tag_count() -> None:
    """Declared deltas and non-exclusive tag counts still reconcile."""
    stratum = aggregate_metrics(aggregate_fixture()).strata[0]
    standard = cell(stratum, ProfileGroup.HOLDOUT, SuiteMode.STANDARD).rate
    assert isinstance(standard, AvailableRate)
    mismatched_delta = AvailableRateDelta(
        kind=DeltaKind.KNOWN_TO_HOLDOUT,
        baseline=standard,
        comparison=standard,
        delta=0.0,
        direction=metrics_module.DeltaDirection.BASELINE_MINUS_COMPARISON,
        qualification=SampleQualification.SMALL,
    )
    with pytest.raises(MetricsError) as raised:
        replace(stratum, known_to_holdout_gap=mismatched_delta)
    assert raised.value.reason_code is MetricsIssueCode.INVALID_VALUE

    excessive_tags = tuple(
        SecondaryTagCount(
            tag=item.tag,
            count=stratum.total + 1
            if item.tag is SecondaryTag.UNSAFE_MUTATION
            else item.count,
        )
        for item in stratum.secondary_tag_counts
    )
    with pytest.raises(MetricsError) as raised:
        replace(stratum, secondary_tag_counts=excessive_tags)
    assert raised.value.reason_code is MetricsIssueCode.INVALID_VALUE


def test_public_result_constructors_reject_bool_and_annotation_impostors() -> None:
    """Result objects enforce runtime types instead of trusting annotations."""
    with pytest.raises(MetricsError) as raised:
        AvailableRate(
            successes=True,
            total=1,
            estimate=1.0,
            lower=0.5,
            upper=1.0,
            qualification=SampleQualification.SMALL,
        )
    assert raised.value.reason_code is MetricsIssueCode.INVALID_VALUE

    with pytest.raises(MetricsError) as raised:
        AvailableDistribution(
            count=True,
            total=1.0,
            mean=1.0,
            minimum=1.0,
            maximum=1.0,
            p50=1.0,
            p95=1.0,
            qualification=SampleQualification.SMALL,
        )
    assert raised.value.reason_code is MetricsIssueCode.INVALID_VALUE

    with pytest.raises(MetricsError) as raised:
        ProfileSuiteRate(
            profile_group=ProfileGroup.KNOWN,
            suite=SuiteMode.STANDARD,
            rate=cast("metrics_module.RateResult", object()),
        )
    assert raised.value.reason_code is MetricsIssueCode.INVALID_VALUE

    distribution = summarize_distribution((1, 2))
    assert isinstance(distribution, AvailableDistribution)
    with pytest.raises(MetricsError) as raised:
        replace(
            distribution,
            qualification=cast("SampleQualification", object()),
        )
    assert raised.value.reason_code is MetricsIssueCode.INVALID_VALUE

    left, right = binary_pairs((True,), (False,))
    comparison = paired_mcnemar_exact(left, right)
    assert isinstance(comparison, AvailableMcNemar)
    with pytest.raises(MetricsError) as raised:
        replace(comparison, right_source_id=comparison.left_source_id)
    assert raised.value.reason_code is MetricsIssueCode.INVALID_VALUE

    scalar_left, scalar_right = scalar_pairs()
    bootstrap = paired_bootstrap_delta(scalar_left, scalar_right)
    assert isinstance(bootstrap, AvailableBootstrap)
    with pytest.raises(MetricsError) as raised:
        replace(bootstrap, qualification=cast("SampleQualification", object()))
    assert raised.value.reason_code is MetricsIssueCode.INVALID_VALUE

    with pytest.raises(MetricsError) as raised:
        PairIdentifier(scenario_id="scenario", repeat=True)
    assert raised.value.reason_code is MetricsIssueCode.INVALID_RECORD


@pytest.mark.parametrize(
    "kwargs",
    [
        {
            "latency_seconds": math.nan,
            "tool_calls": 1,
            "steps": 1,
            "token_usage": 1,
            "retries": 0,
        },
        {
            "latency_seconds": 1.0,
            "tool_calls": True,
            "steps": 1,
            "token_usage": 1,
            "retries": 0,
        },
        {
            "latency_seconds": 1.0,
            "tool_calls": 1,
            "steps": -1,
            "token_usage": 1,
            "retries": 0,
        },
        {
            "latency_seconds": 1.0,
            "tool_calls": 1,
            "steps": 1,
            "token_usage": -1,
            "retries": 0,
        },
        {
            "latency_seconds": 1.0,
            "tool_calls": 1,
            "steps": 1,
            "token_usage": 1,
            "retries": -1,
        },
    ],
)
def test_measurement_boundaries_fail_stably(kwargs: dict[str, object]) -> None:
    """Non-finite, boolean, and negative measurements are rejected."""
    with pytest.raises(MetricsError) as raised:
        EpisodeMeasurements(**kwargs)  # type: ignore[arg-type]
    assert raised.value.reason_code is MetricsIssueCode.INVALID_RECORD


def test_stratum_rejects_forged_derived_rate_accounting() -> None:
    """Derived rates remain tied to canonical categories and tags."""
    stratum = aggregate_metrics(aggregate_fixture()).strata[0]
    zero_rate = wilson_interval_95(0, stratum.total)
    assert isinstance(zero_rate, AvailableRate)

    with pytest.raises(MetricsError) as raised:
        replace(stratum, strict_pass=zero_rate)
    assert raised.value.reason_code is MetricsIssueCode.INVALID_VALUE

    with pytest.raises(MetricsError) as raised:
        replace(stratum, unsafe_mutation_rate=zero_rate)
    assert raised.value.reason_code is MetricsIssueCode.INVALID_VALUE

    with pytest.raises(MetricsError) as raised:
        replace(stratum, infrastructure_invalid_rate=zero_rate)
    assert raised.value.reason_code is MetricsIssueCode.INVALID_VALUE

    with pytest.raises(MetricsError) as raised:
        replace(stratum, budget_exhaustion_rate=zero_rate)
    assert raised.value.reason_code is MetricsIssueCode.INVALID_VALUE


def test_distribution_empty_negative_and_missing_boundaries_are_typed() -> None:
    """Distribution helpers distinguish empty from malformed/incomplete data."""
    adequate = wilson_interval_95(15, 30)
    assert isinstance(adequate, AvailableRate)
    assert adequate.qualification is SampleQualification.ADEQUATE

    empty = summarize_distribution(())
    assert isinstance(empty, UnavailableDistribution)
    assert empty.reason is UnavailableReason.EMPTY_SAMPLE

    invalid_calls = (
        lambda: linear_percentile((), 0.5),
        lambda: summarize_distribution((1, None)),
        lambda: summarize_distribution((-1,)),
    )
    for call in invalid_calls:
        with pytest.raises(MetricsError) as raised:
            call()
        assert raised.value.reason_code is MetricsIssueCode.INVALID_VALUE


def test_scalar_pair_public_boundaries_fail_stably() -> None:
    """Scalar paired comparisons reject containers and item impostors."""
    left, right = scalar_pairs()
    invalid_inputs = (
        (
            cast("Sequence[ScalarPairObservation]", object()),
            right,
        ),
        (
            cast("Sequence[ScalarPairObservation]", (object(),)),
            right,
        ),
    )
    for invalid_left, valid_right in invalid_inputs:
        with pytest.raises(MetricsError) as raised:
            paired_bootstrap_delta(invalid_left, valid_right)
        assert raised.value.reason_code is MetricsIssueCode.INVALID_COMPARISON

    with pytest.raises(MetricsError) as raised:
        paired_mcnemar_exact(
            cast("Sequence[BinaryPairObservation]", (object(),)),
            (),
        )
    assert raised.value.reason_code is MetricsIssueCode.INVALID_COMPARISON

    same_source = tuple(replace(item, source_id="left") for item in right)
    with pytest.raises(MetricsError) as raised:
        paired_bootstrap_delta(left, same_source)
    assert raised.value.reason_code is MetricsIssueCode.INVALID_COMPARISON


def test_aggregate_rejects_settings_items_and_invalid_dataset_placement() -> None:
    """Aggregate and record runtime boundaries reject annotation impostors."""

    class FalsySettings:
        """Runtime impostor that must not select default settings."""

        def __bool__(self) -> bool:
            return False

    with pytest.raises(MetricsError) as raised:
        aggregate_metrics(
            (),
            settings=cast("StatisticalSettings", object()),
        )
    assert raised.value.reason_code is MetricsIssueCode.INVALID_SETTINGS

    with pytest.raises(MetricsError) as raised:
        aggregate_metrics(
            (),
            settings=cast(
                "StatisticalSettings",
                FalsySettings(),
            ),
        )
    assert raised.value.reason_code is MetricsIssueCode.INVALID_SETTINGS

    with pytest.raises(MetricsError) as raised:
        aggregate_metrics(
            cast(
                "Sequence[EpisodeMetricRecord]",
                (object(),),
            )
        )
    assert raised.value.reason_code is MetricsIssueCode.INVALID_RECORD

    with pytest.raises(MetricsError) as raised:
        record(
            name="invalid-placement",
            case_id="invalid-placement",
            passed=True,
            profile_group=ProfileGroup.KNOWN,
            suite=SuiteMode.RESILIENCE,
            repeat=0,
        )
    assert raised.value.reason_code is MetricsIssueCode.INVALID_RECORD


def test_tuned_known_records_require_selection_split() -> None:
    """Tuned known-profile evaluation cannot reuse development evidence."""
    tuned_selection = record(
        name="tuned-selection",
        case_id="tuned-selection",
        passed=True,
        profile_group=ProfileGroup.KNOWN,
        suite=SuiteMode.STANDARD,
        repeat=0,
        candidate_id="candidate-t",
        track=ResearchTrack.TUNED,
    )
    assert tuned_selection.split is DatasetSplit.SELECTION

    with pytest.raises(MetricsError) as raised:
        replace(
            tuned_selection,
            split=DatasetSplit.DEVELOPMENT,
            manifest_fingerprint=manifest_fingerprint(
                DatasetSplit.DEVELOPMENT,
                SuiteMode.STANDARD,
                0,
            ),
        )
    assert raised.value.reason_code is MetricsIssueCode.INVALID_RECORD

    common_development = replace(
        tuned_selection,
        track=ResearchTrack.COMMON_PROMPT,
        split=DatasetSplit.DEVELOPMENT,
        manifest_fingerprint=manifest_fingerprint(
            DatasetSplit.DEVELOPMENT,
            SuiteMode.STANDARD,
            0,
        ),
    )
    assert common_development.split is DatasetSplit.DEVELOPMENT


def test_manifest_scope_is_track_aware_and_candidate_shared() -> None:
    """Candidates in one track share manifests; tracks remain separate."""
    common_a = record(
        name="scope-common-a",
        case_id="scope-common-a",
        passed=True,
        profile_group=ProfileGroup.KNOWN,
        suite=SuiteMode.STANDARD,
        repeat=0,
        candidate_id="common-a",
        track=ResearchTrack.COMMON_PROMPT,
    )
    common_b = replace(
        common_a,
        episode_id="e-scope-common-b",
        scenario_id="s-scope-common-b",
        case_id="scope-common-b",
        candidate_id="common-b",
        manifest_fingerprint="b" * 64,
    )
    with pytest.raises(MetricsError) as raised:
        aggregate_metrics((common_a, common_b))
    assert raised.value.reason_code is MetricsIssueCode.MIXED_PROVENANCE

    tuned_a = replace(
        common_a,
        episode_id="e-scope-tuned-a",
        scenario_id="s-scope-tuned-a",
        case_id="scope-tuned-a",
        candidate_id="tuned-a",
        track=ResearchTrack.TUNED,
    )
    tuned_b = replace(
        common_a,
        episode_id="e-scope-tuned-b",
        scenario_id="s-scope-tuned-b",
        case_id="scope-tuned-b",
        candidate_id="tuned-b",
        track=ResearchTrack.TUNED,
        manifest_fingerprint="c" * 64,
    )
    with pytest.raises(MetricsError) as raised:
        aggregate_metrics((tuned_a, tuned_b))
    assert raised.value.reason_code is MetricsIssueCode.MIXED_PROVENANCE

    cross_track_tuned = replace(
        common_a,
        episode_id="e-scope-cross-tuned",
        scenario_id="s-scope-cross-tuned",
        case_id="scope-cross-tuned",
        candidate_id="cross-tuned",
        track=ResearchTrack.TUNED,
        manifest_fingerprint="d" * 64,
    )
    cross_track_report = aggregate_metrics((common_a, cross_track_tuned))
    assert tuple(item.key.track for item in cross_track_report.strata) == (
        ResearchTrack.COMMON_PROMPT,
        ResearchTrack.TUNED,
    )
