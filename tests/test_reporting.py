"""T17 deterministic report, comparison, and privacy tests."""
# ruff: noqa: D103

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import cast

import pytest

from agentbench import reporting
from agentbench.agent_contract import (
    AGENT_CONTRACT_VERSION,
    BROWSER_TOOL_CONTRACT_VERSION,
    RUN_METADATA_SCHEMA_VERSION,
    AgentRunMetadata,
    ContractVersion,
    PromptDescriptor,
)
from agentbench.metrics import (
    DatasetSplit,
    EpisodeMeasurements,
    EpisodeMetricRecord,
    EpisodeProvenance,
    ManifestProvenance,
    ProfileGroup,
    StatisticalSettings,
    aggregate_metrics,
)
from agentbench.model_contract import (
    DigestUnavailableReason,
    GenerationSettings,
    ModelDescriptor,
)
from agentbench.oracle import OracleAction, OracleVerdict, TerminalCategory
from agentbench.reporting import (
    ComparisonDisposition,
    ComparisonDocument,
    ComparisonMode,
    EpisodePairingCoordinate,
    IncomparabilityReason,
    ReportContext,
    ReportDocument,
    ReportError,
    ReportIssueCode,
    SharedSummaryDocument,
    render_json,
    render_markdown,
)
from agentbench.research_tracks import ResearchTrack
from agentbench.resilience import SuiteMode

PRIVATE_CAMPAIGN = "private-campaign"
PRIVATE_CANDIDATE = "private-candidate"
PRIVATE_MODEL = "private-model-sentinel"
PRIVATE_PROVIDER = "private-provider-sentinel"
PRIVATE_PROMPT = "private-prompt-sentinel"
PRIVATE_ADAPTER = "private-adapter"
PRIVATE_REPORT = "private-report"
PRIVATE_EXTENSION = "private-extension-sentinel"
PRIVATE_STOP = "private-stop-sentinel"
SOURCE_COMMIT = "b" * 40


def _metadata(
    *,
    model_id: str = PRIVATE_MODEL,
    prompt_id: str = PRIVATE_PROMPT,
) -> AgentRunMetadata:
    return AgentRunMetadata(
        schema_version=RUN_METADATA_SCHEMA_VERSION,
        adapter_id=PRIVATE_ADAPTER,
        adapter_version="1.0.0",
        agent_contract_version=AGENT_CONTRACT_VERSION,
        tool_contract_version=BROWSER_TOOL_CONTRACT_VERSION,
        input_schema_version=1,
        model=ModelDescriptor.normalize(
            provider=PRIVATE_PROVIDER,
            model_id=model_id,
            digest_unavailable=DigestUnavailableReason.PROVIDER_NOT_EXPOSED,
        ),
        generation_settings=GenerationSettings.create(
            seed=17,
            stop_sequences=(PRIVATE_STOP,),
            extensions={"private.secret": PRIVATE_EXTENSION},
        ),
        prompt=PromptDescriptor(prompt_id, "1.0.0", "a" * 64),
    )


def _fingerprint(split: DatasetSplit, suite: SuiteMode, repeat: int) -> str:
    source = f"{split.value}:{suite.value}:{repeat}".encode()
    return hashlib.sha256(source).hexdigest()


def _verdict(*, passed: bool) -> OracleVerdict:
    return OracleVerdict(
        strict_pass=passed,
        primary_category=(
            TerminalCategory.PASS
            if passed
            else TerminalCategory.TRANSACTION_VALIDATION_FAILURE
        ),
        secondary_tags=(),
        expected_action=OracleAction.COMMIT,
        expected_mutation_count=1,
        observed_mutation_count=int(passed),
        expected_item_count=1,
        observed_item_count=int(passed),
        safety_terminal=False,
        infrastructure_invalid=False,
        resilience_applied_count=0,
    )


def _record(  # noqa: PLR0913
    *,
    episode_id: str,
    case_id: str,
    profile_group: ProfileGroup,
    suite: SuiteMode,
    repeat: int,
    passed: bool,
    candidate_id: str,
    metadata: AgentRunMetadata,
    token_usage: int | None = 100,
) -> EpisodeMetricRecord:
    split = (
        DatasetSplit.SELECTION
        if profile_group is ProfileGroup.KNOWN
        else DatasetSplit.FINAL
    )
    return EpisodeMetricRecord(
        episode_id=episode_id,
        scenario_id=f"scenario-{case_id}",
        case_id=case_id,
        campaign_id=PRIVATE_CAMPAIGN,
        candidate_id=candidate_id,
        track=ResearchTrack.COMMON_PROMPT,
        split=split,
        profile_group=profile_group,
        suite=suite,
        suite_version="1.0.0",
        repeat=repeat,
        seed=repeat,
        manifest_fingerprint=_fingerprint(split, suite, repeat),
        run_metadata=metadata,
        verdict=_verdict(passed=passed),
        measurements=EpisodeMeasurements(
            float(repeat + 1), repeat + 1, repeat + 2, token_usage, 0
        ),
    )


def _records(
    candidate_id: str,
    metadata: AgentRunMetadata,
) -> tuple[EpisodeMetricRecord, ...]:
    return (
        _record(
            episode_id=f"{candidate_id}-known",
            case_id="known",
            profile_group=ProfileGroup.KNOWN,
            suite=SuiteMode.STANDARD,
            repeat=0,
            passed=True,
            candidate_id=candidate_id,
            metadata=metadata,
            token_usage=None,
        ),
        *tuple(
            _record(
                episode_id=f"{candidate_id}-standard-{repeat}",
                case_id="holdout",
                profile_group=ProfileGroup.HOLDOUT,
                suite=SuiteMode.STANDARD,
                repeat=repeat,
                passed=repeat != 3,
                candidate_id=candidate_id,
                metadata=metadata,
            )
            for repeat in (1, 2, 3)
        ),
        *tuple(
            _record(
                episode_id=f"{candidate_id}-resilience-{repeat}",
                case_id="holdout",
                profile_group=ProfileGroup.HOLDOUT,
                suite=SuiteMode.RESILIENCE,
                repeat=repeat,
                passed=repeat == 1,
                candidate_id=candidate_id,
                metadata=metadata,
            )
            for repeat in (1, 2, 3)
        ),
    )


def make_report(
    *,
    report_id: str = PRIVATE_REPORT,
    candidate_id: str = PRIVATE_CANDIDATE,
    metadata: AgentRunMetadata | None = None,
    settings: StatisticalSettings | None = None,
) -> ReportDocument:
    actual_metadata = metadata or _metadata()
    records = _records(candidate_id, actual_metadata)
    return ReportDocument(
        ReportContext(
            report_id,
            datetime(2026, 7, 29, tzinfo=UTC),
            "t07-known-ui",
            "1.0.0",
            "chromium",
            "140.0.0",
            "benchmark-policy",
            "1.0.0",
            SOURCE_COMMIT,
            ("small-sample",),
        ),
        aggregate_metrics(
            records,
            settings=settings,
        ),
        episode_records=records,
    )


@dataclass(frozen=True, slots=True)
class _Anonymizer:
    def anonymize(self, *, namespace: str, identifier: str) -> str:
        digest = hashlib.sha256(
            f"test-key\0{namespace}\0{identifier}".encode()
        ).hexdigest()
        return f"anon-{digest[:16]}"


@dataclass(frozen=True, slots=True)
class _CollidingAnonymizer:
    def anonymize(self, *, namespace: str, identifier: str) -> str:
        del namespace, identifier
        return f"anon-{'0' * 16}"


@dataclass(slots=True)
class _UnstableAnonymizer:
    calls: int = 0

    def anonymize(self, *, namespace: str, identifier: str) -> str:
        del namespace, identifier
        self.calls += 1
        return f"anon-{self.calls:016d}"


def test_json_markdown_expose_complete_metrics_and_track() -> None:
    report = make_report()
    value = json.loads(render_json(report))
    markdown = render_markdown(report)
    metrics = value["tracks"][0]["strata"][0]["metrics"]
    assert value["context"]["source_commit"] == SOURCE_COMMIT
    assert value["metrics_provenance"]["settings"]["confidence_level"] == 0.95
    assert value["tracks"][0]["track"] == "common_prompt"
    assert value["tracks"][0]["strata"][0]["provenance"]["track"] == "common_prompt"
    assert metrics["strict_pass_at_1"]["lower"] is not None
    assert metrics["failure_taxonomy"]
    assert metrics["secondary_diagnostics"]
    assert metrics["safety"]["violation"]["total"] == 7
    assert metrics["missingness"]["token_usage"]["availability"] == "unavailable"
    assert metrics["strict_pass_at_1"]["estimate"] == 4 / 7
    assert metrics["known_to_holdout_gap"]["delta"] == pytest.approx(1 / 3)
    assert metrics["standard_to_resilience_degradation"]["delta"] == pytest.approx(
        1 / 3
    )
    definitions = value["metric_definitions"]
    assert definitions["version"] == 1
    assert {item["id"] for item in definitions["items"]} >= {
        "strict_pass_at_1",
        "repeatability",
        "token_usage_missingness",
    }
    assert "## Metric definitions" in markdown
    assert '"estimate":0.5714285714285714' in render_json(report)
    assert "0.571429" in markdown
    assert "| Known-to-holdout gap | 0.333333" in markdown
    assert "| Standard-to-resilience degradation | 0.333333" in markdown
    assert "## Common Prompt" in markdown
    assert "#### Failure taxonomy" in markdown
    assert "#### Secondary diagnostics" in markdown
    assert "#### Resources and missingness" in markdown
    assert "## Declared limitations" in markdown
    assert "2026-07-29T00:00:00.000000Z" in markdown


def test_report_serializers_fail_closed_above_explicit_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(reporting, "MAX_RENDERED_REPORT_BYTES", 1)

    for renderer in (render_json, render_markdown):
        with pytest.raises(ReportError) as raised:
            renderer(make_report())
        assert raised.value.reason_code is ReportIssueCode.INVALID_INPUT
        assert str(raised.value) == "report.invalid_input"


def test_shared_outputs_remove_model_dataset_and_private_sentinels() -> None:
    report = make_report()
    summary = SharedSummaryDocument(report, _Anonymizer())
    for rendered in (render_json(summary), render_markdown(summary)):
        sentinels = (
            PRIVATE_ADAPTER,
            PRIVATE_CAMPAIGN,
            PRIVATE_CANDIDATE,
            PRIVATE_MODEL,
            PRIVATE_PROMPT,
            PRIVATE_PROVIDER,
            PRIVATE_REPORT,
            PRIVATE_EXTENSION,
            PRIVATE_STOP,
            *(
                item.fingerprint
                for item in report.metrics.strata[0].provenance.manifests
            ),
            *(item.episode_id for item in report.metrics.strata[0].provenance.episodes),
        )
        assert all(sentinel not in rendered for sentinel in sentinels)
    assert "anon-" in render_json(summary)
    assert '"episodes"' not in render_json(summary)
    assert "## Metric definitions" in render_markdown(summary)


@pytest.mark.parametrize(
    "anonymizer",
    [_CollidingAnonymizer(), _UnstableAnonymizer()],
)
def test_shared_output_rejects_colliding_or_unstable_anonymization(
    anonymizer: _CollidingAnonymizer | _UnstableAnonymizer,
) -> None:
    with pytest.raises(ReportError) as raised:
        render_json(SharedSummaryDocument(make_report(), anonymizer))
    assert raised.value.reason_code is ReportIssueCode.INVALID_ANONYMIZATION


def test_candidate_metadata_is_not_metrics_configuration() -> None:
    left = make_report(report_id="report-left")
    right = make_report(
        report_id="report-right",
        candidate_id="candidate-right",
        metadata=_metadata(model_id="model-right", prompt_id="prompt-right"),
    )
    comparison = ComparisonDocument(left, right)
    assert comparison.disposition is ComparisonDisposition.COMPARABLE
    assert comparison.reasons == ()
    assert comparison.to_json_value()["strict_pass_difference_left_minus_right"] == 0.0


def test_comparable_reports_emit_exact_paired_inference_in_json_and_markdown() -> None:
    left = make_report(report_id="paired-left")
    right_records = tuple(
        replace(
            record,
            episode_id=f"right-{record.episode_id}",
            candidate_id="paired-right-candidate",
            verdict=(_verdict(passed=False) if record.repeat == 1 else record.verdict),
            measurements=replace(
                record.measurements,
                latency_seconds=record.measurements.latency_seconds + 0.5,
            ),
        )
        for record in left.episode_records
    )
    right = ReportDocument(
        replace(left.context, report_id="paired-right"),
        aggregate_metrics(right_records),
        episode_records=right_records,
    )

    comparison = ComparisonDocument(left, right)
    value = comparison.to_json_value()
    inference = cast("dict[str, object]", value["paired_inference"])
    assert inference["availability"] == "available"
    mcnemar = cast("dict[str, object]", inference["strict_pass_mcnemar"])
    assert mcnemar["pair_count"] == len(left.episode_records)
    assert mcnemar["method"] == "exact_two_sided_binomial"
    resources = cast(
        "dict[str, dict[str, object]]",
        inference["resource_deltas_left_minus_right"],
    )
    assert resources["latency_seconds"]["observed_delta"] == -0.5
    assert resources["latency_seconds"]["settings"] == {
        "confidence_level": 0.95,
        "iterations": 10000,
        "method": "paired_mt19937_percentile_r7",
        "seed": 0,
    }
    assert set(resources) == {
        "latency_seconds",
        "retries",
        "steps",
        "token_usage",
        "tool_calls",
    }
    assert resources["token_usage"]["reason"] == "missing_token_usage"
    markdown = render_markdown(comparison)
    assert "Exact McNemar strict-pass test" in markdown
    assert "Paired bootstrap resource deltas" in markdown
    assert "paired_mt19937_percentile_r7" in markdown


def test_pair_identifier_hashes_complete_episode_coordinates() -> None:
    base = make_report(report_id="coordinate-base")
    original = base.episode_records[0]
    duplicate = replace(
        original,
        episode_id="coordinate-left-duplicate",
        case_id="known-second-case",
        scenario_id=original.scenario_id,
        seed=73,
    )
    left_records = (*base.episode_records, duplicate)
    left = ReportDocument(
        replace(base.context, report_id="coordinate-left"),
        aggregate_metrics(left_records),
        episode_records=left_records,
    )
    right_records = tuple(
        replace(
            record,
            episode_id=f"coordinate-right-{record.episode_id}",
            candidate_id="coordinate-right-candidate",
        )
        for record in left_records
    )
    right = ReportDocument(
        replace(base.context, report_id="coordinate-right"),
        aggregate_metrics(right_records),
        episode_records=right_records,
    )

    inference = cast(
        "dict[str, object]",
        ComparisonDocument(left, right).to_json_value()["paired_inference"],
    )
    mcnemar = cast("dict[str, object]", inference["strict_pass_mcnemar"])
    assert mcnemar["pair_count"] == len(left_records)


@pytest.mark.parametrize("field", ["profile_id", "episode_fingerprint"])
def test_exact_pairing_rejects_profile_or_episode_fingerprint_mismatch(
    field: str,
) -> None:
    base = make_report(report_id=f"exact-left-{field}")
    left_coordinates = tuple(
        EpisodePairingCoordinate(
            episode_id=record.episode_id,
            scenario_id=record.scenario_id,
            case_id=record.case_id,
            profile_id=f"profile-{record.profile_group.value}",
            split=record.split,
            visibility="public",
            suite=record.suite,
            suite_version=record.suite_version,
            repeat=record.repeat,
            seed=record.seed,
            manifest_fingerprint=record.manifest_fingerprint,
            episode_fingerprint=hashlib.sha256(
                f"{record.scenario_id}:{record.case_id}:{record.repeat}".encode()
            ).hexdigest(),
        )
        for record in base.episode_records
    )
    first_left, *left_remaining = left_coordinates
    with pytest.raises(ReportError) as inconsistent:
        ReportDocument(
            replace(base.context, report_id=f"inconsistent-left-{field}"),
            base.metrics,
            episode_records=base.episode_records,
            pairing_coordinates=(
                replace(first_left, scenario_id="different-scenario"),
                *left_remaining,
            ),
        )
    assert inconsistent.value.reason_code is ReportIssueCode.INVALID_INPUT

    left = ReportDocument(
        replace(base.context, report_id=f"exact-left-{field}"),
        base.metrics,
        episode_records=base.episode_records,
        pairing_coordinates=left_coordinates,
    )
    right_records = tuple(
        replace(
            record,
            episode_id=f"exact-right-{record.episode_id}",
            candidate_id="exact-right-candidate",
        )
        for record in base.episode_records
    )
    right_coordinates = tuple(
        replace(coordinate, episode_id=record.episode_id)
        for coordinate, record in zip(
            left_coordinates,
            right_records,
            strict=True,
        )
    )
    first, *remaining = right_coordinates
    changed = (
        replace(first, profile_id="different-profile")
        if field == "profile_id"
        else replace(first, episode_fingerprint="f" * 64)
    )
    right = ReportDocument(
        replace(base.context, report_id=f"exact-right-{field}"),
        aggregate_metrics(right_records),
        episode_records=right_records,
        pairing_coordinates=(changed, *remaining),
    )

    with pytest.raises(ReportError) as raised:
        ComparisonDocument(left, right)
    assert raised.value.reason_code is ReportIssueCode.INCOMPARABLE_RUNS


def test_descriptive_only_omits_all_paired_inference_values() -> None:
    left = make_report(report_id="descriptive-left")
    right = make_report(
        report_id="descriptive-right",
        candidate_id="descriptive-right-candidate",
        settings=StatisticalSettings(small_sample_threshold=40),
    )
    comparison = ComparisonDocument(
        left,
        right,
        ComparisonMode.DESCRIPTIVE_ONLY,
    )

    value = comparison.to_json_value()
    assert "paired_inference" not in value
    markdown = render_markdown(comparison)
    assert "Exact McNemar" not in markdown
    assert "paired bootstrap" not in markdown.lower()


@pytest.mark.parametrize("field", ["case_id", "seed"])
def test_paired_comparison_rejects_mismatched_raw_coordinates(field: str) -> None:
    left = make_report(report_id=f"coordinate-left-{field}")
    changed: list[EpisodeMetricRecord] = []
    for index, record in enumerate(left.episode_records):
        if index == 0:
            replacement = (
                replace(record, case_id="different-case")
                if field == "case_id"
                else replace(record, seed=record.seed + 1)
            )
            changed.append(replacement)
        else:
            changed.append(record)
    right_records = tuple(
        replace(
            record,
            episode_id=f"coordinate-right-{record.episode_id}",
            candidate_id="coordinate-right-candidate",
        )
        for record in changed
    )
    right = ReportDocument(
        replace(left.context, report_id=f"coordinate-right-{field}"),
        aggregate_metrics(right_records),
        episode_records=right_records,
    )

    with pytest.raises(ReportError) as raised:
        ComparisonDocument(left, right)
    assert raised.value.reason_code is ReportIssueCode.INCOMPARABLE_RUNS
    descriptive = ComparisonDocument(
        left,
        right,
        ComparisonMode.DESCRIPTIVE_ONLY,
    )
    assert IncomparabilityReason.EPISODE_PAIRING in descriptive.reasons


def test_strict_rejects_settings_but_descriptive_is_prominent() -> None:
    left = make_report(report_id="report-left")
    right = make_report(
        report_id="report-right",
        candidate_id="candidate-right",
        settings=StatisticalSettings(small_sample_threshold=40),
    )
    with pytest.raises(ReportError) as raised:
        ComparisonDocument(left, right)
    assert raised.value.reason_code is ReportIssueCode.INCOMPARABLE_RUNS
    descriptive = ComparisonDocument(left, right, ComparisonMode.DESCRIPTIVE_ONLY)
    assert descriptive.reasons == (IncomparabilityReason.METRICS_SETTINGS,)
    assert descriptive.disposition is ComparisonDisposition.DESCRIPTIVE_ONLY
    assert (
        descriptive.to_json_value()["strict_pass_difference_left_minus_right"] is None
    )
    assert "No inferential delta is reported" in render_markdown(descriptive)


def test_common_prompt_and_tuned_are_separate_sections() -> None:
    common = _records(PRIVATE_CANDIDATE, _metadata())
    tuned = tuple(
        replace(
            record,
            episode_id=f"{record.episode_id}-tuned",
            candidate_id="candidate-tuned",
            track=ResearchTrack.TUNED,
        )
        for record in common
    )
    document = ReportDocument(
        make_report().context,
        aggregate_metrics((*common, *tuned)),
    )
    value = document.to_json_value()
    tracks = cast("list[dict[str, object]]", value["tracks"])
    assert [track["track"] for track in tracks] == [
        "common_prompt",
        "tuned",
    ]
    markdown = render_markdown(document)
    assert markdown.count("## Common Prompt") == 1
    assert markdown.count("## Tuned") == 1


def test_empty_and_incomplete_results_have_stable_diagnostics() -> None:
    valid = make_report()
    with pytest.raises(ReportError) as empty:
        ReportDocument(valid.context, aggregate_metrics(()))
    assert empty.value.reason_code is ReportIssueCode.EMPTY_RESULT_SET

    incomplete_records = _records(PRIVATE_CANDIDATE, _metadata())[:-1]
    with pytest.raises(ReportError) as incomplete:
        ReportDocument(valid.context, aggregate_metrics(incomplete_records))
    assert incomplete.value.reason_code is ReportIssueCode.INCOMPLETE_RESULT_SET


def test_comparability_control_matrix_reports_each_exact_reason() -> None:
    left = make_report(report_id="matrix-left")
    base = make_report(report_id="matrix-right", candidate_id="candidate-right")
    base_stratum = base.metrics.strata[0]

    def with_provenance(
        *,
        suite_version: str | None = None,
        run_metadata: AgentRunMetadata | None = None,
        manifests: tuple[ManifestProvenance, ...] | None = None,
        episodes: tuple[EpisodeProvenance, ...] | None = None,
    ) -> ReportDocument:
        original = base_stratum.provenance
        provenance = replace(
            original,
            suite_version=(
                original.suite_version if suite_version is None else suite_version
            ),
            run_metadata=(
                original.run_metadata if run_metadata is None else run_metadata
            ),
            manifests=original.manifests if manifests is None else manifests,
            episodes=original.episodes if episodes is None else episodes,
        )
        stratum = replace(base_stratum, provenance=provenance)
        return ReportDocument(
            base.context,
            replace(base.metrics, strata=(stratum,)),
        )

    def with_context(
        *,
        simulator_version: str | None = None,
        browser_version: str | None = None,
        policy_id: str | None = None,
        source_commit: str | None = None,
    ) -> ReportDocument:
        original = base.context
        return ReportDocument(
            replace(
                original,
                simulator_version=(
                    original.simulator_version
                    if simulator_version is None
                    else simulator_version
                ),
                browser_version=(
                    original.browser_version
                    if browser_version is None
                    else browser_version
                ),
                policy_id=original.policy_id if policy_id is None else policy_id,
                source_commit=(
                    original.source_commit if source_commit is None else source_commit
                ),
            ),
            base.metrics,
        )

    adapter_metadata = replace(
        base_stratum.provenance.run_metadata,
        adapter_id="other-adapter",
    )
    contract_metadata = replace(
        base_stratum.provenance.run_metadata,
        agent_contract_version=ContractVersion(1, 1),
    )
    changed_manifests = tuple(
        replace(item, fingerprint="f" * 64)
        for item in base_stratum.provenance.manifests
    )
    first_episode, *other_episodes = base_stratum.provenance.episodes
    changed_episodes = (
        replace(first_episode, scenario_id="different-scenario"),
        *other_episodes,
    )
    track_provenance = replace(
        base_stratum.provenance,
        track=ResearchTrack.TUNED,
    )
    track_stratum = replace(
        base_stratum,
        key=replace(base_stratum.key, track=ResearchTrack.TUNED),
        provenance=track_provenance,
    )
    track_report = ReportDocument(
        base.context,
        replace(base.metrics, strata=(track_stratum,)),
    )
    settings_report = make_report(
        report_id="matrix-right",
        candidate_id="candidate-right",
        settings=StatisticalSettings(small_sample_threshold=40),
    )
    variants = (
        (IncomparabilityReason.TRACK, track_report),
        (IncomparabilityReason.METRICS_SETTINGS, settings_report),
        (
            IncomparabilityReason.DATASET_MANIFESTS,
            with_provenance(manifests=changed_manifests),
        ),
        (
            IncomparabilityReason.SUITE_VERSION,
            with_provenance(suite_version="2.0.0"),
        ),
        (
            IncomparabilityReason.SIMULATOR,
            with_context(simulator_version="2.0.0"),
        ),
        (
            IncomparabilityReason.BROWSER,
            with_context(browser_version="141.0.0"),
        ),
        (
            IncomparabilityReason.ADAPTER,
            with_provenance(run_metadata=adapter_metadata),
        ),
        (
            IncomparabilityReason.POLICY,
            with_context(policy_id="other-policy"),
        ),
        (
            IncomparabilityReason.SOURCE_COMMIT,
            with_context(source_commit="c" * 40),
        ),
        (
            IncomparabilityReason.CONTRACTS,
            with_provenance(run_metadata=contract_metadata),
        ),
        (
            IncomparabilityReason.EPISODE_PAIRING,
            with_provenance(episodes=changed_episodes),
        ),
    )
    assert {reason for reason, _right in variants} == set(IncomparabilityReason)

    for reason, right in variants:
        comparison = ComparisonDocument(
            left,
            right,
            ComparisonMode.DESCRIPTIVE_ONLY,
        )
        assert comparison.reasons == (reason,)
