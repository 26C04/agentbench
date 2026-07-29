"""Concrete T15-T19 integration tests for T18 browser qualification."""
# ruff: noqa: FBT003

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from io import StringIO
from typing import TYPE_CHECKING, cast

import pytest

from agentbench.browser_ci import (
    BrowserCiConfigurationError,
    expected_public_browser_outcomes,
    logical_outcome_document,
)
from agentbench.browser_qualification import (
    BrowserCiArtifactProvider,
    BrowserCiEvidence,
    BrowserCiQualificationLink,
    load_browser_ci_qualification,
)
from agentbench.cli import main as cli_main
from agentbench.fake_agents import AbstainingFakeAgent
from agentbench.operator_cli import OperatorEnvironment
from agentbench.operator_services import (
    ArtifactReportLoader,
    RunnerExecutionBundle,
    VerifiedInputSnapshot,
    default_operator_service,
)
from agentbench.policy import BudgetState, Environment
from agentbench.reporting import ReportError
from agentbench.resilience import SuiteMode
from agentbench.results import (
    ArtifactOutputConfig,
    ArtifactSanitizer,
    ArtifactStore,
    RunRecord,
)
from agentbench.runner import (
    AgentInvocation,
    ArtifactProvider,
    ExecutionDependencies,
    FrozenRunPlan,
    RunFingerprints,
    create_suite_run_record,
    execution_outcome_class,
    freeze_run_plan,
    load_verified_episode_executions,
    persisted_result_fingerprint,
    suite_ledger_run_id,
)
from test_runner import (
    FakeBrowser,
    Runtime,
    StaticInvoker,
    _captured_json,
    _ledger,
    _operator_parent,
    _passing_execution,
    _single_suite_plan,
)

if TYPE_CHECKING:
    from pathlib import Path

    from agentbench.input_contract import JsonValue
    from agentbench.policy import Environment as PolicyEnvironment
    from agentbench.runner import EpisodeRuntime


_BROWSER_LOCK_SHA256 = "b" * 64
_DEPENDENCY_LOCK_SHA256 = "d" * 64
_CHROMIUM_VERSION = "149.0.7827.55"
_PRIVATE_SENTINELS = (
    "C:\\Users\\private\\browser.exe",
    "/home/private/.cache/chromium",
    "private-account@example.invalid",
    "credential-secret",
)


def _evidence_value(*, runs: int = 1) -> dict[str, object]:
    logical_sha256 = hashlib.sha256(
        logical_outcome_document(expected_public_browser_outcomes())
    ).hexdigest()
    return {
        "artifact_manifests": [
            {
                "run": run,
                "sha256": f"{run:064x}",
                "size_bytes": 128,
            }
            for run in range(1, runs + 1)
        ],
        "attempted_runs": runs,
        "browser_lock": {
            "chromium_revision": "1228",
            "chromium_version": _CHROMIUM_VERSION,
            "playwright_python": "1.61.0",
            "schema_version": 1,
        },
        "browser_lock_file": {
            "sha256": _BROWSER_LOCK_SHA256,
            "size_bytes": 129,
        },
        "completed_runs": runs,
        "dependency_lock": {
            "name": "uv.lock",
            "sha256": _DEPENDENCY_LOCK_SHA256,
            "size_bytes": 91_223,
        },
        "determinism": {
            "animations": "disabled",
            "clock": "2027-01-01T09:00:00.000Z",
            "locale": "en-US",
            "reduced_motion": "reduce",
            "retries": 0,
            "seed": 18_061,
            "timezone": "UTC",
            "viewport": {"height": 720, "width": 1280},
            "workers": 1,
        },
        "first_failure_reason": None,
        "first_failure_run": None,
        "installation": {
            "browser_metadata": {
                "sha256": "a" * 64,
                "size_bytes": 2_048,
            },
            "chromium_executable": {
                "sha256": "c" * 64,
                "size_bytes": 128 * 1024 * 1024,
            },
            "launched_chromium_version": _CHROMIUM_VERSION,
        },
        "logical_outcome_sha256": logical_sha256,
        "platform": "windows",
        "process_tree_reaped": True,
        "requested_runs": runs,
        "run_timeout_seconds": 600,
        "schema_version": 1,
    }


def _qualified_plan(episode_id: str) -> FrozenRunPlan:
    base = _single_suite_plan(episode_id, run_id=f"run-{episode_id}")
    fingerprints = RunFingerprints(
        source_commit=base.fingerprints.source_commit,
        protocol=base.fingerprints.protocol,
        dataset=base.fingerprints.dataset,
        environment=base.fingerprints.environment,
        simulator=base.fingerprints.simulator,
        browser=_BROWSER_LOCK_SHA256,
        agent=base.fingerprints.agent,
        dependency_lock=_DEPENDENCY_LOCK_SHA256,
    )
    return freeze_run_plan(
        run_id=base.run_id,
        campaign_id=base.campaign_id,
        seed=base.seed,
        fingerprints=fingerprints,
        episodes=(base.episodes[0].spec,),
    )


def _browser_parent(
    plan: FrozenRunPlan,
) -> tuple[RunRecord, ArtifactSanitizer]:
    parent, sanitizer = _operator_parent(
        plan,
        candidate_id="candidate-browser-qualified",
    )
    configuration = parent.effective_configuration.to_json_value()
    assert isinstance(configuration, dict)
    provenance = configuration["report_provenance"]
    assert isinstance(provenance, dict)
    browser = provenance["browser"]
    assert isinstance(browser, dict)
    browser["version"] = _CHROMIUM_VERSION
    safe_configuration = sanitizer.sanitize(
        cast("JsonValue", configuration),
        redact_business=False,
    )
    return (
        RunRecord.create(
            run_id=parent.run_id,
            campaign_id=parent.campaign_id,
            environment=parent.environment,
            started_at=parent.started_at,
            effective_configuration=safe_configuration,
        ),
        sanitizer,
    )


@dataclass(slots=True)
class _QualifiedProvider:
    plan: FrozenRunPlan
    parent: RunRecord
    sanitizer: ArtifactSanitizer
    artifact_provider: ArtifactProvider

    def probe(
        self,
        config: VerifiedInputSnapshot,
        environment: PolicyEnvironment,
    ) -> None:
        del config, environment

    def load(
        self,
        plan: VerifiedInputSnapshot,
        environment: PolicyEnvironment,
    ) -> RunnerExecutionBundle:
        assert plan.content == b"{}"
        assert environment is Environment.BENCHMARK
        return RunnerExecutionBundle(
            parent_run=self.parent,
            plan=self.plan,
            suite=SuiteMode.STANDARD,
            dependencies=ExecutionDependencies(
                AbstainingFakeAgent(),
                StaticInvoker(AgentInvocation(None, True, BudgetState())),
                cast("EpisodeRuntime", Runtime(FakeBrowser())),
            ),
            sanitizer=self.sanitizer,
            artifact_provider=self.artifact_provider,
        )


def test_operator_run_persists_selected_qualification_and_reports_safe_link(
    tmp_path: Path,
) -> None:
    """T18 -> T16 -> T15 -> T17 uses one runner/store and non-joinable reports."""
    evidence = BrowserCiEvidence.from_json(_evidence_value(runs=20))
    plan = _qualified_plan("episode-browser-qualified")
    parent, sanitizer = _browser_parent(plan)
    artifact_provider = BrowserCiArtifactProvider.bind(
        evidence=evidence,
        parent_run=parent,
        plan=plan,
        suite=SuiteMode.STANDARD,
        sanitizer=sanitizer,
        selected_episode_id=plan.episodes[0].episode_id,
    )
    provider = _QualifiedProvider(plan, parent, sanitizer, artifact_provider)
    service = default_operator_service(
        process_environment={"AGENTBENCH_CAMPAIGN_KEY_HEX": "a" * 64},
        execution_provider=provider,
    )
    plan_path = tmp_path / "plan.json"
    plan_path.write_text("{}", encoding="utf-8")
    output_root = tmp_path / "output"
    run_output = StringIO()

    assert (
        cli_main(
            [
                "run",
                "--plan",
                str(plan_path),
                "--output-root",
                str(output_root),
                "--environment",
                OperatorEnvironment.BENCHMARK.value,
            ],
            stdout=run_output,
            operator_service=service,
        )
        == 0
    )
    suite_run = create_suite_run_record(
        parent_run=parent,
        plan=plan,
        suite=SuiteMode.STANDARD,
        sanitizer=sanitizer,
    )
    result_root = ArtifactOutputConfig.for_run(
        run=suite_run,
        environment=Environment.BENCHMARK,
        base_root=output_root,
    ).root
    verified_store, verified_snapshot = ArtifactStore.open_latest_verified(
        root=result_root,
        sanitizer=ArtifactSanitizer(credential_sentinels=()),
    )
    executions = load_verified_episode_executions(
        verified_store,
        verified_snapshot,
    )
    assert len(executions) == 1
    qualification = load_browser_ci_qualification(
        verified_store,
        verified_snapshot,
        executions,
    )
    assert qualification is not None
    assert qualification.completed_runs == 20
    assert len(verified_snapshot.artifacts) == 2

    report_output = StringIO()
    assert (
        cli_main(
            ["report", str(result_root)],
            stdout=report_output,
            operator_service=service,
        )
        == 0
    )
    report = json.loads(report_output.getvalue())
    public_qualification = report["context"]["browser"]["qualification"]
    assert public_qualification == {
        "completed_runs": 20,
        "evidence_sha256": evidence.sha256,
        "platform": "windows",
    }
    serialized_qualification = json.dumps(public_qualification, sort_keys=True)
    for private_value in (
        qualification.artifact_record_id,
        qualification.episode_id,
        qualification.result_fingerprint,
        *_PRIVATE_SENTINELS,
    ):
        assert private_value not in serialized_qualification
    shared_output = StringIO()
    assert (
        cli_main(
            ["export-summary", str(result_root)],
            stdout=shared_output,
            operator_service=service,
        )
        == 0
    )
    for private_value in (
        qualification.artifact_record_id,
        qualification.episode_id,
        qualification.result_fingerprint,
        *_PRIVATE_SENTINELS,
    ):
        assert private_value not in shared_output.getvalue()
    loaded = ArtifactReportLoader().load_report(result_root)
    assert loaded.context.browser_qualification is not None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("logical_outcome_sha256", "0" * 64),
        ("runner_integration", "attached"),
        ("account", "private-account"),
    ],
)
def test_evidence_rejects_malformed_or_unsafe_fields(
    field: str,
    value: object,
) -> None:
    """Partial, logically false, and path/account extensible evidence fails closed."""
    raw = _evidence_value()
    raw[field] = value

    with pytest.raises(BrowserCiConfigurationError):
        BrowserCiEvidence.from_json(raw)


def test_evidence_rejects_partial_and_source_oversize_documents() -> None:
    """Evidence must be complete and retain each producer-side byte bound."""
    partial = _evidence_value()
    del partial["artifact_manifests"]
    oversized = _evidence_value()
    dependency = cast("dict[str, object]", oversized["dependency_lock"])
    dependency["size_bytes"] = 16 * 1024 * 1024 + 1

    with pytest.raises(BrowserCiConfigurationError):
        BrowserCiEvidence.from_json(partial)
    with pytest.raises(BrowserCiConfigurationError):
        BrowserCiEvidence.from_json(oversized)


def test_provider_rejects_staging_and_hidden_final_attachment() -> None:
    """T18 public evidence cannot relax T19 staging/final-evaluation controls."""
    evidence = BrowserCiEvidence.from_json(_evidence_value())
    plan = _qualified_plan("episode-browser-boundary")
    parent, sanitizer = _browser_parent(plan)
    staging_parent = RunRecord.create(
        run_id=parent.run_id,
        campaign_id=parent.campaign_id,
        environment=Environment.STAGING,
        started_at=parent.started_at,
        effective_configuration=sanitizer.sanitize(
            parent.effective_configuration.to_json_value(),
            redact_business=True,
        ),
    )
    hidden_spec = replace(
        plan.episodes[0].spec,
        split="final",
        visibility="hidden",
    )
    hidden_plan = freeze_run_plan(
        run_id=plan.run_id,
        campaign_id=plan.campaign_id,
        seed=plan.seed,
        fingerprints=plan.fingerprints,
        episodes=(hidden_spec,),
    )

    with pytest.raises(BrowserCiConfigurationError):
        BrowserCiArtifactProvider.bind(
            evidence=evidence,
            parent_run=staging_parent,
            plan=plan,
            suite=SuiteMode.STANDARD,
            sanitizer=sanitizer,
            selected_episode_id=plan.episodes[0].episode_id,
        )
    with pytest.raises(BrowserCiConfigurationError):
        BrowserCiArtifactProvider.bind(
            evidence=evidence,
            parent_run=parent,
            plan=hidden_plan,
            suite=SuiteMode.STANDARD,
            sanitizer=sanitizer,
            selected_episode_id=hidden_plan.episodes[0].episode_id,
        )


def _two_episode_plan() -> FrozenRunPlan:
    first = _single_suite_plan(
        "episode-browser-first",
        run_id="run-browser-source-first",
    )
    second = _single_suite_plan(
        "episode-browser-second",
        run_id="run-browser-source-second",
    )
    qualified = _qualified_plan("episode-browser-fingerprints")
    return freeze_run_plan(
        run_id="run-browser-two",
        campaign_id="campaign-browser-two",
        seed=37,
        fingerprints=qualified.fingerprints,
        episodes=(first.episodes[0].spec, second.episodes[0].spec),
    )


def test_provider_rejects_browser_and_dependency_fingerprint_mismatch() -> None:
    """Only the exact T16 frozen input identities can receive qualification."""
    evidence = BrowserCiEvidence.from_json(_evidence_value())
    plan = _qualified_plan("episode-browser-mismatch")
    for field in ("browser", "dependency_lock"):
        mismatched_fingerprints = replace(
            plan.fingerprints,
            **{field: "e" * 64},
        )
        mismatched_plan = freeze_run_plan(
            run_id=plan.run_id,
            campaign_id=plan.campaign_id,
            seed=plan.seed,
            fingerprints=mismatched_fingerprints,
            episodes=tuple(item.spec for item in plan.episodes),
        )
        parent, sanitizer = _browser_parent(mismatched_plan)

        with pytest.raises(BrowserCiConfigurationError):
            BrowserCiArtifactProvider.bind(
                evidence=evidence,
                parent_run=parent,
                plan=mismatched_plan,
                suite=SuiteMode.STANDARD,
                sanitizer=sanitizer,
                selected_episode_id=mismatched_plan.episodes[0].episode_id,
            )


def test_provider_attaches_only_selected_episode_and_exact_result() -> None:
    """A multi-episode suite receives one attachment on the selected result."""
    evidence = BrowserCiEvidence.from_json(_evidence_value())
    plan = _two_episode_plan()
    parent, sanitizer = _browser_parent(plan)
    selected = plan.episodes[1]
    provider = BrowserCiArtifactProvider.bind(
        evidence=evidence,
        parent_run=parent,
        plan=plan,
        suite=SuiteMode.STANDARD,
        sanitizer=sanitizer,
        selected_episode_id=selected.episode_id,
    )
    first_execution = _passing_execution(plan.episodes[0])
    selected_execution = _passing_execution(selected)

    assert provider(plan.episodes[0], first_execution) == ()
    captured = provider(selected, selected_execution)
    assert len(captured) == 1
    metadata = captured[0].record.metadata.to_json_value()
    assert isinstance(metadata, dict)
    linkage = metadata["linkage"]
    assert isinstance(linkage, dict)
    assert linkage["result_fingerprint"] == persisted_result_fingerprint(
        selected_execution,
        plan_id=provider.suite_plan_id,
        suite=SuiteMode.STANDARD,
        sanitizer=sanitizer,
        environment=Environment.BENCHMARK,
    )
    assert linkage["episode_id"] == selected.episode_id


def test_report_loader_rejects_claimed_malformed_qualification(
    tmp_path: Path,
) -> None:
    """A generic safe artifact cannot claim T18 without the exact linkage schema."""
    plan = _qualified_plan("episode-browser-malformed-claim")
    parent, sanitizer = _browser_parent(plan)
    ledger, store, _, _, _ = _ledger(
        tmp_path,
        plan,
        parent=parent,
        sanitizer=sanitizer,
    )
    planned = plan.episodes[0]
    execution = _passing_execution(planned)
    malformed = _captured_json(
        run_id=suite_ledger_run_id(plan, SuiteMode.STANDARD),
        episode_id=planned.episode_id,
        artifact_id="browser-ci-malformed-claim",
        outcome=execution_outcome_class(execution),
        sanitizer=sanitizer,
        environment=Environment.BENCHMARK,
        metadata_kind="browser_ci_qualification",
    )
    ledger.persist_execution(
        plan,
        suite=SuiteMode.STANDARD,
        execution=execution,
        artifacts=(malformed,),
    )

    with pytest.raises(ReportError):
        ArtifactReportLoader().load_report(store.config.root)


def test_report_loader_rejects_duplicate_claimed_qualifications(
    tmp_path: Path,
) -> None:
    """At most one selected result can anchor browser qualification in a ledger."""
    evidence = BrowserCiEvidence.from_json(_evidence_value())
    plan = _two_episode_plan()
    parent, sanitizer = _browser_parent(plan)
    ledger, store, _, _, _ = _ledger(
        tmp_path,
        plan,
        parent=parent,
        sanitizer=sanitizer,
    )
    for planned in plan.episodes:
        execution = _passing_execution(planned)
        provider = BrowserCiArtifactProvider.bind(
            evidence=evidence,
            parent_run=parent,
            plan=plan,
            suite=SuiteMode.STANDARD,
            sanitizer=sanitizer,
            selected_episode_id=planned.episode_id,
        )
        captured = provider(planned, execution)
        ledger.persist_execution(
            plan,
            suite=SuiteMode.STANDARD,
            execution=execution,
            artifacts=captured,
        )

    with pytest.raises(ReportError):
        ArtifactReportLoader().load_report(store.config.root)


@pytest.mark.parametrize(
    ("field", "unsafe"),
    [
        ("artifact_record_id", 7),
        ("evidence_sha256", []),
        ("platform", []),
        ("browser_version", 149),
        ("episode_id", []),
        ("result_fingerprint", {}),
    ],
)
def test_report_link_rejects_forged_types_without_leaking_type_errors(
    field: str,
    unsafe: object,
) -> None:
    """Malformed external values normalize to the stable T18 boundary error."""
    values: dict[str, object] = {
        "artifact_record_id": "a" * 64,
        "evidence_sha256": "b" * 64,
        "platform": "windows",
        "completed_runs": 1,
        "browser_version": _CHROMIUM_VERSION,
        "episode_id": "episode-safe",
        "result_fingerprint": "c" * 64,
    }
    values[field] = unsafe

    with pytest.raises(BrowserCiConfigurationError):
        BrowserCiQualificationLink(
            artifact_record_id=cast("str", values["artifact_record_id"]),
            evidence_sha256=cast("str", values["evidence_sha256"]),
            platform=cast("str", values["platform"]),
            completed_runs=cast("int", values["completed_runs"]),
            browser_version=cast("str", values["browser_version"]),
            episode_id=cast("str", values["episode_id"]),
            result_fingerprint=cast("str", values["result_fingerprint"]),
        )
