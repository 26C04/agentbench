"""Concrete T15/T16-backed services for the T17 operator boundary."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Mapping
from dataclasses import InitVar, dataclass
from dataclasses import field as dataclass_field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Protocol, cast

from agentbench.artifact_core import ArtifactError, ArtifactErrorCode
from agentbench.browser_ci import BrowserCiConfigurationError
from agentbench.browser_qualification import (
    BrowserCiQualificationLink,
    load_browser_ci_qualification,
)
from agentbench.execution_safety import (
    AgentProcessController,
    ExecutionSafetyError,
    ExecutionSafetyReasonCode,
    RunnerSafetyControls,
    StagingApprovalProvider,
    StagingApprovalRequest,
    StagingSmokeControls,
    execute_staging_smoke,
    require_staging_approval,
    verify_runner_safety,
)
from agentbench.isolation import AgentProcessLaunch
from agentbench.metrics import (
    DatasetSplit,
    EpisodeMeasurements,
    EpisodeMetricRecord,
    MetricsError,
    ProfileGroup,
    aggregate_metrics,
)
from agentbench.operator_cli import (
    ExecutionService,
    OperatorApplicationService,
    OperatorResponse,
    ReportLoader,
    RunRequest,
    SmokeRequest,
)
from agentbench.policy import CommitPolicy, Environment
from agentbench.reporting import (
    BrowserQualificationProvenance,
    EpisodePairingCoordinate,
    ReportContext,
    ReportDocument,
    ReportError,
    ReportIssueCode,
)
from agentbench.reporting_inputs import (
    parse_stored_agent_run_metadata,
    parse_stored_run_definition,
)
from agentbench.resilience import SuiteMode
from agentbench.results import (
    ArtifactOutputConfig,
    ArtifactSanitizer,
    ArtifactStore,
    CampaignAnonymizer,
    RunRecord,
    VerifiedArtifactSnapshot,
)
from agentbench.runner import (
    ArtifactProvider,
    ExecutionDependencies,
    FrozenRunPlan,
    RunnerArtifactLedger,
    RunnerError,
    VerifiedEpisodeExecution,
    create_suite_run_record,
    execute_persisted_suite,
    load_verified_episode_executions,
)
from agentbench.staging import StagingSmokeOutcome, StagingTarget

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from typing import BinaryIO, NoReturn

    from agentbench.input_contract import JsonValue


_CAMPAIGN_KEY_ENV = "AGENTBENCH_CAMPAIGN_KEY_HEX"
_MIN_CAMPAIGN_KEY_HEX_LENGTH = 64
_CAMPAIGN_KEY_PATTERN = re.compile(r"[0-9a-f]{64}")
_INPUT_HASH_CHUNK_BYTES = 64 * 1024
_MAX_OPERATOR_INPUT_BYTES = 8 * 1024 * 1024
_ENVIRONMENT_PAIR_SIZE = 2
_SUITE_CONFIGURATION_FIELDS = frozenset(
    {
        "episodes",
        "fingerprints",
        "kind",
        "parent_configuration_hash",
        "parent_effective_configuration",
        "parent_run_id",
        "parent_run_record_id",
        "run_plan_id",
        "runner_suite_ledger_schema_version",
        "suite",
        "suite_plan_id",
    }
)
_EPISODE_COORDINATE_FIELDS = frozenset(
    {
        "case_id",
        "episode_fingerprint",
        "episode_id",
        "profile_id",
        "repeat",
        "scenario_id",
        "seed",
        "sequence",
        "split",
        "suite",
        "suite_version",
        "visibility",
    }
)
_FINGERPRINT_FIELDS = frozenset(
    {
        "agent",
        "browser",
        "dataset",
        "dependency_lock",
        "environment",
        "protocol",
        "simulator",
        "source_commit",
    }
)
_PARENT_CONFIGURATION_FIELDS = frozenset(
    {"agent_run_metadata", "report_provenance", "run_definition"}
)
_REPORT_PROVENANCE_FIELDS = frozenset(
    {
        "browser",
        "fingerprints",
        "optional_measurements",
        "policy",
        "simulator",
        "source_commit",
    }
)
_COMPONENT_FIELDS = frozenset({"id", "version"})
_OPTIONAL_MEASUREMENT_FIELDS = frozenset({"available", "measurement", "reason_code"})


def _invalid() -> ReportError:
    return ReportError(ReportIssueCode.INVALID_INPUT)


def _same_object(left: object, right: object) -> bool:
    return left is right


def _object(value: object, fields: frozenset[str]) -> dict[str, object]:
    if not isinstance(value, dict) or set(value) != fields:
        raise _invalid()
    return cast("dict[str, object]", value)


def _list(value: object) -> list[object]:
    if not isinstance(value, list):
        raise _invalid()
    return value


def _string(value: object) -> str:
    if not isinstance(value, str):
        raise _invalid()
    return value


def _integer(value: object) -> int:
    if type(value) is not int:
        raise _invalid()
    return value


def _reject_reparse_components(path: Path) -> None:
    absolute = path.absolute()
    try:
        has_reparse_component = any(
            component.is_symlink() or component.is_junction()
            for component in (absolute, *absolute.parents)
        )
    except OSError:
        raise ReportError(ReportIssueCode.INPUT_OUTPUT_FAILED) from None
    if has_reparse_component:
        raise ReportError(ReportIssueCode.INPUT_OUTPUT_FAILED)


def _snapshot_directory(path: Path) -> os.stat_result:
    try:
        _reject_reparse_components(path)
        first = path.absolute().stat(follow_symlinks=False)
        _reject_reparse_components(path)
        second = path.absolute().stat(follow_symlinks=False)
    except ReportError:
        raise
    except OSError, ValueError:
        raise ReportError(ReportIssueCode.INPUT_OUTPUT_FAILED) from None
    if (
        not stat.S_ISDIR(first.st_mode)
        or not stat.S_ISDIR(second.st_mode)
        or not os.path.samestat(first, second)
    ):
        raise ReportError(ReportIssueCode.INPUT_OUTPUT_FAILED)
    return second


def _raise_execution_safety(
    reason_code: ExecutionSafetyReasonCode,
) -> NoReturn:
    raise ExecutionSafetyError(reason_code)


def _raise_invalid_input() -> NoReturn:
    raise ReportError(ReportIssueCode.INVALID_INPUT)


def _read_bounded_input(stream: BinaryIO) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while chunk := stream.read(_INPUT_HASH_CHUNK_BYTES):
        total += len(chunk)
        if total > _MAX_OPERATOR_INPUT_BYTES:
            raise ReportError(ReportIssueCode.INPUT_OUTPUT_FAILED)
        chunks.append(chunk)
    return b"".join(chunks)


type _ProcessEnvironmentSnapshot = tuple[tuple[str, str], ...]


def _validated_process_environment_pairs(
    value: object,
) -> _ProcessEnvironmentSnapshot:
    if not isinstance(value, tuple) or any(
        type(item) is not tuple
        or len(item) != _ENVIRONMENT_PAIR_SIZE
        or type(item[0]) is not str
        or not item[0]
        or type(item[1]) is not str
        for item in value
    ):
        raise ReportError(ReportIssueCode.INVALID_INPUT)
    pairs = cast("_ProcessEnvironmentSnapshot", value)
    folded_names = tuple(name.casefold() for name, _ in pairs)
    if len(folded_names) != len(set(folded_names)):
        raise ReportError(ReportIssueCode.INVALID_INPUT)
    return pairs


def _validate_process_environment_snapshot(
    snapshot: object,
) -> _ProcessEnvironmentSnapshot:
    pairs = _validated_process_environment_pairs(snapshot)
    folded_names = tuple(name.casefold() for name, _ in pairs)
    if tuple(sorted(folded_names)) != folded_names:
        raise ReportError(ReportIssueCode.INVALID_INPUT)
    return pairs


def _snapshot_process_environment(
    source: Mapping[str, str],
) -> _ProcessEnvironmentSnapshot:
    if not isinstance(source, Mapping):
        raise ReportError(ReportIssueCode.INVALID_INPUT)
    try:
        raw_snapshot = tuple(source.items())
    except Exception:  # noqa: BLE001 - environment source is an external boundary
        raise ReportError(ReportIssueCode.INVALID_INPUT) from None
    pairs = _validated_process_environment_pairs(raw_snapshot)
    return tuple(sorted(pairs, key=lambda item: item[0].casefold()))


@dataclass(frozen=True, slots=True)
class VerifiedInputSnapshot:
    """Immutable bounded bytes captured from one verified operator input."""

    content: bytes = dataclass_field(repr=False)
    sha256: str = dataclass_field(repr=False)

    def __post_init__(self) -> None:
        """Reject mutable bytes and detached or forged content digests."""
        if (
            type(self.content) is not bytes
            or not isinstance(self.sha256, str)
            or hashlib.sha256(self.content).hexdigest() != self.sha256
        ):
            raise ReportError(ReportIssueCode.INVALID_INPUT)


def _capture_verified_input(path: Path) -> VerifiedInputSnapshot:
    """Double-read one bound file and return only its verified immutable bytes."""
    try:
        _reject_reparse_components(path)
        with path.absolute().open("rb") as stream:
            opened_before = os.fstat(stream.fileno())
            first_content = _read_bounded_input(stream)
            stream.seek(0)
            second_content = _read_bounded_input(stream)
            opened_after = os.fstat(stream.fileno())
            _reject_reparse_components(path)
            current = path.absolute().stat(follow_symlinks=False)
    except ReportError:
        raise
    except OSError, ValueError:
        raise ReportError(ReportIssueCode.INPUT_OUTPUT_FAILED) from None
    if (
        not stat.S_ISREG(opened_before.st_mode)
        or not stat.S_ISREG(opened_after.st_mode)
        or not stat.S_ISREG(current.st_mode)
        or opened_before.st_nlink != 1
        or opened_after.st_nlink != 1
        or current.st_nlink != 1
        or not os.path.samestat(opened_before, opened_after)
        or not os.path.samestat(opened_after, current)
        or opened_before.st_size != len(first_content)
        or opened_after.st_size != len(second_content)
        or current.st_size != len(second_content)
        or opened_before.st_mtime_ns != opened_after.st_mtime_ns
        or opened_after.st_mtime_ns != current.st_mtime_ns
        or opened_before.st_ctime_ns != opened_after.st_ctime_ns
        or first_content != second_content
    ):
        raise ReportError(ReportIssueCode.INPUT_OUTPUT_FAILED)
    return VerifiedInputSnapshot(
        content=first_content,
        sha256=hashlib.sha256(first_content).hexdigest(),
    )


def _verify_directory(path: Path, expected: os.stat_result) -> None:
    current = _snapshot_directory(path)
    if not os.path.samestat(expected, current):
        raise ReportError(ReportIssueCode.INPUT_OUTPUT_FAILED)


def _artifact_failure(errors: tuple[ArtifactError, ...]) -> ReportError:
    storage_codes = {
        ArtifactErrorCode.ARTIFACT_NOT_FOUND,
        ArtifactErrorCode.DISK_FULL,
        ArtifactErrorCode.STORAGE_FAILURE,
        ArtifactErrorCode.WRITE_INTERRUPTED,
    }
    if errors and all(error.reason_code in storage_codes for error in errors):
        return ReportError(ReportIssueCode.INPUT_OUTPUT_FAILED)
    return _invalid()


def _open_verified_store(
    path: Path,
) -> tuple[ArtifactStore, VerifiedArtifactSnapshot]:
    binding = _snapshot_directory(path)
    _verify_directory(path, binding)
    store, snapshot = ArtifactStore.open_latest_verified(
        root=path.absolute(),
        sanitizer=ArtifactSanitizer(credential_sentinels=()),
    )
    _verify_directory(path, binding)
    return store, snapshot


def _component(value: object) -> tuple[str, str]:
    body = _object(value, _COMPONENT_FIELDS)
    return _string(body["id"]), _string(body["version"])


@dataclass(frozen=True, slots=True)
class _MeasurementAvailability:
    retries: bool
    steps: bool
    token_usage: bool
    limitations: tuple[str, ...]


def _measurement_availability(value: object) -> _MeasurementAvailability:
    limitations: list[str] = []
    availability: dict[str, bool] = {}
    unavailable_reasons = {
        "retries": "runner_does_not_retry",
        "steps": "not_recorded",
        "token_usage": "provider_not_reported",
    }
    for item in _list(value):
        body = _object(item, _OPTIONAL_MEASUREMENT_FIELDS)
        measurement = _string(body["measurement"])
        reason = _string(body["reason_code"])
        available = body["available"]
        if (
            type(available) is not bool
            or measurement in availability
            or measurement not in unavailable_reasons
        ):
            raise _invalid()
        availability[measurement] = available
        if available:
            if reason != "available":
                raise _invalid()
            continue
        if reason != unavailable_reasons[measurement]:
            raise _invalid()
        limitations.append(f"{measurement}-{reason}")
        if measurement == "steps":
            limitations.append("steps-derived-admitted-browser-events")
        elif measurement == "retries":
            limitations.append("retries-derived-single-attempt-runner")
    if set(availability) != set(unavailable_reasons):
        raise _invalid()
    return _MeasurementAvailability(
        retries=availability["retries"],
        steps=availability["steps"],
        token_usage=availability["token_usage"],
        limitations=tuple(sorted(limitations)),
    )


def _coordinate(value: object) -> dict[str, object]:
    body = _object(value, _EPISODE_COORDINATE_FIELDS)
    for field in (
        "case_id",
        "episode_fingerprint",
        "episode_id",
        "profile_id",
        "scenario_id",
        "split",
        "suite",
        "suite_version",
        "visibility",
    ):
        _string(body[field])
    _integer(body["repeat"])
    _integer(body["seed"])
    _integer(body["sequence"])
    try:
        DatasetSplit(_string(body["split"]))
        SuiteMode(_string(body["suite"]))
    except ValueError:
        raise _invalid() from None
    return body


def _measurement(
    execution: VerifiedEpisodeExecution,
    availability: _MeasurementAvailability,
) -> EpisodeMeasurements:
    if availability.token_usage:
        # T16 has no durable token counter. A claim of availability without a
        # source is corrupt provenance, never permission to synthesize a value.
        raise _invalid()
    return EpisodeMeasurements(
        latency_seconds=execution.latency_seconds,
        tool_calls=execution.tool_calls,
        steps=execution.steps,
        token_usage=None,
        retries=execution.attempt - 1,
    )


def _build_report(  # noqa: C901, PLR0912, PLR0915
    snapshot: VerifiedArtifactSnapshot,
    executions: tuple[VerifiedEpisodeExecution, ...],
    browser_qualification: BrowserCiQualificationLink | None = None,
) -> ReportDocument:
    run = snapshot.run
    if run is None or not snapshot.checkpoints:
        raise ReportError(ReportIssueCode.INCOMPLETE_RESULT_SET)
    latest_checkpoint = snapshot.checkpoints[-1]
    completed_ids = tuple(sorted(item.record_id for item in snapshot.episodes))
    if (
        latest_checkpoint.status != "complete"
        or latest_checkpoint.completed_episode_record_ids != completed_ids
    ):
        raise ReportError(ReportIssueCode.INCOMPLETE_RESULT_SET)

    configuration = _object(
        run.effective_configuration.to_json_value(),
        _SUITE_CONFIGURATION_FIELDS,
    )
    if (
        configuration["kind"] != "runner_suite_ledger"
        or configuration["runner_suite_ledger_schema_version"] != 1
        or configuration["parent_run_id"] is None
        or configuration["parent_run_record_id"] is None
    ):
        raise _invalid()
    suite = SuiteMode(_string(configuration["suite"]))
    suite_plan_id = _string(configuration["suite_plan_id"])
    fingerprints = _object(configuration["fingerprints"], _FINGERPRINT_FIELDS)
    parent = _object(
        configuration["parent_effective_configuration"],
        _PARENT_CONFIGURATION_FIELDS,
    )
    parent_run_id = _string(configuration["parent_run_id"])
    parent_record_id = _string(configuration["parent_run_record_id"])
    parent_configuration_hash = _string(configuration["parent_configuration_hash"])
    parent_payload = ArtifactSanitizer(credential_sentinels=()).sanitize(
        cast("JsonValue", parent),
        redact_business=False,
    )
    reconstructed_parent = RunRecord.create(
        run_id=parent_run_id,
        campaign_id=run.campaign_id,
        environment=run.environment,
        started_at=run.started_at,
        effective_configuration=parent_payload,
    )
    if (
        reconstructed_parent.configuration_hash != parent_configuration_hash
        or reconstructed_parent.record_id != parent_record_id
    ):
        raise _invalid()
    metadata = parse_stored_agent_run_metadata(parent["agent_run_metadata"])
    metadata_json = metadata.to_json()
    if any(
        execution.run_metadata_json is not None
        and execution.run_metadata_json != metadata_json
        for execution in executions
    ):
        raise _invalid()
    definition = parse_stored_run_definition(parent["run_definition"])
    provenance = _object(parent["report_provenance"], _REPORT_PROVENANCE_FIELDS)
    if _object(provenance["fingerprints"], _FINGERPRINT_FIELDS) != fingerprints:
        raise _invalid()
    simulator_id, simulator_version = _component(provenance["simulator"])
    browser_id, browser_version = _component(provenance["browser"])
    if (
        browser_qualification is not None
        and browser_qualification.browser_version != browser_version
    ):
        raise _invalid()
    policy_id, policy_version = _component(provenance["policy"])
    source_commit = _string(provenance["source_commit"])
    if (
        source_commit != fingerprints["source_commit"]
        or definition.dataset_fingerprint != fingerprints["dataset"]
        or definition.generation_settings_fingerprint
        != metadata.generation_settings.fingerprint
        or definition.tool_contract_version != metadata.tool_contract_version
    ):
        raise _invalid()
    measurement_availability = _measurement_availability(
        provenance["optional_measurements"]
    )

    coordinates = tuple(_coordinate(item) for item in _list(configuration["episodes"]))
    if not coordinates or tuple(
        _integer(item["sequence"]) for item in coordinates
    ) != tuple(range(1, len(coordinates) + 1)):
        raise _invalid()
    coordinate_by_id = {_string(item["episode_id"]): item for item in coordinates}
    if len(coordinate_by_id) != len(coordinates):
        raise _invalid()
    execution_by_id = {item.episode.episode_id: item for item in executions}
    if (
        len(execution_by_id) != len(executions)
        or set(execution_by_id) != set(coordinate_by_id)
        or {item.episode.episode_id for item in executions}
        != {item.episode_id for item in snapshot.episodes}
    ):
        raise ReportError(ReportIssueCode.INCOMPLETE_RESULT_SET)

    records: list[EpisodeMetricRecord] = []
    pairing_coordinates: list[EpisodePairingCoordinate] = []
    for episode_id, coordinate in coordinate_by_id.items():
        execution = execution_by_id[episode_id]
        split = DatasetSplit(_string(coordinate["split"]))
        coordinate_suite = SuiteMode(_string(coordinate["suite"]))
        if (
            coordinate_suite is not suite
            or execution.suite is not suite
            or execution.plan_id != suite_plan_id
            or execution.sequence != coordinate["sequence"]
        ):
            raise _invalid()
        pairing_coordinates.append(
            EpisodePairingCoordinate(
                episode_id=episode_id,
                scenario_id=_string(coordinate["scenario_id"]),
                case_id=_string(coordinate["case_id"]),
                profile_id=_string(coordinate["profile_id"]),
                split=split,
                visibility=_string(coordinate["visibility"]),
                suite=coordinate_suite,
                suite_version=_string(coordinate["suite_version"]),
                repeat=_integer(coordinate["repeat"]),
                seed=_integer(coordinate["seed"]),
                manifest_fingerprint=definition.dataset_fingerprint,
                episode_fingerprint=_string(coordinate["episode_fingerprint"]),
            )
        )
        records.append(
            EpisodeMetricRecord(
                episode_id=episode_id,
                scenario_id=_string(coordinate["scenario_id"]),
                case_id=_string(coordinate["case_id"]),
                campaign_id=run.campaign_id,
                candidate_id=definition.candidate_id,
                track=definition.track,
                split=split,
                profile_group=(
                    ProfileGroup.HOLDOUT
                    if split is DatasetSplit.FINAL
                    else ProfileGroup.KNOWN
                ),
                suite=suite,
                suite_version=_string(coordinate["suite_version"]),
                repeat=_integer(coordinate["repeat"]),
                seed=_integer(coordinate["seed"]),
                manifest_fingerprint=definition.dataset_fingerprint,
                run_metadata=metadata,
                verdict=execution.episode.verdict.to_oracle_verdict(),
                measurements=_measurement(execution, measurement_availability),
            )
        )
    materialized = tuple(sorted(records, key=lambda item: item.episode_id))
    metrics = aggregate_metrics(materialized)
    return ReportDocument(
        context=ReportContext(
            report_id=f"report-{snapshot.manifest.manifest_id[:32]}",
            created_at=snapshot.manifest.created_at,
            simulator_version=simulator_version,
            simulator_id=simulator_id,
            browser_name=browser_id,
            browser_version=browser_version,
            policy_id=policy_id,
            policy_version=policy_version,
            source_commit=source_commit,
            limitations=measurement_availability.limitations,
            browser_qualification=(
                None
                if browser_qualification is None
                else BrowserQualificationProvenance(
                    evidence_sha256=browser_qualification.evidence_sha256,
                    platform=browser_qualification.platform,
                    completed_runs=browser_qualification.completed_runs,
                )
            ),
        ),
        metrics=metrics,
        episode_records=materialized,
        pairing_coordinates=tuple(
            sorted(pairing_coordinates, key=lambda item: item.episode_id)
        ),
    )


@dataclass(frozen=True, slots=True)
class ArtifactReportLoader(ReportLoader):
    """Rebuild reports exclusively from verified immutable T15/T16 records."""

    def load_report(self, path: Path) -> ReportDocument:
        """Load and aggregate one complete suite ledger without rerunning it."""
        try:
            store, snapshot = _open_verified_store(path)
            executions = load_verified_episode_executions(store, snapshot)
            browser_qualification = load_browser_ci_qualification(
                store,
                snapshot,
                executions,
            )
            return _build_report(snapshot, executions, browser_qualification)
        except ReportError:
            raise
        except BrowserCiConfigurationError:
            raise _invalid() from None
        except ArtifactError as error:
            raise _artifact_failure((error,)) from None
        except RunnerError, MetricsError, TypeError, ValueError:
            raise _invalid() from None


@dataclass(frozen=True, slots=True)
class RunnerExecutionBundle:
    """Trusted typed inputs supplied by deployment-specific plan resolution."""

    parent_run: RunRecord
    plan: FrozenRunPlan
    suite: SuiteMode
    dependencies: ExecutionDependencies
    sanitizer: ArtifactSanitizer
    safety: RunnerSafetyControls = dataclass_field(default_factory=RunnerSafetyControls)
    process_controller: AgentProcessController | None = None
    artifact_provider: ArtifactProvider | None = None

    def __post_init__(self) -> None:
        """Bind process safety to the exact invoker that executes the agent."""
        if (
            not isinstance(self.parent_run, RunRecord)
            or not isinstance(self.plan, FrozenRunPlan)
            or not isinstance(self.suite, SuiteMode)
            or type(self.dependencies) is not ExecutionDependencies
            or not isinstance(self.sanitizer, ArtifactSanitizer)
            or (
                self.artifact_provider is not None
                and not callable(self.artifact_provider)
            )
            or not isinstance(self.safety, RunnerSafetyControls)
            or self.parent_run.run_id != self.plan.run_id
            or self.parent_run.campaign_id != self.plan.campaign_id
            or (self.safety.process is None) != (self.process_controller is None)
            or (
                self.process_controller is not None
                and not _same_object(self.dependencies.invoker, self.process_controller)
            )
        ):
            raise ReportError(ReportIssueCode.INVALID_INPUT)
        if self.process_controller is not None:
            try:
                launch = self.process_controller.agent_process_launch
                cleanup = self.process_controller.cleanup_agent_processes
            except Exception:  # noqa: BLE001 - deployment boundary
                raise ReportError(ReportIssueCode.INVALID_INPUT) from None
            if not isinstance(launch, AgentProcessLaunch) or not callable(cleanup):
                raise ReportError(ReportIssueCode.INVALID_INPUT)


class RunnerInputProvider(Protocol):
    """Deployment parser/factory that receives only verified immutable bytes."""

    def probe(
        self,
        config: VerifiedInputSnapshot,
        environment: Environment,
    ) -> StagingSmokeControls | None:
        """Parse the captured config without reopening an operator path."""
        ...

    def load(
        self,
        plan: VerifiedInputSnapshot,
        environment: Environment,
    ) -> RunnerExecutionBundle:
        """Parse captured plan bytes without starting an agent or mutation."""
        ...


def _staging_approval_request(
    bundle: RunnerExecutionBundle,
) -> StagingApprovalRequest:
    target = bundle.safety.staging_target
    if not isinstance(target, StagingTarget):
        raise ExecutionSafetyError(ExecutionSafetyReasonCode.STAGING_TARGET_REQUIRED)
    policy = target.policy
    if policy.commit_policy is CommitPolicy.DENY:
        raise ExecutionSafetyError(
            ExecutionSafetyReasonCode.STAGING_RUN_REQUIRES_MUTATION_POLICY
        )
    episode_count = len(bundle.plan.suite(bundle.suite))
    return StagingApprovalRequest(
        target_id=target.target_id,
        campaign_id=bundle.plan.campaign_id,
        suite=bundle.suite.value,
        episode_count=episode_count,
        commit_policy=policy.commit_policy,
        auto_commit=policy.commit_policy is CommitPolicy.AUTO,
    )


def _require_external_staging_approval(
    bundle: RunnerExecutionBundle,
    *,
    provider: StagingApprovalProvider | None,
    clock: Callable[[], datetime],
) -> None:
    if provider is None:
        raise ExecutionSafetyError(ExecutionSafetyReasonCode.STAGING_APPROVAL_REQUIRED)
    request = _staging_approval_request(bundle)
    try:
        evidence = provider(request)
        now = clock()
    except Exception:  # noqa: BLE001 - approval authority is external
        raise ExecutionSafetyError(
            ExecutionSafetyReasonCode.STAGING_APPROVAL_REQUIRED
        ) from None
    require_staging_approval(request, evidence, now=now)


@dataclass(frozen=True, slots=True)
class RunnerExecutionService(ExecutionService):
    """Concrete T16 runner service with T19 safety controls."""

    provider: RunnerInputProvider | None = None
    staging_approval: StagingApprovalProvider | None = None
    clock: Callable[[], datetime] = lambda: datetime.now(UTC)
    process_environment: InitVar[
        Mapping[str, str] | _ProcessEnvironmentSnapshot | None
    ] = None
    _runner_environment: _ProcessEnvironmentSnapshot = dataclass_field(
        init=False,
        repr=False,
    )

    def __post_init__(
        self,
        process_environment: (Mapping[str, str] | _ProcessEnvironmentSnapshot | None),
    ) -> None:
        """Capture the complete actual runner environment exactly once."""
        source = os.environ if process_environment is None else process_environment
        snapshot = (
            _snapshot_process_environment(source)
            if isinstance(source, Mapping)
            else _validate_process_environment_snapshot(source)
        )
        object.__setattr__(
            self,
            "_runner_environment",
            snapshot,
        )

    def _smoke(
        self,
        request: SmokeRequest,
        environment: Environment,
    ) -> OperatorResponse:
        if environment is Environment.PRODUCTION or self.provider is None:
            raise ReportError(ReportIssueCode.SERVICE_UNAVAILABLE)
        snapshot = _capture_verified_input(request.config)
        try:
            controls = self.provider.probe(snapshot, environment)
            if environment is Environment.BENCHMARK:
                if controls is not None:
                    _raise_execution_safety(ExecutionSafetyReasonCode.INVALID_CONTRACT)
                return OperatorResponse(
                    '{"environment":"benchmark","ok":true,"read_only":true}\n'
                )
            if not isinstance(controls, StagingSmokeControls):
                _raise_execution_safety(
                    ExecutionSafetyReasonCode.STAGING_TARGET_REQUIRED
                )
            result = execute_staging_smoke(
                controls,
                runner_environment=self._runner_environment,
            )
            if result.outcome is StagingSmokeOutcome.INCIDENT_STOP:
                _raise_execution_safety(ExecutionSafetyReasonCode.STAGING_SMOKE_FAILED)
            content = json.dumps(
                {
                    "business_mutation_allowed": False,
                    "environment": environment.value,
                    "ok": True,
                    "staging_smoke": result.to_safe_dict(),
                },
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            )
            return OperatorResponse(content + "\n")
        except ReportError:
            raise
        except Exception:  # noqa: BLE001 - every external detail is normalized
            raise ReportError(ReportIssueCode.SERVICE_UNAVAILABLE) from None

    def _run(
        self,
        request: RunRequest,
        environment: Environment,
    ) -> OperatorResponse:
        if (
            environment is Environment.PRODUCTION
            or self.provider is None
            or (environment is Environment.STAGING and self.staging_approval is None)
        ):
            raise ReportError(ReportIssueCode.SERVICE_UNAVAILABLE)
        snapshot = _capture_verified_input(request.plan)
        _reject_reparse_components(request.output_root)
        try:
            bundle = self.provider.load(snapshot, environment)
            if (
                not isinstance(bundle, RunnerExecutionBundle)
                or bundle.parent_run.environment is not environment
            ):
                _raise_invalid_input()
        except ReportError:
            raise
        except Exception:  # noqa: BLE001 - provider is an external boundary
            raise ReportError(ReportIssueCode.SERVICE_UNAVAILABLE) from None

        process_control = bundle.safety.process
        try:
            verify_runner_safety(
                bundle.safety,
                environment=environment,
                process_controller=cast(
                    "AgentProcessController",
                    bundle.process_controller,
                ),
                runner_environment=self._runner_environment,
                final_evaluation=any(
                    episode.spec.split == "final"
                    for episode in bundle.plan.suite(bundle.suite)
                ),
            )
            if environment is Environment.STAGING:
                _require_external_staging_approval(
                    bundle,
                    provider=self.staging_approval,
                    clock=self.clock,
                )
            suite_run = create_suite_run_record(
                parent_run=bundle.parent_run,
                plan=bundle.plan,
                suite=bundle.suite,
                sanitizer=bundle.sanitizer,
            )
            config = ArtifactOutputConfig.for_run(
                run=suite_run,
                environment=environment,
                base_root=request.output_root.absolute(),
            )
            store = ArtifactStore(config, bundle.sanitizer)
            ledger = RunnerArtifactLedger(
                store=store,
                parent_run=bundle.parent_run,
                run=suite_run,
                plan=bundle.plan,
                suite=bundle.suite,
                sanitizer=bundle.sanitizer,
            )
            executed = execute_persisted_suite(
                bundle.plan,
                suite=bundle.suite,
                dependencies=bundle.dependencies,
                ledger=ledger,
                artifact_provider=bundle.artifact_provider,
            )
            snapshot_result = store.load_latest_verified_snapshot()
        except ReportError:
            raise
        except ArtifactError, ExecutionSafetyError, RunnerError, OSError, ValueError:
            raise ReportError(ReportIssueCode.SERVICE_UNAVAILABLE) from None
        finally:
            if process_control is not None:
                try:
                    process_control.cleanup(
                        cast("AgentProcessController", bundle.process_controller)
                    )
                except ExecutionSafetyError:
                    raise ReportError(ReportIssueCode.SERVICE_UNAVAILABLE) from None
        content = json.dumps(
            {
                "executed_episodes": len(executed),
                "manifest_id": snapshot_result.manifest.manifest_id,
                "ok": True,
                "run_id": suite_run.run_id,
                "suite": bundle.suite.value,
            },
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        return OperatorResponse(content + "\n")

    def execute(
        self,
        request: SmokeRequest | RunRequest,
    ) -> OperatorResponse:
        """Probe or run only after environment-specific safety preflight."""
        if not isinstance(request, (SmokeRequest, RunRequest)):
            raise _invalid()
        environment = Environment(request.environment.value)
        if isinstance(request, SmokeRequest):
            return self._smoke(request, environment)
        return self._run(request, environment)


def _campaign_anonymizer(encoded: object) -> CampaignAnonymizer | None:
    if (
        not isinstance(encoded, str)
        or len(encoded) != _MIN_CAMPAIGN_KEY_HEX_LENGTH
        or _CAMPAIGN_KEY_PATTERN.fullmatch(encoded) is None
    ):
        return None
    try:
        return CampaignAnonymizer(bytes.fromhex(encoded))
    except ArtifactError, ValueError:
        return None


def default_operator_service(
    *,
    process_environment: Mapping[str, str] | None = None,
    execution_provider: RunnerInputProvider | None = None,
    staging_approval: StagingApprovalProvider | None = None,
) -> OperatorApplicationService:
    """Build the safe default application without inventing keys or approval."""
    source = os.environ if process_environment is None else process_environment
    environment_snapshot = _snapshot_process_environment(source)
    execution_service = RunnerExecutionService(
        provider=execution_provider,
        staging_approval=staging_approval,
        process_environment=environment_snapshot,
    )
    campaign_key = dict(environment_snapshot).get(_CAMPAIGN_KEY_ENV)
    return OperatorApplicationService(
        report_loader=ArtifactReportLoader(),
        anonymizer=_campaign_anonymizer(campaign_key),
        execution_service=execution_service,
    )


__all__ = [
    "ArtifactReportLoader",
    "RunnerExecutionBundle",
    "RunnerExecutionService",
    "RunnerInputProvider",
    "VerifiedInputSnapshot",
    "default_operator_service",
]
