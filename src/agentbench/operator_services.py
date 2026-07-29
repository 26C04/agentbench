"""Concrete T15/T16-backed services for the T17 operator boundary."""

from __future__ import annotations

import json
import os
import re
import stat
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

from agentbench.artifact_core import ArtifactError, ArtifactErrorCode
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
from agentbench.policy import Environment
from agentbench.reporting import (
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
    ExecutionDependencies,
    FrozenRunPlan,
    RunnerArtifactLedger,
    RunnerError,
    VerifiedEpisodeExecution,
    create_suite_run_record,
    execute_persisted_suite,
    load_verified_episode_executions,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from agentbench.input_contract import JsonValue


_CAMPAIGN_KEY_ENV = "AGENTBENCH_CAMPAIGN_KEY_HEX"
_MIN_CAMPAIGN_KEY_HEX_LENGTH = 64
_CAMPAIGN_KEY_PATTERN = re.compile(r"[0-9a-f]{64}")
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


def _build_report(  # noqa: C901, PLR0915
    snapshot: VerifiedArtifactSnapshot,
    executions: tuple[VerifiedEpisodeExecution, ...],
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
            return _build_report(snapshot, executions)
        except ReportError:
            raise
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

    def __post_init__(self) -> None:
        """Require complete T15/T16 values before any mutation is authorized."""
        if (
            not isinstance(self.parent_run, RunRecord)
            or not isinstance(self.plan, FrozenRunPlan)
            or not isinstance(self.suite, SuiteMode)
            or type(self.dependencies) is not ExecutionDependencies
            or not isinstance(self.sanitizer, ArtifactSanitizer)
            or self.parent_run.run_id != self.plan.run_id
            or self.parent_run.campaign_id != self.plan.campaign_id
        ):
            raise ReportError(ReportIssueCode.INVALID_INPUT)


class RunnerInputProvider(Protocol):
    """Deployment-owned safe parser/dependency factory for run and smoke inputs."""

    def probe(self, config: Path, environment: Environment) -> None:
        """Validate configuration and dependencies without mutating state."""
        ...

    def load(self, plan: Path, environment: Environment) -> RunnerExecutionBundle:
        """Load one already-approved typed execution bundle."""
        ...


@dataclass(frozen=True, slots=True)
class RunnerExecutionService(ExecutionService):
    """Concrete T16 runner service with explicit external staging approval."""

    provider: RunnerInputProvider | None = None
    staging_approval: Callable[[RunRequest], bool] | None = None

    def execute(  # noqa: C901, PLR0912
        self,
        request: SmokeRequest | RunRequest,
    ) -> OperatorResponse:
        """Probe read-only or execute one T16 suite under fail-closed policy."""
        if not isinstance(request, (SmokeRequest, RunRequest)):
            raise _invalid()
        environment = Environment(request.environment.value)
        if isinstance(request, SmokeRequest):
            if self.provider is None:
                raise ReportError(ReportIssueCode.SERVICE_UNAVAILABLE)
            _reject_reparse_components(request.config)
            try:
                self.provider.probe(request.config, environment)
            except ReportError:
                raise
            except Exception:  # noqa: BLE001 - provider is an external boundary
                raise ReportError(ReportIssueCode.SERVICE_UNAVAILABLE) from None
            return OperatorResponse(
                '{"environment":"'
                + environment.value
                + '","ok":true,"read_only":true}\n'
            )

        if environment is Environment.PRODUCTION:
            raise ReportError(ReportIssueCode.SERVICE_UNAVAILABLE)
        if self.provider is None:
            raise ReportError(ReportIssueCode.SERVICE_UNAVAILABLE)
        if environment is Environment.STAGING:
            if self.staging_approval is None:
                raise ReportError(ReportIssueCode.SERVICE_UNAVAILABLE)
            try:
                approved = self.staging_approval(request)
            except Exception:  # noqa: BLE001 - external approval boundary
                raise ReportError(ReportIssueCode.SERVICE_UNAVAILABLE) from None
            if type(approved) is not bool or not approved:
                raise ReportError(ReportIssueCode.SERVICE_UNAVAILABLE)
        _reject_reparse_components(request.plan)
        _reject_reparse_components(request.output_root)
        try:
            bundle = self.provider.load(request.plan, environment)
            if bundle.parent_run.environment is not environment:
                raise _invalid()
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
            )
            snapshot = store.load_latest_verified_snapshot()
        except ReportError:
            raise
        except ArtifactError, RunnerError, OSError, ValueError:
            raise ReportError(ReportIssueCode.SERVICE_UNAVAILABLE) from None
        content = json.dumps(
            {
                "executed_episodes": len(executed),
                "manifest_id": snapshot.manifest.manifest_id,
                "ok": True,
                "run_id": suite_run.run_id,
                "suite": bundle.suite.value,
            },
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        return OperatorResponse(content + "\n")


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
    staging_approval: Callable[[RunRequest], bool] | None = None,
) -> OperatorApplicationService:
    """Build the safe default application without inventing keys or approval."""
    source = os.environ if process_environment is None else process_environment
    try:
        campaign_key = source.get(_CAMPAIGN_KEY_ENV)
    except Exception:  # noqa: BLE001 - configuration mapping is untrusted
        campaign_key = None
    return OperatorApplicationService(
        report_loader=ArtifactReportLoader(),
        anonymizer=_campaign_anonymizer(campaign_key),
        execution_service=RunnerExecutionService(
            provider=execution_provider,
            staging_approval=staging_approval,
        ),
    )


__all__ = [
    "ArtifactReportLoader",
    "RunnerExecutionBundle",
    "RunnerExecutionService",
    "RunnerInputProvider",
    "default_operator_service",
]
