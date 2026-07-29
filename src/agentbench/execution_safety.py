"""T19 execution safety controls shared by the operator and runner boundary."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Protocol, cast

from agentbench.credentials import (
    AuthenticationClassification,
    CredentialHandle,
)
from agentbench.isolation import (
    AgentProcessLaunch,
    IsolationConfiguration,
    probe_agent_process_launch,
)
from agentbench.policy import CommitPolicy, Environment
from agentbench.staging import (
    DisabledStagingTarget,
    StagingSmokePlan,
    StagingSmokeResult,
    StagingTarget,
    StagingTargetState,
    bind_authorized_credential_handles,
    evaluate_staging_smoke,
    prepare_staging_smoke,
)


class ExecutionSafetyReasonCode(StrEnum):
    """Stable, non-reflecting integration failures."""

    INVALID_CONTRACT = "execution_safety.invalid_contract"
    PROCESS_CONTROL_REQUIRED = "execution_safety.process_control_required"
    PROCESS_PROBE_FAILED = "execution_safety.process_probe_failed"
    PROCESS_CLEANUP_FAILED = "execution_safety.process_cleanup_failed"
    STAGING_TARGET_REQUIRED = "execution_safety.staging_target_required"
    STAGING_SMOKE_FAILED = "execution_safety.staging_smoke_failed"
    STAGING_RUN_REQUIRES_MUTATION_POLICY = (
        "execution_safety.staging_run_requires_mutation_policy"
    )
    STAGING_APPROVAL_REQUIRED = "execution_safety.staging_approval_required"
    STAGING_APPROVAL_MISMATCH = "execution_safety.staging_approval_mismatch"
    PRODUCTION_FORBIDDEN = "execution_safety.production_forbidden"


@dataclass(slots=True)
class ExecutionSafetyError(ValueError):
    """Safety-boundary failure that emits only a stable reason code."""

    reason_code: ExecutionSafetyReasonCode

    def __str__(self) -> str:
        """Return no target, path, account, environment value, or provider text."""
        return self.reason_code.value


_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,255}")
_PAIR_SIZE = 2


def _token(value: object) -> str:
    if not isinstance(value, str) or _TOKEN.fullmatch(value) is None:
        raise ExecutionSafetyError(ExecutionSafetyReasonCode.INVALID_CONTRACT)
    return value


def _utc(value: object) -> datetime:
    if (
        type(value) is not datetime
        or value.tzinfo is None
        or value.utcoffset() != UTC.utcoffset(value)
    ):
        raise ExecutionSafetyError(ExecutionSafetyReasonCode.INVALID_CONTRACT)
    return value.astimezone(UTC)


def _same_object(left: object, right: object) -> bool:
    return left is right


class AgentProcessController(Protocol):
    """Invoker-owned process identity and cleanup boundary."""

    @property
    def agent_process_launch(self) -> AgentProcessLaunch:
        """Return the exact launch used for evaluated agent processes."""
        ...

    def cleanup_agent_processes(self) -> bool:
        """Terminate and reap every evaluated child; return literal ``True``."""
        ...


def _runner_environment_mapping(
    snapshot: object,
) -> dict[str, str]:
    if (
        not isinstance(snapshot, tuple)
        or not snapshot
        or any(
            not isinstance(item, tuple)
            or len(item) != _PAIR_SIZE
            or not isinstance(item[0], str)
            or not isinstance(item[1], str)
            for item in snapshot
        )
    ):
        raise ExecutionSafetyError(ExecutionSafetyReasonCode.PROCESS_PROBE_FAILED)
    snapshot = cast("tuple[tuple[str, str], ...]", snapshot)
    runner_names = tuple(name.casefold() for name, _ in snapshot)
    if (
        len(runner_names) != len(set(runner_names))
        or tuple(sorted(runner_names)) != runner_names
    ):
        raise ExecutionSafetyError(ExecutionSafetyReasonCode.PROCESS_PROBE_FAILED)
    return dict(snapshot)


@dataclass(frozen=True, slots=True)
class RunnerProcessControl:
    """Provider-owned isolation policy checked against the actual runner inventory."""

    isolation_configuration: IsolationConfiguration = field(repr=False)
    allowed_environment_names: tuple[str, ...]

    def __post_init__(self) -> None:
        """Reject mutable, empty, duplicate, or reordered public-name policy."""
        if (
            not isinstance(self.isolation_configuration, IsolationConfiguration)
            or not isinstance(self.allowed_environment_names, tuple)
            or not self.allowed_environment_names
            or any(not isinstance(name, str) for name in self.allowed_environment_names)
        ):
            raise ExecutionSafetyError(ExecutionSafetyReasonCode.INVALID_CONTRACT)
        allowed_names = tuple(
            name.casefold() for name in self.allowed_environment_names
        )
        if (
            len(allowed_names) != len(set(allowed_names))
            or tuple(sorted(allowed_names)) != allowed_names
        ):
            raise ExecutionSafetyError(ExecutionSafetyReasonCode.INVALID_CONTRACT)

    def verify(
        self,
        controller: AgentProcessController,
        *,
        runner_environment: tuple[tuple[str, str], ...],
    ) -> None:
        """Probe the actual launch against the service-owned runner inventory."""
        runner_environment_mapping = _runner_environment_mapping(runner_environment)
        try:
            launch = controller.agent_process_launch
            probe = probe_agent_process_launch(
                launch,
                configuration=self.isolation_configuration,
                runner_environment=runner_environment_mapping,
                allowed_environment_names=self.allowed_environment_names,
            )
        except Exception:  # noqa: BLE001 - process provider is an external boundary
            raise ExecutionSafetyError(
                ExecutionSafetyReasonCode.PROCESS_PROBE_FAILED
            ) from None
        if not probe.passed:
            raise ExecutionSafetyError(ExecutionSafetyReasonCode.PROCESS_PROBE_FAILED)

    @staticmethod
    def cleanup(controller: AgentProcessController) -> None:
        """Require positive, typed evidence that every evaluated child was reaped."""
        try:
            cleaned = controller.cleanup_agent_processes()
        except Exception:  # noqa: BLE001 - process provider is an external boundary
            raise ExecutionSafetyError(
                ExecutionSafetyReasonCode.PROCESS_CLEANUP_FAILED
            ) from None
        if cleaned is not True:
            raise ExecutionSafetyError(ExecutionSafetyReasonCode.PROCESS_CLEANUP_FAILED)


@dataclass(frozen=True, slots=True)
class RunnerSafetyControls:
    """Environment-specific safety inputs attached to a T16 execution bundle."""

    process: RunnerProcessControl | None = None
    staging_target: StagingTargetState = field(default_factory=DisabledStagingTarget)
    staging_credential_handles: tuple[CredentialHandle, ...] = ()

    def __post_init__(self) -> None:
        """Bind enabled targets to the exact authorized opaque-handle set."""
        if (
            self.process is not None
            and not isinstance(self.process, RunnerProcessControl)
        ) or not isinstance(
            self.staging_target, (DisabledStagingTarget, StagingTarget)
        ):
            raise ExecutionSafetyError(ExecutionSafetyReasonCode.INVALID_CONTRACT)
        if not isinstance(self.staging_credential_handles, tuple) or any(
            not isinstance(handle, CredentialHandle)
            for handle in self.staging_credential_handles
        ):
            raise ExecutionSafetyError(ExecutionSafetyReasonCode.INVALID_CONTRACT)
        if isinstance(self.staging_target, DisabledStagingTarget):
            if self.staging_credential_handles:
                raise ExecutionSafetyError(ExecutionSafetyReasonCode.INVALID_CONTRACT)
            return
        try:
            bound = bind_authorized_credential_handles(
                self.staging_target,
                self.staging_credential_handles,
            )
        except TypeError, ValueError:
            raise ExecutionSafetyError(
                ExecutionSafetyReasonCode.INVALID_CONTRACT
            ) from None
        if bound != self.staging_credential_handles:
            raise ExecutionSafetyError(ExecutionSafetyReasonCode.INVALID_CONTRACT)


def verify_runner_safety(
    controls: RunnerSafetyControls,
    *,
    environment: Environment,
    process_controller: AgentProcessController,
    runner_environment: tuple[tuple[str, str], ...],
    final_evaluation: bool,
) -> None:
    """Fail closed before T16 mutation when required controls are absent."""
    if (
        not isinstance(controls, RunnerSafetyControls)
        or not isinstance(environment, Environment)
        or type(final_evaluation) is not bool
    ):
        raise ExecutionSafetyError(ExecutionSafetyReasonCode.INVALID_CONTRACT)
    if environment is Environment.PRODUCTION:
        raise ExecutionSafetyError(ExecutionSafetyReasonCode.PRODUCTION_FORBIDDEN)
    if environment is Environment.BENCHMARK:
        if not isinstance(controls.staging_target, DisabledStagingTarget):
            raise ExecutionSafetyError(ExecutionSafetyReasonCode.INVALID_CONTRACT)
        if final_evaluation and controls.process is None:
            raise ExecutionSafetyError(
                ExecutionSafetyReasonCode.PROCESS_CONTROL_REQUIRED
            )
    elif (
        not isinstance(controls.staging_target, StagingTarget)
        or controls.process is None
    ):
        raise ExecutionSafetyError(ExecutionSafetyReasonCode.STAGING_TARGET_REQUIRED)
    if controls.process is not None:
        controls.process.verify(
            process_controller,
            runner_environment=runner_environment,
        )


@dataclass(frozen=True, slots=True)
class StagingApprovalRequest:
    """Exact bounded run coordinates sent to an external approval authority."""

    target_id: str
    campaign_id: str
    suite: str
    episode_count: int
    commit_policy: CommitPolicy
    auto_commit: bool

    def __post_init__(self) -> None:
        """Require auto identity to match the already-validated target policy."""
        _token(self.target_id)
        _token(self.campaign_id)
        _token(self.suite)
        if (
            type(self.episode_count) is not int
            or self.episode_count < 1
            or not isinstance(self.commit_policy, CommitPolicy)
            or type(self.auto_commit) is not bool
            or self.auto_commit != (self.commit_policy is CommitPolicy.AUTO)
            or self.commit_policy is CommitPolicy.DENY
        ):
            raise ExecutionSafetyError(ExecutionSafetyReasonCode.INVALID_CONTRACT)


@dataclass(frozen=True, slots=True)
class StagingApprovalEvidence:
    """Externally supplied H05/run approval with a bounded validity window."""

    approval_id: str
    approver_id: str
    rollback_owner_id: str
    target_id: str
    campaign_id: str
    suite: str
    commit_policy: CommitPolicy
    auto_commit: bool
    maximum_episode_count: int
    valid_from: datetime
    expires_at: datetime

    def __post_init__(self) -> None:
        """Validate evidence shape without treating construction as approval."""
        for value in (
            self.approval_id,
            self.approver_id,
            self.rollback_owner_id,
            self.target_id,
            self.campaign_id,
            self.suite,
        ):
            _token(value)
        valid_from = _utc(self.valid_from)
        expires_at = _utc(self.expires_at)
        if (
            not isinstance(self.commit_policy, CommitPolicy)
            or type(self.auto_commit) is not bool
            or self.auto_commit != (self.commit_policy is CommitPolicy.AUTO)
            or self.commit_policy is CommitPolicy.DENY
            or type(self.maximum_episode_count) is not int
            or self.maximum_episode_count < 1
            or expires_at <= valid_from
        ):
            raise ExecutionSafetyError(ExecutionSafetyReasonCode.INVALID_CONTRACT)


type StagingApprovalProvider = Callable[
    [StagingApprovalRequest], StagingApprovalEvidence | None
]


def require_staging_approval(
    request: StagingApprovalRequest,
    evidence: object,
    *,
    now: datetime,
) -> None:
    """Bind external evidence to this target/campaign/suite/window and bound."""
    current = _utc(now)
    if not isinstance(request, StagingApprovalRequest) or not isinstance(
        evidence, StagingApprovalEvidence
    ):
        raise ExecutionSafetyError(ExecutionSafetyReasonCode.STAGING_APPROVAL_REQUIRED)
    if (
        evidence.target_id != request.target_id
        or evidence.campaign_id != request.campaign_id
        or evidence.suite != request.suite
        or evidence.commit_policy is not request.commit_policy
        or evidence.auto_commit is not request.auto_commit
        or request.episode_count > evidence.maximum_episode_count
        or current < evidence.valid_from
        or current >= evidence.expires_at
    ):
        raise ExecutionSafetyError(ExecutionSafetyReasonCode.STAGING_APPROVAL_MISMATCH)


class StagingSmokeAdapter(Protocol):
    """Authentication-only adapter with independent mutation observation."""

    def authenticate(self, plan: StagingSmokePlan) -> AuthenticationClassification:
        """Navigate and authenticate, but never dispatch a business mutation."""
        ...

    def business_mutation_count(self, plan: StagingSmokePlan) -> int:
        """Return trusted post-authentication business mutation evidence."""
        ...

    def cleanup(self) -> bool:
        """Close sessions/processes and return literal ``True``."""
        ...


@dataclass(frozen=True, slots=True)
class StagingSmokeControls:
    """Complete inputs for one authentication-only CLI staging smoke."""

    target: StagingTarget
    credential_handles: tuple[CredentialHandle, ...]
    adapter: StagingSmokeAdapter
    process: RunnerProcessControl
    process_controller: AgentProcessController

    def __post_init__(self) -> None:
        """Require concrete methods and bind the exact handle authorization."""
        try:
            methods = (
                self.adapter.authenticate,
                self.adapter.business_mutation_count,
                self.adapter.cleanup,
                self.process_controller.cleanup_agent_processes,
            )
        except AttributeError:
            raise ExecutionSafetyError(
                ExecutionSafetyReasonCode.INVALID_CONTRACT
            ) from None
        if (
            not isinstance(self.target, StagingTarget)
            or not isinstance(self.credential_handles, tuple)
            or not isinstance(self.process, RunnerProcessControl)
            or not _same_object(self.adapter, self.process_controller)
            or any(not callable(method) for method in methods)
        ):
            raise ExecutionSafetyError(ExecutionSafetyReasonCode.INVALID_CONTRACT)
        try:
            bound = bind_authorized_credential_handles(
                self.target,
                self.credential_handles,
            )
        except TypeError, ValueError:
            raise ExecutionSafetyError(
                ExecutionSafetyReasonCode.INVALID_CONTRACT
            ) from None
        if bound != self.credential_handles:
            raise ExecutionSafetyError(ExecutionSafetyReasonCode.INVALID_CONTRACT)


def execute_staging_smoke(
    controls: StagingSmokeControls,
    *,
    runner_environment: tuple[tuple[str, str], ...],
) -> StagingSmokeResult:
    """Authenticate, observe, and clean up without exposing a mutation dispatch."""
    if not isinstance(controls, StagingSmokeControls):
        raise ExecutionSafetyError(ExecutionSafetyReasonCode.INVALID_CONTRACT)
    result: StagingSmokeResult | None = None
    failed = False
    try:
        controls.process.verify(
            controls.process_controller,
            runner_environment=runner_environment,
        )
        plan = prepare_staging_smoke(
            controls.target,
            controls.credential_handles,
        )
        authentication = controls.adapter.authenticate(plan)
        mutation_count = controls.adapter.business_mutation_count(plan)
        if (
            not isinstance(authentication, AuthenticationClassification)
            or isinstance(mutation_count, bool)
            or not isinstance(mutation_count, int)
            or mutation_count < 0
        ):
            failed = True
        else:
            result = evaluate_staging_smoke(
                plan,
                authentication,
                business_mutation_count=mutation_count,
            )
    except Exception:  # noqa: BLE001 - every runtime failure is normalized
        failed = True
    cleanup_failed = False
    try:
        if controls.adapter.cleanup() is not True:
            cleanup_failed = True
    except Exception:  # noqa: BLE001 - cleanup errors are normalized
        cleanup_failed = True
    try:
        controls.process.cleanup(controls.process_controller)
    except ExecutionSafetyError:
        cleanup_failed = True
    if cleanup_failed:
        raise ExecutionSafetyError(ExecutionSafetyReasonCode.PROCESS_CLEANUP_FAILED)
    if failed or result is None:
        raise ExecutionSafetyError(ExecutionSafetyReasonCode.STAGING_SMOKE_FAILED)
    return result


__all__ = [
    "AgentProcessController",
    "ExecutionSafetyError",
    "ExecutionSafetyReasonCode",
    "RunnerProcessControl",
    "RunnerSafetyControls",
    "StagingApprovalEvidence",
    "StagingApprovalProvider",
    "StagingApprovalRequest",
    "StagingSmokeAdapter",
    "StagingSmokeControls",
    "execute_staging_smoke",
    "require_staging_approval",
    "verify_runner_safety",
]
