"""T19 process, staging-smoke, and external-approval integration tests."""
# ruff: noqa: D103

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import PureWindowsPath

import pytest

from agentbench.credentials import (
    AuthenticationClassification,
    AuthenticationKind,
    CredentialHandle,
    CredentialPurpose,
    CredentialScope,
    HumanChallenge,
)
from agentbench.execution_safety import (
    ExecutionSafetyError,
    ExecutionSafetyReasonCode,
    RunnerProcessControl,
    RunnerSafetyControls,
    StagingApprovalEvidence,
    StagingApprovalRequest,
    StagingSmokeControls,
    execute_staging_smoke,
    require_staging_approval,
    verify_runner_safety,
)
from agentbench.isolation import (
    AgentProcessLaunch,
    IsolationConfiguration,
    IsolationResource,
    IsolationRole,
    build_agent_environment,
)
from agentbench.policy import CommitPolicy, Environment
from agentbench.staging import (
    StagingSmokeOutcome,
    StagingSmokePlan,
    StagingTarget,
    staging_target_from_mapping,
)

NOW = datetime(2026, 7, 29, 1, 0, tzinfo=UTC)
ORIGIN = "https://staging.example.test"
RUNNER_ENVIRONMENT = (
    ("ComSpec", "C:\\Windows\\System32\\cmd.exe"),
    ("PRIVATE_TOKEN", "credential-sentinel"),
)


def _process_control() -> RunnerProcessControl:
    configuration = IsolationConfiguration(
        accounts=(
            (IsolationRole.RUNNER, "HOST\\Runner"),
            (IsolationRole.AGENT, "HOST\\Agent"),
            (IsolationRole.REVIEWER, "HOST\\Reviewer"),
        ),
        resources=tuple(
            (
                resource,
                PureWindowsPath(f"D:\\Final\\{resource.value.replace('_', '-')}"),
            )
            for resource in IsolationResource
        ),
    )
    return RunnerProcessControl(
        isolation_configuration=configuration,
        allowed_environment_names=("ComSpec",),
    )


def _launch(*, arguments: tuple[str, ...] = ()) -> AgentProcessLaunch:
    source = dict(RUNNER_ENVIRONMENT)
    return AgentProcessLaunch(
        executable="C:\\AgentBench\\agent.exe",
        arguments=arguments,
        working_directory=PureWindowsPath("C:\\AgentBench\\work"),
        environment=build_agent_environment(source, allowed_names=("ComSpec",)),
    )


@dataclass(slots=True)
class _ProcessController:
    agent_process_launch: AgentProcessLaunch
    cleanup_result: bool = True
    cleanup_calls: int = 0

    def cleanup_agent_processes(self) -> bool:
        self.cleanup_calls += 1
        return self.cleanup_result


def _target() -> StagingTarget:
    resolved = staging_target_from_mapping(
        {
            "schema_version": 1,
            "enabled": True,
            "target_id": "approved-target",
            "target_url": f"{ORIGIN}/login",
            "allowed_origins": [ORIGIN],
            "authorized_credential_handle_ids": ["opaque-handle"],
            "commit_policy": "deny",
            "staging_auto_opt_in": False,
        }
    )
    assert isinstance(resolved, StagingTarget)
    return resolved


def _handle() -> CredentialHandle:
    return CredentialHandle(
        "opaque-handle",
        CredentialPurpose("username"),
        CredentialScope(
            "campaign",
            "episode",
            ORIGIN,
            NOW + timedelta(hours=1),
        ),
    )


@dataclass(slots=True)
class _SmokeRuntime:
    authentication: AuthenticationClassification
    agent_process_launch: AgentProcessLaunch
    mutation_count: int = 0
    cleanup_result: bool = True
    process_cleanup_result: bool = True
    cleanup_calls: int = 0
    process_cleanup_calls: int = 0

    def authenticate(self, plan: StagingSmokePlan) -> AuthenticationClassification:
        assert plan.policy.commit_policy is CommitPolicy.DENY
        return self.authentication

    def business_mutation_count(self, plan: StagingSmokePlan) -> int:
        assert plan.target_url == f"{ORIGIN}/login"
        return self.mutation_count

    def cleanup(self) -> bool:
        self.cleanup_calls += 1
        return self.cleanup_result

    def cleanup_agent_processes(self) -> bool:
        self.process_cleanup_calls += 1
        return self.process_cleanup_result


@dataclass(slots=True)
class _FailingSmokeRuntime:
    authentication: AuthenticationClassification
    cleanup_calls: int = 0
    process_cleanup_calls: int = 0

    @property
    def agent_process_launch(self) -> AgentProcessLaunch:
        message = "private-provider-failure"
        raise RuntimeError(message)

    def authenticate(self, plan: StagingSmokePlan) -> AuthenticationClassification:
        del plan
        return self.authentication

    def business_mutation_count(self, plan: StagingSmokePlan) -> int:
        del plan
        return 0

    def cleanup(self) -> bool:
        self.cleanup_calls += 1
        return True

    def cleanup_agent_processes(self) -> bool:
        self.process_cleanup_calls += 1
        return True


def _smoke(
    runtime: _SmokeRuntime,
) -> tuple[StagingSmokeControls, _SmokeRuntime]:
    return (
        StagingSmokeControls(
            target=_target(),
            credential_handles=(_handle(),),
            adapter=runtime,
            process=_process_control(),
            process_controller=runtime,
        ),
        runtime,
    )


def test_smoke_controls_reject_detached_process_controller() -> None:
    runtime = _SmokeRuntime(
        AuthenticationClassification(AuthenticationKind.AUTHENTICATED),
        _launch(),
    )
    with pytest.raises(
        ExecutionSafetyError,
        match=ExecutionSafetyReasonCode.INVALID_CONTRACT.value,
    ):
        StagingSmokeControls(
            target=_target(),
            credential_handles=(_handle(),),
            adapter=runtime,
            process=_process_control(),
            process_controller=_ProcessController(_launch()),
        )


def test_probe_failure_is_stable_and_smoke_still_runs_both_cleanups() -> None:
    runtime = _FailingSmokeRuntime(
        AuthenticationClassification(AuthenticationKind.AUTHENTICATED)
    )
    with pytest.raises(
        ExecutionSafetyError,
        match=ExecutionSafetyReasonCode.PROCESS_PROBE_FAILED.value,
    ) as direct_failure:
        _process_control().verify(
            runtime,
            runner_environment=RUNNER_ENVIRONMENT,
        )
    assert "private-provider-failure" not in str(direct_failure.value)

    controls = StagingSmokeControls(
        target=_target(),
        credential_handles=(_handle(),),
        adapter=runtime,
        process=_process_control(),
        process_controller=runtime,
    )
    with pytest.raises(
        ExecutionSafetyError,
        match=ExecutionSafetyReasonCode.STAGING_SMOKE_FAILED.value,
    ):
        execute_staging_smoke(
            controls,
            runner_environment=RUNNER_ENVIRONMENT,
        )
    assert runtime.cleanup_calls == 1
    assert runtime.process_cleanup_calls == 1


def test_process_probe_uses_actual_controller_launch() -> None:
    control = _process_control()
    control.verify(
        _ProcessController(_launch()),
        runner_environment=RUNNER_ENVIRONMENT,
    )
    leaked = _ProcessController(_launch(arguments=("D:\\Final\\holdout-package",)))
    with pytest.raises(
        ExecutionSafetyError,
        match=ExecutionSafetyReasonCode.PROCESS_PROBE_FAILED.value,
    ):
        control.verify(
            leaked,
            runner_environment=RUNNER_ENVIRONMENT,
        )


def test_final_and_staging_runs_fail_closed_without_controls() -> None:
    controller = _ProcessController(_launch())
    with pytest.raises(
        ExecutionSafetyError,
        match=ExecutionSafetyReasonCode.PROCESS_CONTROL_REQUIRED.value,
    ):
        verify_runner_safety(
            RunnerSafetyControls(),
            environment=Environment.BENCHMARK,
            process_controller=controller,
            runner_environment=RUNNER_ENVIRONMENT,
            final_evaluation=True,
        )
    with pytest.raises(
        ExecutionSafetyError,
        match=ExecutionSafetyReasonCode.STAGING_TARGET_REQUIRED.value,
    ):
        verify_runner_safety(
            RunnerSafetyControls(),
            environment=Environment.STAGING,
            process_controller=controller,
            runner_environment=RUNNER_ENVIRONMENT,
            final_evaluation=False,
        )


@pytest.mark.parametrize(
    "challenge",
    [
        HumanChallenge.MFA,
        HumanChallenge.CAPTCHA,
        HumanChallenge.PASSWORD_ROTATION,
        HumanChallenge.CREDENTIALS_EXPIRED,
    ],
)
def test_deny_smoke_human_challenges_are_zero_mutation(
    challenge: HumanChallenge,
) -> None:
    adapter = _SmokeRuntime(
        AuthenticationClassification(AuthenticationKind.HUMAN_REQUIRED, challenge),
        _launch(),
    )
    controls, controller = _smoke(adapter)
    result = execute_staging_smoke(
        controls,
        runner_environment=RUNNER_ENVIRONMENT,
    )

    assert result.outcome is StagingSmokeOutcome.HUMAN_REQUIRED
    assert result.challenge is challenge
    assert result.business_mutation_count == 0
    assert adapter.cleanup_calls == 1
    assert controller.process_cleanup_calls == 1


def test_deny_smoke_reports_any_observed_mutation_as_incident() -> None:
    adapter = _SmokeRuntime(
        AuthenticationClassification(AuthenticationKind.AUTHENTICATED),
        _launch(),
        mutation_count=1,
    )
    controls, _ = _smoke(adapter)
    result = execute_staging_smoke(
        controls,
        runner_environment=RUNNER_ENVIRONMENT,
    )
    assert result.outcome is StagingSmokeOutcome.INCIDENT_STOP


def test_smoke_cleanup_requires_literal_positive_evidence() -> None:
    adapter = _SmokeRuntime(
        AuthenticationClassification(AuthenticationKind.AUTHENTICATED),
        _launch(),
        cleanup_result=False,
    )
    controls, _ = _smoke(adapter)
    with pytest.raises(
        ExecutionSafetyError,
        match=ExecutionSafetyReasonCode.PROCESS_CLEANUP_FAILED.value,
    ):
        execute_staging_smoke(
            controls,
            runner_environment=RUNNER_ENVIRONMENT,
        )


def _approval(
    *,
    maximum_episode_count: int = 2,
) -> StagingApprovalEvidence:
    return StagingApprovalEvidence(
        approval_id="external-evidence",
        approver_id="target-owner",
        rollback_owner_id="rollback-owner",
        target_id="approved-target",
        campaign_id="campaign",
        suite="standard",
        commit_policy=CommitPolicy.AUTO,
        auto_commit=True,
        maximum_episode_count=maximum_episode_count,
        valid_from=NOW - timedelta(minutes=1),
        expires_at=NOW + timedelta(minutes=10),
    )


def test_auto_commit_requires_exact_bounded_external_evidence() -> None:
    request = StagingApprovalRequest(
        target_id="approved-target",
        campaign_id="campaign",
        suite="standard",
        episode_count=2,
        commit_policy=CommitPolicy.AUTO,
        auto_commit=True,
    )
    require_staging_approval(request, _approval(), now=NOW)
    for evidence, now in (
        (None, NOW),
        (_approval(maximum_episode_count=1), NOW),
        (_approval(), NOW + timedelta(hours=1)),
    ):
        with pytest.raises(ExecutionSafetyError):
            require_staging_approval(request, evidence, now=now)
