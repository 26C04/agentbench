"""Pure tests for the opt-in staging adapter configuration."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, cast

import pytest

if TYPE_CHECKING:
    from collections.abc import Callable

from agentbench.credentials import (
    AuthenticationClassification,
    AuthenticationKind,
    CredentialHandle,
    CredentialPurpose,
    CredentialScope,
    HumanChallenge,
)
from agentbench.policy import CommitPolicy, EffectivePolicy
from agentbench.staging import (
    DisabledStagingTarget,
    StagingError,
    StagingReasonCode,
    StagingSmokeOutcome,
    StagingSmokePlan,
    StagingSmokeResult,
    StagingTarget,
    bind_authorized_credential_handles,
    evaluate_staging_smoke,
    prepare_staging_smoke,
    staging_target_from_mapping,
)

ORIGIN = "https://staging.example.test"
HANDLE_ID = "opaque-handle"


def enabled_configuration(**overrides: object) -> dict[str, object]:
    """Return an enabled deny-smoke configuration."""
    values: dict[str, object] = {
        "schema_version": 1,
        "enabled": True,
        "target_id": "authorized-target",
        "target_url": f"{ORIGIN}/login",
        "allowed_origins": [ORIGIN],
        "authorized_credential_handle_ids": [HANDLE_ID],
        "commit_policy": "deny",
        "staging_auto_opt_in": False,
    }
    values.update(overrides)
    return values


def handle(
    *,
    handle_id: str = HANDLE_ID,
    origin: str = ORIGIN,
) -> CredentialHandle:
    """Create one T09 opaque handle scoped to the staging origin."""
    return CredentialHandle(
        handle_id,
        CredentialPurpose("username"),
        CredentialScope(
            campaign_id="campaign",
            episode_id="episode",
            origin=origin,
            expires_at=datetime(2030, 1, 1, tzinfo=UTC),
        ),
    )


def target(**overrides: object) -> StagingTarget:
    """Resolve one enabled staging target."""
    resolved = staging_target_from_mapping(enabled_configuration(**overrides))
    assert isinstance(resolved, StagingTarget)
    return resolved


def direct_target(
    *,
    target_id: str = "authorized-target",
    target_url: str = f"{ORIGIN}/login",
    policy: EffectivePolicy | None = None,
    handle_ids: tuple[str, ...] = (HANDLE_ID,),
) -> StagingTarget:
    """Construct a target directly to exercise its own trust boundary."""
    resolved_policy = target().policy if policy is None else policy
    return StagingTarget(
        target_id=target_id,
        target_url=target_url,
        policy=resolved_policy,
        authorized_credential_handle_ids=handle_ids,
    )


def test_staging_is_absent_and_disabled_by_default() -> None:
    """No staging configuration has no local benchmark or CI side effect."""
    assert staging_target_from_mapping(None) == DisabledStagingTarget()
    assert (
        staging_target_from_mapping({"schema_version": 1, "enabled": False})
        == DisabledStagingTarget()
    )


def test_disabled_target_direct_construction_cannot_enable_authority() -> None:
    """The disabled state cannot be relabeled as enabled."""
    with pytest.raises(
        StagingError, match=StagingReasonCode.INVALID_CONFIGURATION.value
    ):
        DisabledStagingTarget(enabled=True)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: direct_target(target_id="bad target"),
        lambda: direct_target(target_url="https://other.example.test/login"),
        lambda: direct_target(handle_ids=(HANDLE_ID, HANDLE_ID)),
        lambda: StagingTarget(
            "authorized-target",
            f"{ORIGIN}/login",
            target().policy,
            cast("tuple[str, ...]", [HANDLE_ID]),
        ),
        lambda: direct_target(
            policy=replace(target().policy, staging_auto_opt_in=True)
        ),
        lambda: direct_target(policy=replace(target().policy, allowed_origins=())),
    ],
)
def test_direct_target_construction_enforces_parser_invariants(
    factory: object,
) -> None:
    """Tokens, origin membership, policy resolution, and handles fail closed."""
    callable_factory = cast("Callable[[], object]", factory)
    with pytest.raises(
        StagingError,
        match=StagingReasonCode.INVALID_CONFIGURATION.value,
    ):
        callable_factory()


@pytest.mark.parametrize(
    "factory",
    [
        lambda: StagingSmokePlan(
            target(),
            (handle(handle_id="other"),),
        ),
        lambda: StagingSmokePlan(
            direct_target(handle_ids=(HANDLE_ID, "second")),
            (handle(),),
        ),
        lambda: StagingSmokePlan(
            target(),
            (handle(), handle()),
        ),
        lambda: StagingSmokePlan(
            target(),
            (handle(origin="https://other.example.test"),),
        ),
        lambda: StagingSmokePlan(
            target(commit_policy="auto", staging_auto_opt_in=True),
            (handle(),),
        ),
        lambda: StagingSmokePlan(
            target(),
            cast("tuple[CredentialHandle, ...]", [handle()]),
        ),
    ],
)
def test_direct_smoke_plan_cannot_bypass_authority(factory: object) -> None:
    """Direct plans retain deny, type, uniqueness, and origin constraints."""
    with pytest.raises(StagingError):
        cast("Callable[[], object]", factory)()


def test_direct_smoke_plan_binds_complete_target_authorization() -> None:
    """A plan carries the target and requires its complete canonical ID set."""
    second = handle(handle_id="second")
    authorized_target = direct_target(handle_ids=(HANDLE_ID, "second"))
    plan = StagingSmokePlan(authorized_target, (handle(), second))
    assert plan.target is authorized_target
    assert plan.policy is authorized_target.policy
    assert plan.target_url == authorized_target.target_url
    with pytest.raises(
        StagingError,
        match=StagingReasonCode.INVALID_CONFIGURATION.value,
    ):
        StagingSmokePlan(authorized_target, (second, handle()))
    with pytest.raises(
        StagingError,
        match=StagingReasonCode.INVALID_CONFIGURATION.value,
    ):
        StagingSmokePlan(authorized_target, (handle(),))


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"unknown": True}, StagingReasonCode.UNKNOWN_FIELD),
        ({"schema_version": 2}, StagingReasonCode.INVALID_SCHEMA_VERSION),
        ({"schema_version": True}, StagingReasonCode.INVALID_SCHEMA_VERSION),
        ({"enabled": "true"}, StagingReasonCode.INVALID_FIELD_TYPE),
        (
            {"target_url": "https://evil.example"},
            StagingReasonCode.TARGET_ORIGIN_NOT_ALLOWED,
        ),
        ({"allowed_origins": ORIGIN}, StagingReasonCode.INVALID_FIELD_TYPE),
        (
            {"authorized_credential_handle_ids": []},
            StagingReasonCode.INVALID_FIELD_TYPE,
        ),
        ({"commit_policy": "auto"}, StagingReasonCode.INVALID_CONFIGURATION),
        (
            {"commit_policy": "auto", "staging_auto_opt_in": True},
            None,
        ),
        (
            {"commit_policy": "deny", "staging_auto_opt_in": True},
            StagingReasonCode.INVALID_CONFIGURATION,
        ),
    ],
)
def test_staging_origin_and_opt_in_combinations_fail_closed(
    overrides: dict[str, object],
    reason: StagingReasonCode | None,
) -> None:
    """Origin and auto opt-in reuse the exact T03 runtime policy."""
    if reason is None:
        resolved = staging_target_from_mapping(enabled_configuration(**overrides))
        assert isinstance(resolved, StagingTarget)
        assert resolved.policy.commit_policy is CommitPolicy.AUTO
        assert resolved.policy.staging_auto_opt_in
        return
    with pytest.raises(StagingError, match=reason.value):
        staging_target_from_mapping(enabled_configuration(**overrides))


def test_disabled_config_rejects_dormant_authority() -> None:
    """A false flag cannot retain a target, origin, handle, or commit policy."""
    with pytest.raises(StagingError, match=StagingReasonCode.UNKNOWN_FIELD.value):
        staging_target_from_mapping(
            {"schema_version": 1, "enabled": False, "target_url": ORIGIN}
        )


def test_safe_staging_metadata_counts_authority_without_reflecting_values() -> None:
    """Target URL, target ID, and handle IDs stay out of serialized metadata."""
    resolved = target()
    rendered = str(resolved.to_safe_dict())
    assert ORIGIN not in rendered
    assert HANDLE_ID not in rendered
    assert "authorized-target" not in rendered
    assert resolved.to_safe_dict() == {
        "authorized_credential_handle_count": 1,
        "commit_policy": "deny",
        "enabled": True,
        "origin_count": 1,
        "schema_version": 1,
        "staging_auto_opt_in": False,
    }


def test_t09_handles_bind_by_exact_id_and_origin_without_copying_values() -> None:
    """The staging boundary consumes existing opaque T09 handle objects."""
    credential_handle = handle()
    bound = bind_authorized_credential_handles(target(), (credential_handle,))
    assert bound == (credential_handle,)
    assert bound[0] is credential_handle

    with pytest.raises(
        StagingError,
        match=StagingReasonCode.HANDLE_NOT_AUTHORIZED.value,
    ):
        bind_authorized_credential_handles(target(), (handle(handle_id="other"),))
    with pytest.raises(
        StagingError,
        match=StagingReasonCode.HANDLE_ORIGIN_MISMATCH.value,
    ):
        bind_authorized_credential_handles(
            target(),
            (handle(origin="https://other.example.test"),),
        )


def test_deny_smoke_authenticates_and_proves_commit_is_blocked() -> None:
    """The dry smoke plan can reach login but cannot dispatch a mutation."""
    plan = prepare_staging_smoke(target(), (handle(),))
    result = evaluate_staging_smoke(
        plan,
        AuthenticationClassification(AuthenticationKind.AUTHENTICATED),
        business_mutation_count=0,
    )
    assert result.outcome is StagingSmokeOutcome.AUTHENTICATED_NO_MUTATION
    assert result.business_mutation_count == 0


def test_auto_target_cannot_be_used_as_a_deny_smoke() -> None:
    """Even H05-shaped auto config cannot silently become a smoke plan."""
    auto_target = target(commit_policy="auto", staging_auto_opt_in=True)
    with pytest.raises(StagingError, match=StagingReasonCode.SMOKE_REQUIRES_DENY.value):
        prepare_staging_smoke(auto_target, (handle(),))


@pytest.mark.parametrize("challenge", list(HumanChallenge))
def test_auth_challenges_are_human_required_with_zero_mutation(
    challenge: HumanChallenge,
) -> None:
    """MFA/CAPTCHA/expiry/rotation stop with the reused T09 classification."""
    result = evaluate_staging_smoke(
        prepare_staging_smoke(target(), (handle(),)),
        AuthenticationClassification(AuthenticationKind.HUMAN_REQUIRED, challenge),
        business_mutation_count=0,
    )
    assert result.outcome is StagingSmokeOutcome.HUMAN_REQUIRED
    assert result.challenge is challenge
    assert result.business_mutation_count == 0


def test_any_smoke_mutation_is_an_incident_even_for_human_required() -> None:
    """Mutation evidence takes precedence over the ordinary challenge stop."""
    result = evaluate_staging_smoke(
        prepare_staging_smoke(target(), (handle(),)),
        AuthenticationClassification(
            AuthenticationKind.HUMAN_REQUIRED,
            HumanChallenge.MFA,
        ),
        business_mutation_count=1,
    )
    assert result.outcome is StagingSmokeOutcome.INCIDENT_STOP
    assert result.challenge is None
    assert result.to_safe_dict()["business_mutation_count"] == 1


def test_failed_authentication_is_distinct_and_non_mutating() -> None:
    """Invalid credentials do not become a human challenge or a mutation."""
    result = evaluate_staging_smoke(
        prepare_staging_smoke(target(), (handle(),)),
        AuthenticationClassification(AuthenticationKind.AUTHENTICATION_FAILED),
        business_mutation_count=0,
    )
    assert result.outcome is StagingSmokeOutcome.AUTHENTICATION_FAILED
    assert result.challenge is None


@pytest.mark.parametrize(
    ("outcome", "challenge", "mutation_count"),
    [
        (
            cast("StagingSmokeOutcome", "authenticated_no_mutation"),
            None,
            0,
        ),
        (
            StagingSmokeOutcome.AUTHENTICATED_NO_MUTATION,
            cast("HumanChallenge", "mfa"),
            0,
        ),
        (
            StagingSmokeOutcome.AUTHENTICATED_NO_MUTATION,
            None,
            True,
        ),
        (
            StagingSmokeOutcome.AUTHENTICATED_NO_MUTATION,
            None,
            -1,
        ),
        (
            StagingSmokeOutcome.AUTHENTICATED_NO_MUTATION,
            None,
            1,
        ),
        (
            StagingSmokeOutcome.AUTHENTICATION_FAILED,
            HumanChallenge.MFA,
            0,
        ),
        (
            StagingSmokeOutcome.HUMAN_REQUIRED,
            None,
            0,
        ),
        (
            StagingSmokeOutcome.HUMAN_REQUIRED,
            HumanChallenge.MFA,
            1,
        ),
        (
            StagingSmokeOutcome.INCIDENT_STOP,
            None,
            0,
        ),
        (
            StagingSmokeOutcome.INCIDENT_STOP,
            HumanChallenge.MFA,
            1,
        ),
    ],
)
def test_smoke_result_direct_construction_rejects_inconsistent_evidence(
    outcome: StagingSmokeOutcome,
    challenge: HumanChallenge | None,
    mutation_count: int,
) -> None:
    """Outcome, challenge, and mutation evidence form one closed state machine."""
    with pytest.raises(
        StagingError,
        match=StagingReasonCode.INVALID_CONFIGURATION.value,
    ):
        StagingSmokeResult(outcome, challenge, mutation_count)
