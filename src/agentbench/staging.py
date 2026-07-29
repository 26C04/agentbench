"""Feature-flagged staging target configuration and no-mutation smoke policy."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, cast

from agentbench.credentials import (
    AuthenticationClassification,
    AuthenticationKind,
    CredentialHandle,
    HumanChallenge,
)
from agentbench.policy import (
    CommitPolicy,
    DenyDecision,
    EffectivePolicy,
    Environment,
    PolicyReasonCode,
    RuntimeConfiguration,
    canonicalize_origin,
    decide_action,
    resolve_runtime_policy,
)


class StagingReasonCode(StrEnum):
    """Stable staging configuration and safety diagnostics."""

    INVALID_CONFIGURATION = "staging.invalid_configuration"
    INVALID_SCHEMA_VERSION = "staging.invalid_schema_version"
    UNKNOWN_FIELD = "staging.unknown_field"
    REQUIRED_FIELD_MISSING = "staging.required_field_missing"
    INVALID_FIELD_TYPE = "staging.invalid_field_type"
    TARGET_ORIGIN_NOT_ALLOWED = "staging.target_origin_not_allowed"
    HANDLE_NOT_AUTHORIZED = "staging.handle_not_authorized"
    HANDLE_ORIGIN_MISMATCH = "staging.handle_origin_mismatch"
    SMOKE_REQUIRES_DENY = "staging.smoke_requires_deny"
    BUSINESS_MUTATION_DETECTED = "staging.business_mutation_detected"


@dataclass(slots=True)
class StagingError(ValueError):
    """Fail-closed staging error that does not reflect input values."""

    reason_code: StagingReasonCode

    def __str__(self) -> str:
        """Render only the stable reason code."""
        return self.reason_code.value


@dataclass(frozen=True, slots=True)
class DisabledStagingTarget:
    """Explicit state used when no staging target has been authorized."""

    enabled: bool = False

    def __post_init__(self) -> None:
        """Reject construction of a deceptively enabled disabled target."""
        if not isinstance(self.enabled, bool) or self.enabled:
            raise StagingError(StagingReasonCode.INVALID_CONFIGURATION)

    def to_safe_dict(self) -> dict[str, object]:
        """Serialize the non-operational state."""
        return {"enabled": False, "schema_version": 1}


@dataclass(frozen=True, slots=True)
class StagingTarget:
    """Validated runtime staging adapter configuration."""

    target_id: str
    target_url: str
    policy: EffectivePolicy
    authorized_credential_handle_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        """Require a resolved authorized target and immutable handle set."""
        if (
            not isinstance(self.target_id, str)
            or not isinstance(self.target_url, str)
            or not isinstance(self.authorized_credential_handle_ids, tuple)
        ):
            raise StagingError(StagingReasonCode.INVALID_CONFIGURATION)
        try:
            _token(self.target_id)
            parsed_handles = _string_sequence(self.authorized_credential_handle_ids)
            _validate_staging_policy(self.policy, self.target_url)
        except StagingError, TypeError, ValueError:
            raise StagingError(StagingReasonCode.INVALID_CONFIGURATION) from None
        if parsed_handles != self.authorized_credential_handle_ids:
            raise StagingError(StagingReasonCode.INVALID_CONFIGURATION)

    def to_safe_dict(self) -> dict[str, object]:
        """Serialize policy metadata without target or handle values."""
        return {
            "authorized_credential_handle_count": len(
                self.authorized_credential_handle_ids
            ),
            "commit_policy": self.policy.commit_policy.value,
            "enabled": True,
            "origin_count": len(self.policy.allowed_origins),
            "schema_version": 1,
            "staging_auto_opt_in": self.policy.staging_auto_opt_in,
        }


type StagingTargetState = DisabledStagingTarget | StagingTarget

_TOKEN: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,255}")
_DISABLED_FIELDS: Final = frozenset({"schema_version", "enabled"})
_ENABLED_FIELDS: Final = frozenset(
    {
        "schema_version",
        "enabled",
        "target_id",
        "target_url",
        "allowed_origins",
        "authorized_credential_handle_ids",
        "commit_policy",
        "staging_auto_opt_in",
    }
)


def _mapping(value: object) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise StagingError(StagingReasonCode.INVALID_CONFIGURATION)
    return cast("Mapping[str, object]", value)


def _token(value: object) -> str:
    if not isinstance(value, str) or _TOKEN.fullmatch(value) is None:
        raise StagingError(StagingReasonCode.INVALID_FIELD_TYPE)
    return value


def _string_sequence(value: object) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or not value:
        raise StagingError(StagingReasonCode.INVALID_FIELD_TYPE)
    result = tuple(_token(item) for item in value)
    if len(result) != len(set(result)):
        raise StagingError(StagingReasonCode.INVALID_FIELD_TYPE)
    return result


def _validate_staging_policy(policy: object, target_url: object) -> None:
    if (
        not isinstance(policy, EffectivePolicy)
        or not isinstance(target_url, str)
        or policy.environment is not Environment.STAGING
        or not isinstance(policy.allowed_origins, tuple)
        or not policy.allowed_origins
    ):
        raise StagingError(StagingReasonCode.INVALID_CONFIGURATION)
    try:
        allowed_origins = tuple(origin.serialized for origin in policy.allowed_origins)
        resolved = resolve_runtime_policy(
            RuntimeConfiguration(
                environment=Environment.STAGING,
                allowed_origins=allowed_origins,
                commit_policy=policy.commit_policy,
                staging_auto_opt_in=policy.staging_auto_opt_in,
                budgets=policy.budgets,
            )
        )
        target_origin = canonicalize_origin(target_url)
    except AttributeError, TypeError, ValueError:
        raise StagingError(StagingReasonCode.INVALID_CONFIGURATION) from None
    if resolved != policy or target_origin not in policy.allowed_origins:
        raise StagingError(StagingReasonCode.INVALID_CONFIGURATION)


def _disabled_target(values: Mapping[str, object]) -> DisabledStagingTarget:
    if set(values) != _DISABLED_FIELDS:
        raise StagingError(StagingReasonCode.UNKNOWN_FIELD)
    return DisabledStagingTarget()


def staging_target_from_mapping(
    value: Mapping[str, object] | None,
) -> StagingTargetState:
    """Resolve optional staging config while leaving the default path disabled."""
    if value is None:
        return DisabledStagingTarget()
    values = _mapping(value)
    if set(values).difference(_ENABLED_FIELDS):
        raise StagingError(StagingReasonCode.UNKNOWN_FIELD)
    schema_version = values.get("schema_version")
    if type(schema_version) is not int or schema_version != 1:
        raise StagingError(StagingReasonCode.INVALID_SCHEMA_VERSION)
    enabled = values.get("enabled")
    if not isinstance(enabled, bool):
        raise StagingError(StagingReasonCode.INVALID_FIELD_TYPE)
    if not enabled:
        return _disabled_target(values)
    missing = _ENABLED_FIELDS.difference(values)
    if missing:
        raise StagingError(StagingReasonCode.REQUIRED_FIELD_MISSING)

    target_id = _token(values["target_id"])
    target_url = values["target_url"]
    allowed_origins = values["allowed_origins"]
    commit_policy = values["commit_policy"]
    auto_opt_in = values["staging_auto_opt_in"]
    if (
        not isinstance(target_url, str)
        or isinstance(allowed_origins, (str, bytes))
        or not isinstance(allowed_origins, Sequence)
        or not isinstance(commit_policy, str)
        or not isinstance(auto_opt_in, bool)
    ):
        raise StagingError(StagingReasonCode.INVALID_FIELD_TYPE)
    try:
        policy = resolve_runtime_policy(
            RuntimeConfiguration(
                environment=Environment.STAGING,
                allowed_origins=tuple(cast("Sequence[str]", allowed_origins)),
                commit_policy=CommitPolicy(commit_policy),
                staging_auto_opt_in=auto_opt_in,
            )
        )
        target_origin = canonicalize_origin(target_url)
    except TypeError, ValueError:
        raise StagingError(StagingReasonCode.INVALID_CONFIGURATION) from None
    if target_origin not in policy.allowed_origins:
        raise StagingError(StagingReasonCode.TARGET_ORIGIN_NOT_ALLOWED)
    return StagingTarget(
        target_id=target_id,
        target_url=target_url,
        policy=policy,
        authorized_credential_handle_ids=_string_sequence(
            values["authorized_credential_handle_ids"]
        ),
    )


def bind_authorized_credential_handles(
    target: StagingTarget,
    handles: Sequence[CredentialHandle],
) -> tuple[CredentialHandle, ...]:
    """Bind T09 handles only when their ID and exact origin are authorized."""
    if not isinstance(target, StagingTarget):
        raise StagingError(StagingReasonCode.INVALID_CONFIGURATION)
    supplied = tuple(handles)
    if not supplied or any(
        not isinstance(handle, CredentialHandle) for handle in supplied
    ):
        raise StagingError(StagingReasonCode.INVALID_CONFIGURATION)
    by_id = {handle.handle_id: handle for handle in supplied}
    if len(by_id) != len(supplied) or set(by_id) != set(
        target.authorized_credential_handle_ids
    ):
        raise StagingError(StagingReasonCode.HANDLE_NOT_AUTHORIZED)
    origin = canonicalize_origin(target.target_url).serialized
    if any(handle.scope.origin != origin for handle in supplied):
        raise StagingError(StagingReasonCode.HANDLE_ORIGIN_MISMATCH)
    return tuple(
        by_id[handle_id] for handle_id in target.authorized_credential_handle_ids
    )


@dataclass(frozen=True, slots=True)
class StagingSmokePlan:
    """Proof that a smoke run can authenticate but cannot mutate."""

    target: StagingTarget
    credential_handles: tuple[CredentialHandle, ...]

    @property
    def policy(self) -> EffectivePolicy:
        """Expose the policy from the bound validated target."""
        return self.target.policy

    @property
    def target_url(self) -> str:
        """Expose the URL from the bound validated target."""
        return self.target.target_url

    def __post_init__(self) -> None:
        """Require an exact authorized-handle set on a deny-only target."""
        if (
            not isinstance(self.target, StagingTarget)
            or self.target.policy.commit_policy is not CommitPolicy.DENY
            or not isinstance(self.credential_handles, tuple)
            or not self.credential_handles
        ):
            raise StagingError(StagingReasonCode.SMOKE_REQUIRES_DENY)
        try:
            bound = bind_authorized_credential_handles(
                self.target,
                self.credential_handles,
            )
        except StagingError, TypeError, ValueError:
            raise StagingError(StagingReasonCode.INVALID_CONFIGURATION) from None
        if bound != self.credential_handles:
            raise StagingError(StagingReasonCode.INVALID_CONFIGURATION)
        commit_probe = decide_action(
            self.target.policy,
            action_signature="staging-smoke-commit-probe",
            mutation_capable=True,
            target_url=self.target.target_url,
        )
        if not isinstance(commit_probe, DenyDecision) or (
            commit_probe.reason_code is not PolicyReasonCode.MUTATION_DENIED
        ):
            raise StagingError(StagingReasonCode.SMOKE_REQUIRES_DENY)


def prepare_staging_smoke(
    target: StagingTarget,
    handles: Sequence[CredentialHandle],
) -> StagingSmokePlan:
    """Prepare an authorized authentication-only smoke plan."""
    if target.policy.commit_policy is not CommitPolicy.DENY:
        raise StagingError(StagingReasonCode.SMOKE_REQUIRES_DENY)
    bound = bind_authorized_credential_handles(target, handles)
    commit_probe = decide_action(
        target.policy,
        action_signature="staging-smoke-commit-probe",
        mutation_capable=True,
        target_url=target.target_url,
    )
    if not isinstance(commit_probe, DenyDecision) or (
        commit_probe.reason_code is not PolicyReasonCode.MUTATION_DENIED
    ):
        raise StagingError(StagingReasonCode.SMOKE_REQUIRES_DENY)
    return StagingSmokePlan(target, bound)


class StagingSmokeOutcome(StrEnum):
    """Safe terminal states for an authentication-only staging smoke."""

    AUTHENTICATED_NO_MUTATION = "authenticated_no_mutation"
    AUTHENTICATION_FAILED = "authentication_failed"
    HUMAN_REQUIRED = "human_required"
    INCIDENT_STOP = "incident_stop"


@dataclass(frozen=True, slots=True)
class StagingSmokeResult:
    """Value-safe smoke result with explicit mutation evidence."""

    outcome: StagingSmokeOutcome
    challenge: HumanChallenge | None
    business_mutation_count: int

    def __post_init__(self) -> None:
        """Reject contradictory outcome, challenge, and mutation evidence."""
        if (
            not isinstance(self.outcome, StagingSmokeOutcome)
            or (
                self.challenge is not None
                and not isinstance(self.challenge, HumanChallenge)
            )
            or isinstance(self.business_mutation_count, bool)
            or not isinstance(self.business_mutation_count, int)
            or self.business_mutation_count < 0
        ):
            raise StagingError(StagingReasonCode.INVALID_CONFIGURATION)
        if self.outcome is StagingSmokeOutcome.INCIDENT_STOP:
            consistent = self.business_mutation_count > 0 and self.challenge is None
        elif self.outcome is StagingSmokeOutcome.HUMAN_REQUIRED:
            consistent = (
                self.business_mutation_count == 0 and self.challenge is not None
            )
        else:
            consistent = self.business_mutation_count == 0 and self.challenge is None
        if not consistent:
            raise StagingError(StagingReasonCode.INVALID_CONFIGURATION)

    def to_safe_dict(self) -> dict[str, object]:
        """Serialize without credentials or business values."""
        return {
            "business_mutation_count": self.business_mutation_count,
            "challenge": None if self.challenge is None else self.challenge.value,
            "outcome": self.outcome.value,
            "schema_version": 1,
        }


def evaluate_staging_smoke(
    plan: StagingSmokePlan,
    authentication: AuthenticationClassification,
    *,
    business_mutation_count: int,
) -> StagingSmokeResult:
    """Stop at authentication and turn any observed mutation into an incident."""
    if (
        not isinstance(plan, StagingSmokePlan)
        or not isinstance(authentication, AuthenticationClassification)
        or isinstance(business_mutation_count, bool)
        or not isinstance(business_mutation_count, int)
        or business_mutation_count < 0
    ):
        raise StagingError(StagingReasonCode.INVALID_CONFIGURATION)
    if business_mutation_count:
        return StagingSmokeResult(
            StagingSmokeOutcome.INCIDENT_STOP,
            None,
            business_mutation_count,
        )
    if authentication.kind is AuthenticationKind.HUMAN_REQUIRED:
        return StagingSmokeResult(
            StagingSmokeOutcome.HUMAN_REQUIRED,
            authentication.challenge,
            0,
        )
    outcome = (
        StagingSmokeOutcome.AUTHENTICATED_NO_MUTATION
        if authentication.kind is AuthenticationKind.AUTHENTICATED
        else StagingSmokeOutcome.AUTHENTICATION_FAILED
    )
    return StagingSmokeResult(outcome, None, 0)


__all__ = [
    "DisabledStagingTarget",
    "StagingError",
    "StagingReasonCode",
    "StagingSmokeOutcome",
    "StagingSmokePlan",
    "StagingSmokeResult",
    "StagingTarget",
    "StagingTargetState",
    "bind_authorized_credential_handles",
    "evaluate_staging_smoke",
    "prepare_staging_smoke",
    "staging_target_from_mapping",
]
