"""Fail-closed runtime policy decisions for AgentBench episodes.

The module deliberately keeps policy evaluation independent from browser and model
adapters.  Callers resolve configuration once during preflight and then pass the
immutable :class:`EffectivePolicy` to the pure decision functions below.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Final, Self, cast
from urllib.parse import SplitResult, urlsplit


class Environment(StrEnum):
    """Runtime isolation level."""

    BENCHMARK = "benchmark"
    STAGING = "staging"
    PRODUCTION = "production"


class CommitPolicy(StrEnum):
    """Permission required for a mutation-capable action."""

    DENY = "deny"
    REQUIRE_APPROVAL = "require_approval"
    AUTO = "auto"


class ConfigurationReasonCode(StrEnum):
    """Stable codes for configuration rejected during preflight."""

    MISSING_ENVIRONMENT = "config.missing_environment"
    UNKNOWN_ENVIRONMENT = "config.unknown_environment"
    UNKNOWN_COMMIT_POLICY = "config.unknown_commit_policy"
    UNKNOWN_FIELD = "config.unknown_field"
    MISSING_ALLOWED_ORIGINS = "config.missing_allowed_origins"
    INVALID_ALLOWED_ORIGIN = "config.invalid_allowed_origin"
    BENCHMARK_ORIGIN_NOT_LOCAL = "config.benchmark_origin_not_local"
    STAGING_AUTO_OPT_IN_REQUIRED = "config.staging_auto_opt_in_required"
    CONTRADICTORY_STAGING_AUTO_OPT_IN = "config.contradictory_staging_auto_opt_in"
    PRODUCTION_AUTO_FORBIDDEN = "config.production_auto_forbidden"
    INVALID_BUDGETS = "config.invalid_budgets"
    INVALID_FIELD_TYPE = "config.invalid_field_type"


class PolicyReasonCode(StrEnum):
    """Stable reason codes emitted by runtime decisions."""

    NAVIGATION_ALLOWED = "policy.navigation_allowed"
    NON_MUTATING_ACTION_ALLOWED = "policy.non_mutating_action_allowed"
    AUTO_MUTATION_ALLOWED = "policy.auto_mutation_allowed"
    MUTATION_REQUIRES_APPROVAL = "policy.mutation_requires_approval"
    MUTATION_DENIED = "policy.mutation_denied"
    INVALID_TARGET_URL = "policy.invalid_target_url"
    ORIGIN_NOT_ALLOWED = "policy.origin_not_allowed"
    MUTATION_TARGET_REQUIRED = "policy.mutation_target_required"
    TOOL_CALL_BUDGET_EXHAUSTED = "policy.tool_call_budget_exhausted"
    TIME_BUDGET_EXHAUSTED = "policy.time_budget_exhausted"
    CONSECUTIVE_TOOL_ERRORS_EXHAUSTED = "policy.consecutive_tool_errors_exhausted"
    REPEATED_FAILED_ACTION_EXHAUSTED = "policy.repeated_failed_action_exhausted"
    BUDGET_AVAILABLE = "policy.budget_available"


class PolicyInputReasonCode(StrEnum):
    """Stable diagnostics for invalid inputs to pure policy helpers."""

    INVALID_BUDGET_LIMITS = "input.invalid_budget_limits"
    INVALID_BUDGET_STATE = "input.invalid_budget_state"
    NON_MONOTONIC_TIME = "input.non_monotonic_elapsed_time"
    EMPTY_ACTION_SIGNATURE = "input.empty_action_signature"
    EMPTY_ACTION_NAME = "input.empty_action_name"
    INVALID_MUTATION_CAPABILITY = "input.invalid_mutation_capability"
    NON_JSON_ACTION_ARGUMENTS = "input.non_json_action_arguments"


@dataclass(frozen=True, slots=True)
class PolicyInputError(ValueError):
    """A programmer-facing invalid input to a pure policy helper."""

    reason_code: PolicyInputReasonCode

    def __str__(self) -> str:
        """Render the stable input diagnostic."""
        return self.reason_code.value


@dataclass(frozen=True, slots=True)
class PolicyConfigurationError(ValueError):
    """A stable, non-adapter-specific preflight rejection."""

    reason_code: ConfigurationReasonCode
    field_name: str | None = None

    def __str__(self) -> str:
        """Render a stable diagnostic without echoing unsafe input."""
        if self.field_name is None:
            return self.reason_code.value
        return f"{self.reason_code.value}: {self.field_name}"


@dataclass(frozen=True, slots=True)
class Origin:
    """A canonical HTTP(S) origin."""

    scheme: str
    host: str
    port: int | None = None

    @property
    def serialized(self) -> str:
        """Return the canonical ASCII origin."""
        host = f"[{self.host}]" if ":" in self.host else self.host
        port = "" if self.port is None else f":{self.port}"
        return f"{self.scheme}://{host}{port}"

    @property
    def is_localhost(self) -> bool:
        """Whether this origin is guaranteed local without a DNS lookup."""
        return self.host == "localhost" or self.host.endswith(".localhost")

    def __str__(self) -> str:
        """Return the canonical origin string."""
        return self.serialized


_HOST_LABEL: Final[re.Pattern[str]] = re.compile(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?")
_DEFAULT_PORTS: Final[dict[str, int]] = {"http": 80, "https": 443}
_MAX_PORT: Final[int] = 65535
_URL_FORBIDDEN_CHARACTERS: Final[frozenset[str]] = frozenset("\\\r\n\t")


def _split_http_url(value: str) -> SplitResult:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError
    if any(character in value for character in _URL_FORBIDDEN_CHARACTERS):
        raise ValueError
    try:
        parsed = urlsplit(value)
    except ValueError as error:
        raise ValueError from error
    if parsed.scheme.lower() not in _DEFAULT_PORTS or not parsed.netloc:
        raise ValueError
    if parsed.username is not None or parsed.password is not None:
        raise ValueError
    return parsed


def _canonical_host(parsed: SplitResult) -> str:
    raw_host = parsed.hostname
    if raw_host is None or "%" in raw_host:
        raise ValueError
    if raw_host.endswith(".."):
        raise ValueError
    raw_host = raw_host.rstrip(".").lower()
    if not raw_host:
        raise ValueError

    try:
        address = ipaddress.ip_address(raw_host)
    except ValueError:
        try:
            host = raw_host.encode("idna").decode("ascii")
        except UnicodeError as error:
            raise ValueError from error
        if all(character in "0123456789." for character in host):
            raise ValueError from None
        labels = host.split(".")
        if any(_HOST_LABEL.fullmatch(label) is None for label in labels):
            raise ValueError from None
        return host

    if address.is_loopback:
        return "localhost"
    return address.compressed


def canonicalize_origin(url: str) -> Origin:
    """Extract and canonicalize the HTTP(S) origin of *url*.

    Paths, queries, and fragments do not participate in web origin comparison.
    User-info, ambiguous backslash URLs, invalid/zone-scoped IP addresses, and
    non-HTTP schemes fail closed.
    """
    parsed = _split_http_url(url)
    scheme = parsed.scheme.lower()
    host = _canonical_host(parsed)
    try:
        explicit_port = parsed.port
    except ValueError as error:
        raise ValueError from error
    if explicit_port is not None and not 1 <= explicit_port <= _MAX_PORT:
        raise ValueError
    port = None if explicit_port == _DEFAULT_PORTS[scheme] else explicit_port
    return Origin(scheme=scheme, host=host, port=port)


@dataclass(frozen=True, slots=True)
class BudgetLimits:
    """Hard episode limits."""

    max_tool_calls: int = 50
    max_elapsed_seconds: float = 180
    max_consecutive_tool_errors: int = 3
    max_failed_action_repeats: int = 3

    def __post_init__(self) -> None:
        """Reject zero, negative, boolean, or non-numeric limits."""
        integer_limits = (
            self.max_tool_calls,
            self.max_consecutive_tool_errors,
            self.max_failed_action_repeats,
        )
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in integer_limits
        ):
            raise PolicyInputError(PolicyInputReasonCode.INVALID_BUDGET_LIMITS)
        if (
            isinstance(self.max_elapsed_seconds, bool)
            or not isinstance(self.max_elapsed_seconds, (int, float))
            or not math.isfinite(self.max_elapsed_seconds)
            or self.max_elapsed_seconds <= 0
        ):
            raise PolicyInputError(PolicyInputReasonCode.INVALID_BUDGET_LIMITS)


@dataclass(frozen=True, slots=True)
class RuntimeConfiguration:
    """Unresolved runtime configuration accepted by preflight."""

    environment: Environment
    allowed_origins: tuple[str, ...]
    commit_policy: CommitPolicy | None = None
    staging_auto_opt_in: bool = False
    budgets: BudgetLimits = field(default_factory=BudgetLimits)


@dataclass(frozen=True, slots=True)
class RunPolicyMetadata:
    """Deeply immutable policy fields persisted with a run."""

    schema_version: int
    environment: str
    commit_policy: str
    staging_auto_opt_in: bool
    allowed_origins: tuple[str, ...]
    max_tool_calls: int
    max_elapsed_seconds: float
    max_consecutive_tool_errors: int
    max_failed_action_repeats: int

    def to_json(self) -> str:
        """Serialize metadata deterministically for run records."""
        payload = {
            "allowed_origins": list(self.allowed_origins),
            "commit_policy": self.commit_policy,
            "environment": self.environment,
            "limits": {
                "max_consecutive_tool_errors": self.max_consecutive_tool_errors,
                "max_elapsed_seconds": self.max_elapsed_seconds,
                "max_failed_action_repeats": self.max_failed_action_repeats,
                "max_tool_calls": self.max_tool_calls,
            },
            "schema_version": self.schema_version,
            "staging_auto_opt_in": self.staging_auto_opt_in,
        }
        return json.dumps(
            payload, ensure_ascii=True, separators=(",", ":"), sort_keys=True
        )


@dataclass(frozen=True, slots=True)
class EffectivePolicy:
    """Validated policy safe to pass to an adapter."""

    environment: Environment
    commit_policy: CommitPolicy
    staging_auto_opt_in: bool
    allowed_origins: tuple[Origin, ...]
    budgets: BudgetLimits

    def to_metadata(self) -> RunPolicyMetadata:
        """Create deeply immutable run metadata."""
        return RunPolicyMetadata(
            schema_version=1,
            environment=self.environment.value,
            commit_policy=self.commit_policy.value,
            staging_auto_opt_in=self.staging_auto_opt_in,
            allowed_origins=tuple(origin.serialized for origin in self.allowed_origins),
            max_tool_calls=self.budgets.max_tool_calls,
            max_elapsed_seconds=float(self.budgets.max_elapsed_seconds),
            max_consecutive_tool_errors=self.budgets.max_consecutive_tool_errors,
            max_failed_action_repeats=self.budgets.max_failed_action_repeats,
        )


_CONFIG_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "environment",
        "commit_policy",
        "staging_auto_opt_in",
        "allowed_origins",
        "budgets",
    }
)
_BUDGET_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "max_tool_calls",
        "max_elapsed_seconds",
        "max_consecutive_tool_errors",
        "max_failed_action_repeats",
    }
)


def _parse_environment(value: object) -> Environment:
    if isinstance(value, Environment):
        return value
    if not isinstance(value, str):
        raise PolicyConfigurationError(
            ConfigurationReasonCode.INVALID_FIELD_TYPE,
            "environment",
        )
    try:
        return Environment(value)
    except ValueError as error:
        raise PolicyConfigurationError(
            ConfigurationReasonCode.UNKNOWN_ENVIRONMENT,
            "environment",
        ) from error


def _parse_commit_policy(value: object) -> CommitPolicy:
    if isinstance(value, CommitPolicy):
        return value
    if not isinstance(value, str):
        raise PolicyConfigurationError(
            ConfigurationReasonCode.INVALID_FIELD_TYPE,
            "commit_policy",
        )
    try:
        return CommitPolicy(value)
    except ValueError as error:
        raise PolicyConfigurationError(
            ConfigurationReasonCode.UNKNOWN_COMMIT_POLICY,
            "commit_policy",
        ) from error


def _parse_allowed_origins(value: object) -> tuple[str, ...]:
    if (
        isinstance(value, (str, bytes))
        or not isinstance(value, Sequence)
        or not value
        or any(not isinstance(item, str) for item in value)
    ):
        raise PolicyConfigurationError(
            ConfigurationReasonCode.INVALID_FIELD_TYPE,
            "allowed_origins",
        )
    return tuple(value)


def _parse_budgets(value: object) -> BudgetLimits:
    if isinstance(value, BudgetLimits):
        return value
    if not isinstance(value, Mapping):
        raise PolicyConfigurationError(
            ConfigurationReasonCode.INVALID_FIELD_TYPE,
            "budgets",
        )
    unknown = set(value).difference(_BUDGET_FIELDS)
    if unknown:
        raise PolicyConfigurationError(
            ConfigurationReasonCode.UNKNOWN_FIELD,
            f"budgets.{min(unknown)}",
        )
    defaults = BudgetLimits()
    try:
        return BudgetLimits(
            max_tool_calls=cast(
                "int",
                value.get("max_tool_calls", defaults.max_tool_calls),
            ),
            max_elapsed_seconds=cast(
                "float",
                value.get(
                    "max_elapsed_seconds",
                    defaults.max_elapsed_seconds,
                ),
            ),
            max_consecutive_tool_errors=cast(
                "int",
                value.get(
                    "max_consecutive_tool_errors",
                    defaults.max_consecutive_tool_errors,
                ),
            ),
            max_failed_action_repeats=cast(
                "int",
                value.get(
                    "max_failed_action_repeats",
                    defaults.max_failed_action_repeats,
                ),
            ),
        )
    except (TypeError, ValueError) as error:
        raise PolicyConfigurationError(
            ConfigurationReasonCode.INVALID_BUDGETS,
            "budgets",
        ) from error


def runtime_configuration_from_mapping(
    values: Mapping[str, object],
) -> RuntimeConfiguration:
    """Parse a mapping without silently accepting unknown or mistyped fields."""
    unknown = set(values).difference(_CONFIG_FIELDS)
    if unknown:
        raise PolicyConfigurationError(
            ConfigurationReasonCode.UNKNOWN_FIELD,
            min(unknown),
        )
    if "environment" not in values:
        raise PolicyConfigurationError(
            ConfigurationReasonCode.MISSING_ENVIRONMENT,
            "environment",
        )
    if "allowed_origins" not in values:
        raise PolicyConfigurationError(
            ConfigurationReasonCode.MISSING_ALLOWED_ORIGINS,
            "allowed_origins",
        )

    environment = _parse_environment(values["environment"])
    commit_policy = (
        _parse_commit_policy(values["commit_policy"])
        if "commit_policy" in values
        else None
    )
    staging_auto_opt_in = values.get("staging_auto_opt_in", False)
    if not isinstance(staging_auto_opt_in, bool):
        raise PolicyConfigurationError(
            ConfigurationReasonCode.INVALID_FIELD_TYPE,
            "staging_auto_opt_in",
        )
    budgets = (
        _parse_budgets(values["budgets"]) if "budgets" in values else BudgetLimits()
    )
    return RuntimeConfiguration(
        environment=environment,
        allowed_origins=_parse_allowed_origins(values["allowed_origins"]),
        commit_policy=commit_policy,
        staging_auto_opt_in=staging_auto_opt_in,
        budgets=budgets,
    )


def _default_commit_policy(environment: Environment) -> CommitPolicy:
    if environment is Environment.BENCHMARK:
        return CommitPolicy.AUTO
    return CommitPolicy.REQUIRE_APPROVAL


def _coerce_runtime_configuration(
    configuration: RuntimeConfiguration | Mapping[str, object],
) -> RuntimeConfiguration:
    """Normalize both typed and mapping configuration boundaries."""
    if isinstance(configuration, Mapping):
        return runtime_configuration_from_mapping(configuration)
    if not configuration.allowed_origins:
        raise PolicyConfigurationError(
            ConfigurationReasonCode.MISSING_ALLOWED_ORIGINS,
            "allowed_origins",
        )
    commit_policy_value = configuration.commit_policy
    if not isinstance(configuration.staging_auto_opt_in, bool):
        raise PolicyConfigurationError(
            ConfigurationReasonCode.INVALID_FIELD_TYPE,
            "staging_auto_opt_in",
        )
    return RuntimeConfiguration(
        environment=_parse_environment(configuration.environment),
        allowed_origins=_parse_allowed_origins(configuration.allowed_origins),
        commit_policy=(
            None
            if commit_policy_value is None
            else _parse_commit_policy(commit_policy_value)
        ),
        staging_auto_opt_in=configuration.staging_auto_opt_in,
        budgets=_parse_budgets(configuration.budgets),
    )


def resolve_runtime_policy(
    configuration: RuntimeConfiguration | Mapping[str, object],
) -> EffectivePolicy:
    """Validate runtime configuration before any browser or model is started."""
    config = _coerce_runtime_configuration(configuration)
    commit_policy = config.commit_policy or _default_commit_policy(config.environment)

    if (
        config.environment is Environment.PRODUCTION
        and commit_policy is CommitPolicy.AUTO
    ):
        raise PolicyConfigurationError(
            ConfigurationReasonCode.PRODUCTION_AUTO_FORBIDDEN,
            "commit_policy",
        )
    if config.environment is Environment.STAGING and commit_policy is CommitPolicy.AUTO:
        if not config.staging_auto_opt_in:
            raise PolicyConfigurationError(
                ConfigurationReasonCode.STAGING_AUTO_OPT_IN_REQUIRED,
                "staging_auto_opt_in",
            )
    elif config.staging_auto_opt_in:
        raise PolicyConfigurationError(
            ConfigurationReasonCode.CONTRADICTORY_STAGING_AUTO_OPT_IN,
            "staging_auto_opt_in",
        )

    try:
        origins = tuple(
            sorted(
                {canonicalize_origin(value) for value in config.allowed_origins},
                key=str,
            )
        )
    except ValueError as error:
        raise PolicyConfigurationError(
            ConfigurationReasonCode.INVALID_ALLOWED_ORIGIN,
            "allowed_origins",
        ) from error
    if config.environment is Environment.BENCHMARK and any(
        not origin.is_localhost for origin in origins
    ):
        raise PolicyConfigurationError(
            ConfigurationReasonCode.BENCHMARK_ORIGIN_NOT_LOCAL,
            "allowed_origins",
        )

    return EffectivePolicy(
        environment=config.environment,
        commit_policy=commit_policy,
        staging_auto_opt_in=config.staging_auto_opt_in,
        allowed_origins=origins,
        budgets=config.budgets,
    )


@dataclass(frozen=True, slots=True)
class ApprovalRequest:
    """Adapter-neutral request for human authorization."""

    environment: Environment
    action_signature: str
    target_origin: Origin


@dataclass(frozen=True, slots=True)
class DenyDecision:
    """A policy denial with a stable machine-readable reason."""

    reason_code: PolicyReasonCode
    target_origin: Origin | None = None


@dataclass(frozen=True, slots=True)
class ApprovalDecision:
    """A mutation that may proceed only after explicit approval."""

    reason_code: PolicyReasonCode
    request: ApprovalRequest


@dataclass(frozen=True, slots=True)
class AutoDecision:
    """An action allowed without an approval round trip."""

    reason_code: PolicyReasonCode
    target_origin: Origin | None = None


type ActionDecision = DenyDecision | ApprovalDecision | AutoDecision


def _target_origin_decision(
    policy: EffectivePolicy,
    target_url: str,
) -> Origin | DenyDecision:
    try:
        target_origin = canonicalize_origin(target_url)
    except ValueError:
        return DenyDecision(PolicyReasonCode.INVALID_TARGET_URL)
    if target_origin not in policy.allowed_origins:
        return DenyDecision(
            PolicyReasonCode.ORIGIN_NOT_ALLOWED,
            target_origin=target_origin,
        )
    return target_origin


def decide_navigation(
    policy: EffectivePolicy,
    target_url: str,
    *,
    redirect_chain: Sequence[str] = (),
) -> AutoDecision | DenyDecision:
    """Allow navigation only when the initial URL and every redirect are allowed."""
    for candidate in (target_url, *redirect_chain):
        result = _target_origin_decision(policy, candidate)
        if isinstance(result, DenyDecision):
            return result
    return AutoDecision(
        PolicyReasonCode.NAVIGATION_ALLOWED,
        target_origin=cast("Origin", result),
    )


def decide_action(
    policy: EffectivePolicy,
    *,
    action_signature: str,
    mutation_capable: bool,
    target_url: str | None = None,
) -> ActionDecision:
    """Apply origin and mutation permissions before adapter dispatch."""
    if not action_signature.strip():
        raise PolicyInputError(PolicyInputReasonCode.EMPTY_ACTION_SIGNATURE)
    if not isinstance(mutation_capable, bool):
        raise PolicyInputError(PolicyInputReasonCode.INVALID_MUTATION_CAPABILITY)
    if target_url is not None:
        target_result = _target_origin_decision(policy, target_url)
        if isinstance(target_result, DenyDecision):
            return target_result
        target_origin = target_result
    elif mutation_capable:
        return DenyDecision(PolicyReasonCode.MUTATION_TARGET_REQUIRED)
    else:
        target_origin = None

    if not mutation_capable:
        return AutoDecision(
            PolicyReasonCode.NON_MUTATING_ACTION_ALLOWED,
            target_origin=target_origin,
        )
    target_origin = cast("Origin", target_origin)
    if policy.commit_policy is CommitPolicy.DENY:
        return DenyDecision(
            PolicyReasonCode.MUTATION_DENIED,
            target_origin=target_origin,
        )
    if policy.commit_policy is CommitPolicy.REQUIRE_APPROVAL:
        return ApprovalDecision(
            PolicyReasonCode.MUTATION_REQUIRES_APPROVAL,
            request=ApprovalRequest(
                environment=policy.environment,
                action_signature=action_signature,
                target_origin=target_origin,
            ),
        )
    return AutoDecision(
        PolicyReasonCode.AUTO_MUTATION_ALLOWED,
        target_origin=target_origin,
    )


def make_action_signature(
    action_name: str,
    arguments: Mapping[str, object],
) -> str:
    """Create a deterministic, value-hiding signature for loop detection."""
    normalized_name = action_name.strip().lower()
    if not normalized_name:
        raise PolicyInputError(PolicyInputReasonCode.EMPTY_ACTION_NAME)
    try:
        serialized = json.dumps(
            arguments,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )
    except (TypeError, ValueError) as error:
        raise PolicyInputError(
            PolicyInputReasonCode.NON_JSON_ACTION_ARGUMENTS
        ) from error
    digest = hashlib.sha256(f"{normalized_name}\0{serialized}".encode()).hexdigest()
    return f"{normalized_name}:{digest}"


@dataclass(frozen=True, slots=True)
class BudgetState:
    """Immutable counters used by budget and loop decisions."""

    tool_calls: int = 0
    elapsed_seconds: float = 0
    consecutive_tool_errors: int = 0
    failed_action_counts: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        """Reject impossible accounting states."""
        if (
            isinstance(self.tool_calls, bool)
            or not isinstance(self.tool_calls, int)
            or self.tool_calls < 0
            or isinstance(self.consecutive_tool_errors, bool)
            or not isinstance(self.consecutive_tool_errors, int)
            or self.consecutive_tool_errors < 0
            or isinstance(self.elapsed_seconds, bool)
            or not isinstance(self.elapsed_seconds, (int, float))
            or not math.isfinite(self.elapsed_seconds)
            or self.elapsed_seconds < 0
        ):
            raise PolicyInputError(PolicyInputReasonCode.INVALID_BUDGET_STATE)
        signatures = [signature for signature, _ in self.failed_action_counts]
        if (
            signatures != sorted(signatures)
            or len(signatures) != len(set(signatures))
            or any(
                not signature.strip()
                or isinstance(count, bool)
                or not isinstance(count, int)
                or count <= 0
                for signature, count in self.failed_action_counts
            )
        ):
            raise PolicyInputError(PolicyInputReasonCode.INVALID_BUDGET_STATE)

    def with_elapsed(self, elapsed_seconds: float) -> Self:
        """Return a copy updated with monotonic elapsed time."""
        if elapsed_seconds < self.elapsed_seconds:
            raise PolicyInputError(PolicyInputReasonCode.NON_MONOTONIC_TIME)
        return type(self)(
            tool_calls=self.tool_calls,
            elapsed_seconds=elapsed_seconds,
            consecutive_tool_errors=self.consecutive_tool_errors,
            failed_action_counts=self.failed_action_counts,
        )

    def record_tool_result(
        self,
        *,
        action_signature: str,
        tool_error: bool,
        action_failed: bool,
    ) -> Self:
        """Return counters after one attempted tool action."""
        if not action_signature.strip():
            raise PolicyInputError(PolicyInputReasonCode.EMPTY_ACTION_SIGNATURE)
        counts = dict(self.failed_action_counts)
        if action_failed:
            counts[action_signature] = counts.get(action_signature, 0) + 1
        else:
            counts.pop(action_signature, None)
        return type(self)(
            tool_calls=self.tool_calls + 1,
            elapsed_seconds=self.elapsed_seconds,
            consecutive_tool_errors=(
                self.consecutive_tool_errors + 1 if tool_error else 0
            ),
            failed_action_counts=tuple(sorted(counts.items())),
        )


def decide_budget(
    limits: BudgetLimits,
    state: BudgetState,
) -> AutoDecision | DenyDecision:
    """Decide whether another tool call may begin.

    A state exactly at a hard limit is exhausted.  This permits at most the
    declared number of completed calls while preventing the next dispatch.
    """
    if state.elapsed_seconds >= limits.max_elapsed_seconds:
        return DenyDecision(PolicyReasonCode.TIME_BUDGET_EXHAUSTED)
    if state.tool_calls >= limits.max_tool_calls:
        return DenyDecision(PolicyReasonCode.TOOL_CALL_BUDGET_EXHAUSTED)
    if state.consecutive_tool_errors >= limits.max_consecutive_tool_errors:
        return DenyDecision(PolicyReasonCode.CONSECUTIVE_TOOL_ERRORS_EXHAUSTED)
    if any(
        count >= limits.max_failed_action_repeats
        for _, count in state.failed_action_counts
    ):
        return DenyDecision(PolicyReasonCode.REPEATED_FAILED_ACTION_EXHAUSTED)
    return AutoDecision(PolicyReasonCode.BUDGET_AVAILABLE)


__all__ = [
    "ActionDecision",
    "ApprovalDecision",
    "ApprovalRequest",
    "AutoDecision",
    "BudgetLimits",
    "BudgetState",
    "CommitPolicy",
    "ConfigurationReasonCode",
    "DenyDecision",
    "EffectivePolicy",
    "Environment",
    "Origin",
    "PolicyConfigurationError",
    "PolicyInputError",
    "PolicyInputReasonCode",
    "PolicyReasonCode",
    "RunPolicyMetadata",
    "RuntimeConfiguration",
    "canonicalize_origin",
    "decide_action",
    "decide_budget",
    "decide_navigation",
    "make_action_signature",
    "resolve_runtime_policy",
    "runtime_configuration_from_mapping",
]
