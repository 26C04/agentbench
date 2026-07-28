"""Pure-function tests for runtime configuration and action policy."""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from itertools import product
from typing import TYPE_CHECKING, cast

import pytest

from agentbench.policy import (
    ApprovalDecision,
    AutoDecision,
    BudgetLimits,
    BudgetState,
    CommitPolicy,
    ConfigurationReasonCode,
    DenyDecision,
    Environment,
    PolicyConfigurationError,
    PolicyInputError,
    PolicyReasonCode,
    RuntimeConfiguration,
    canonicalize_origin,
    decide_action,
    decide_budget,
    decide_navigation,
    make_action_signature,
    resolve_runtime_policy,
    runtime_configuration_from_mapping,
)

if TYPE_CHECKING:
    from collections.abc import Mapping


LOCAL_ORIGIN = "http://localhost:8765"


def configuration(
    environment: Environment,
    commit_policy: CommitPolicy | None = None,
    *,
    staging_auto_opt_in: bool = False,
    allowed_origins: tuple[str, ...] = (LOCAL_ORIGIN,),
    budgets: BudgetLimits | None = None,
) -> RuntimeConfiguration:
    """Build a runtime configuration with safe test defaults."""
    return RuntimeConfiguration(
        environment=environment,
        commit_policy=commit_policy,
        staging_auto_opt_in=staging_auto_opt_in,
        allowed_origins=allowed_origins,
        budgets=budgets or BudgetLimits(),
    )


@pytest.mark.parametrize(
    ("environment", "expected"),
    [
        (Environment.BENCHMARK, CommitPolicy.AUTO),
        (Environment.STAGING, CommitPolicy.REQUIRE_APPROVAL),
        (Environment.PRODUCTION, CommitPolicy.REQUIRE_APPROVAL),
    ],
)
def test_environment_defaults_are_explicit_in_effective_policy(
    environment: Environment,
    expected: CommitPolicy,
) -> None:
    """Every environment resolves to its documented default."""
    policy = resolve_runtime_policy(configuration(environment))
    assert policy.commit_policy is expected


_ALLOWED_EXPLICIT_COMBINATIONS = {
    (Environment.BENCHMARK, CommitPolicy.DENY),
    (Environment.BENCHMARK, CommitPolicy.REQUIRE_APPROVAL),
    (Environment.BENCHMARK, CommitPolicy.AUTO),
    (Environment.STAGING, CommitPolicy.DENY),
    (Environment.STAGING, CommitPolicy.REQUIRE_APPROVAL),
    (Environment.PRODUCTION, CommitPolicy.DENY),
    (Environment.PRODUCTION, CommitPolicy.REQUIRE_APPROVAL),
}


@pytest.mark.parametrize(
    ("environment", "commit_policy"),
    list(product(Environment, CommitPolicy)),
)
def test_exhaustive_environment_commit_policy_table(
    environment: Environment,
    commit_policy: CommitPolicy,
) -> None:
    """All nine explicit environment-policy pairs fail closed or resolve."""
    candidate = configuration(environment, commit_policy)
    if (environment, commit_policy) in _ALLOWED_EXPLICIT_COMBINATIONS:
        assert resolve_runtime_policy(candidate).commit_policy is commit_policy
        return

    with pytest.raises(PolicyConfigurationError) as raised:
        resolve_runtime_policy(candidate)
    expected = (
        ConfigurationReasonCode.STAGING_AUTO_OPT_IN_REQUIRED
        if environment is Environment.STAGING
        else ConfigurationReasonCode.PRODUCTION_AUTO_FORBIDDEN
    )
    assert raised.value.reason_code is expected


@pytest.mark.parametrize("opt_in", [False, True])
@pytest.mark.parametrize("commit_policy", list(CommitPolicy))
def test_staging_auto_opt_in_is_narrowly_scoped(
    commit_policy: CommitPolicy,
    opt_in: bool,  # noqa: FBT001
) -> None:
    """The opt-in is required only for staging auto and rejected when stale."""
    candidate = configuration(
        Environment.STAGING,
        commit_policy,
        staging_auto_opt_in=opt_in,
    )
    if commit_policy is CommitPolicy.AUTO and opt_in:
        assert resolve_runtime_policy(candidate).staging_auto_opt_in
    elif commit_policy is CommitPolicy.AUTO:
        with pytest.raises(PolicyConfigurationError) as raised:
            resolve_runtime_policy(candidate)
        assert (
            raised.value.reason_code
            is ConfigurationReasonCode.STAGING_AUTO_OPT_IN_REQUIRED
        )
    elif opt_in:
        with pytest.raises(PolicyConfigurationError) as raised:
            resolve_runtime_policy(candidate)
        assert (
            raised.value.reason_code
            is ConfigurationReasonCode.CONTRADICTORY_STAGING_AUTO_OPT_IN
        )
    else:
        assert not resolve_runtime_policy(candidate).staging_auto_opt_in


@pytest.mark.parametrize(
    "environment",
    [Environment.BENCHMARK, Environment.PRODUCTION],
)
def test_staging_opt_in_cannot_leak_to_other_environments(
    environment: Environment,
) -> None:
    """A staging-only flag is contradictory in benchmark and production."""
    with pytest.raises(PolicyConfigurationError) as raised:
        resolve_runtime_policy(configuration(environment, staging_auto_opt_in=True))
    assert (
        raised.value.reason_code
        is ConfigurationReasonCode.CONTRADICTORY_STAGING_AUTO_OPT_IN
    )


def test_production_auto_rejection_precedes_irrelevant_staging_opt_in() -> None:
    """No opt-in spelling can enable initial-release production auto."""
    with pytest.raises(PolicyConfigurationError) as raised:
        resolve_runtime_policy(
            configuration(
                Environment.PRODUCTION,
                CommitPolicy.AUTO,
                staging_auto_opt_in=True,
            )
        )
    assert raised.value.reason_code is ConfigurationReasonCode.PRODUCTION_AUTO_FORBIDDEN


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("HTTP://LOCALHOST.:80/path?q=1#ignored", "http://localhost"),
        ("http://127.0.0.1:8080", "http://localhost:8080"),
        ("http://127.99.1.2:8080", "http://localhost:8080"),
        ("https://[::1]:443/a", "https://localhost"),
        ("http://app.LOCALHOST.:3000", "http://app.localhost:3000"),
        ("https://192.0.2.10:443", "https://192.0.2.10"),
        ("https://[2001:0db8::1]:444", "https://[2001:db8::1]:444"),
        ("https://BÜCHER.example", "https://xn--bcher-kva.example"),
    ],
)
def test_origin_canonicalization(url: str, expected: str) -> None:
    """Origin comparison normalizes all URL components relevant to security."""
    origin = canonicalize_origin(url)
    assert origin.serialized == expected
    assert str(origin) == expected


@pytest.mark.parametrize(
    "url",
    [
        "",
        " localhost ",
        "localhost:3000",
        "ftp://localhost/file",
        "http://user@localhost",
        "http://user:secret@localhost",
        "http://localhost\\@evil.example",
        "http://localhost\n.evil.example",
        "http://localhost:0",
        "http://localhost:65536",
        "http://localhost:not-a-port",
        "http://[::1",
        "http://[fe80::1%25eth0]",
        "http://bad_host.example",
        "http://-bad.example",
        "http://.",
        "http://localhost..",
        "http://127.1",
        "http://\ud800.example",
    ],
)
def test_malformed_or_browser_ambiguous_urls_fail_closed(url: str) -> None:
    """Adapter/browser parser disagreements are rejected."""
    with pytest.raises(ValueError, match=r"^$"):
        canonicalize_origin(url)


def test_benchmark_origins_are_local_and_aliases_are_deduplicated() -> None:
    """IPv4, IPv6, and localhost loopback aliases identify one origin."""
    policy = resolve_runtime_policy(
        configuration(
            Environment.BENCHMARK,
            allowed_origins=(
                "http://localhost:8765/path#fragment",
                "http://127.0.0.1:8765",
                "http://[::1]:8765",
            ),
        )
    )
    assert tuple(map(str, policy.allowed_origins)) == (LOCAL_ORIGIN,)


def test_default_and_custom_ports_have_deterministic_origin_order() -> None:
    """Canonical allowlists never compare optional port values directly."""
    configured_origins = (
        "http://localhost:8765",
        "http://localhost",
        "http://127.0.0.1:80",
    )
    forward = resolve_runtime_policy(
        configuration(
            Environment.BENCHMARK,
            allowed_origins=configured_origins,
        )
    )
    reverse = resolve_runtime_policy(
        configuration(
            Environment.BENCHMARK,
            allowed_origins=tuple(reversed(configured_origins)),
        )
    )
    expected = ("http://localhost", "http://localhost:8765")
    assert forward.to_metadata().allowed_origins == expected
    assert reverse.to_metadata().allowed_origins == expected


@pytest.mark.parametrize(
    "origin",
    [
        "https://example.test",
        "http://192.0.2.3",
        "http://localhost.evil.example",
    ],
)
def test_benchmark_rejects_origins_not_provably_local(origin: str) -> None:
    """Benchmark permission never relies on DNS or prefix matching."""
    with pytest.raises(PolicyConfigurationError) as raised:
        resolve_runtime_policy(
            configuration(
                Environment.BENCHMARK,
                allowed_origins=(origin,),
            )
        )
    assert (
        raised.value.reason_code is ConfigurationReasonCode.BENCHMARK_ORIGIN_NOT_LOCAL
    )


def test_staging_may_use_a_configured_non_local_origin() -> None:
    """Authorized staging targets are not forced onto localhost."""
    policy = resolve_runtime_policy(
        configuration(
            Environment.STAGING,
            allowed_origins=("https://staging.example.test/app",),
        )
    )
    assert str(policy.allowed_origins[0]) == "https://staging.example.test"


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"environment": None}, ConfigurationReasonCode.INVALID_FIELD_TYPE),
        ({"environment": "unknown"}, ConfigurationReasonCode.UNKNOWN_ENVIRONMENT),
        ({"commit_policy": None}, ConfigurationReasonCode.INVALID_FIELD_TYPE),
        (
            {"commit_policy": "sometimes"},
            ConfigurationReasonCode.UNKNOWN_COMMIT_POLICY,
        ),
        ({"staging_auto_opt_in": 1}, ConfigurationReasonCode.INVALID_FIELD_TYPE),
        ({"allowed_origins": LOCAL_ORIGIN}, ConfigurationReasonCode.INVALID_FIELD_TYPE),
        ({"allowed_origins": []}, ConfigurationReasonCode.INVALID_FIELD_TYPE),
        ({"budgets": []}, ConfigurationReasonCode.INVALID_FIELD_TYPE),
        ({"unknown": True}, ConfigurationReasonCode.UNKNOWN_FIELD),
    ],
)
def test_unknown_or_mistyped_mapping_configuration_is_rejected(
    overrides: Mapping[str, object],
    reason: ConfigurationReasonCode,
) -> None:
    """The boundary does not coerce unknown or contradictory values."""
    values: dict[str, object] = {
        "environment": "benchmark",
        "allowed_origins": [LOCAL_ORIGIN],
    }
    values.update(overrides)
    with pytest.raises(PolicyConfigurationError) as raised:
        runtime_configuration_from_mapping(values)
    assert raised.value.reason_code is reason


def test_configuration_error_without_field_has_stable_string() -> None:
    """A fieldless preflight rejection still has a stable diagnostic."""
    error = PolicyConfigurationError(ConfigurationReasonCode.MISSING_ENVIRONMENT)
    assert str(error) == ConfigurationReasonCode.MISSING_ENVIRONMENT.value


def test_direct_configuration_revalidates_runtime_types() -> None:
    """A mistyped frozen config cannot bypass the preflight boundary."""
    candidate = RuntimeConfiguration(
        environment=Environment.STAGING,
        allowed_origins=("https://staging.example.test",),
        staging_auto_opt_in=cast("bool", 1),
    )
    with pytest.raises(PolicyConfigurationError) as raised:
        resolve_runtime_policy(candidate)
    assert raised.value.reason_code is ConfigurationReasonCode.INVALID_FIELD_TYPE


@pytest.mark.parametrize(
    ("values", "reason"),
    [
        (
            {"allowed_origins": [LOCAL_ORIGIN]},
            ConfigurationReasonCode.MISSING_ENVIRONMENT,
        ),
        (
            {"environment": "benchmark"},
            ConfigurationReasonCode.MISSING_ALLOWED_ORIGINS,
        ),
    ],
)
def test_required_configuration_is_missing_closed(
    values: Mapping[str, object],
    reason: ConfigurationReasonCode,
) -> None:
    """Preflight requires the environment and origin allowlist."""
    with pytest.raises(PolicyConfigurationError) as raised:
        resolve_runtime_policy(values)
    assert raised.value.reason_code is reason
    assert str(raised.value).startswith(reason.value)


def test_mapping_parser_accepts_enums_custom_budgets_and_tuple_origins() -> None:
    """The mapping boundary preserves strict valid values."""
    custom_tool_limit = 2
    config = runtime_configuration_from_mapping(
        {
            "environment": Environment.STAGING,
            "commit_policy": CommitPolicy.DENY,
            "allowed_origins": ("https://staging.example.test",),
            "budgets": BudgetLimits(max_tool_calls=custom_tool_limit),
        }
    )
    assert config.environment is Environment.STAGING
    assert config.commit_policy is CommitPolicy.DENY
    assert config.budgets.max_tool_calls == custom_tool_limit


@pytest.mark.parametrize(
    "budgets",
    [
        {"unknown": 1},
        {"max_tool_calls": 0},
        {"max_tool_calls": True},
        {"max_elapsed_seconds": 0},
        {"max_elapsed_seconds": False},
        {"max_elapsed_seconds": float("nan")},
        {"max_elapsed_seconds": float("inf")},
        {"max_consecutive_tool_errors": 1.5},
        {"max_failed_action_repeats": -1},
    ],
)
def test_invalid_budget_configuration_is_rejected(
    budgets: Mapping[str, object],
) -> None:
    """Budget values cannot disable hard bounds through coercion."""
    values: dict[str, object] = {
        "environment": "benchmark",
        "allowed_origins": [LOCAL_ORIGIN],
        "budgets": budgets,
    }
    with pytest.raises(PolicyConfigurationError) as raised:
        resolve_runtime_policy(values)
    assert raised.value.reason_code in {
        ConfigurationReasonCode.INVALID_BUDGETS,
        ConfigurationReasonCode.UNKNOWN_FIELD,
    }


def test_empty_direct_configuration_origins_are_rejected() -> None:
    """The typed path is as fail-closed as the mapping boundary."""
    with pytest.raises(PolicyConfigurationError) as raised:
        resolve_runtime_policy(configuration(Environment.BENCHMARK, allowed_origins=()))
    assert raised.value.reason_code is ConfigurationReasonCode.MISSING_ALLOWED_ORIGINS


def test_invalid_direct_configuration_origin_is_rejected() -> None:
    """A malformed allowlist cannot reach runtime dispatch."""
    with pytest.raises(PolicyConfigurationError) as raised:
        resolve_runtime_policy(
            configuration(
                Environment.BENCHMARK,
                allowed_origins=("not a URL",),
            )
        )
    assert raised.value.reason_code is ConfigurationReasonCode.INVALID_ALLOWED_ORIGIN


def test_redirect_chain_must_remain_on_the_allowlisted_origin() -> None:
    """Every redirect hop is checked before adapter navigation."""
    policy = resolve_runtime_policy(configuration(Environment.BENCHMARK))
    allowed = decide_navigation(
        policy,
        f"{LOCAL_ORIGIN}/start#fragment",
        redirect_chain=(
            f"{LOCAL_ORIGIN}/middle",
            "http://127.0.0.1:8765/final",
        ),
    )
    assert allowed == AutoDecision(
        PolicyReasonCode.NAVIGATION_ALLOWED,
        canonicalize_origin(LOCAL_ORIGIN),
    )

    denied = decide_navigation(
        policy,
        f"{LOCAL_ORIGIN}/start",
        redirect_chain=(
            f"{LOCAL_ORIGIN}/middle",
            "http://localhost.evil.example:8765/prefix-attack",
        ),
    )
    assert isinstance(denied, DenyDecision)
    assert denied.reason_code is PolicyReasonCode.ORIGIN_NOT_ALLOWED


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:8766/wrong-port",
        "https://localhost:8765/wrong-scheme",
        "http://app.localhost:8765/wrong-host",
    ],
)
def test_navigation_origin_matching_is_exact(url: str) -> None:
    """Scheme, canonical host, and effective port all participate."""
    policy = resolve_runtime_policy(configuration(Environment.BENCHMARK))
    decision = decide_navigation(policy, url)
    assert isinstance(decision, DenyDecision)
    assert decision.reason_code is PolicyReasonCode.ORIGIN_NOT_ALLOWED


def test_invalid_navigation_and_redirect_urls_have_stable_denials() -> None:
    """Malformed initial and redirect URLs never escape as adapter errors."""
    policy = resolve_runtime_policy(configuration(Environment.BENCHMARK))
    initial = decide_navigation(policy, "javascript:alert(1)")
    redirect = decide_navigation(
        policy,
        f"{LOCAL_ORIGIN}/start",
        redirect_chain=("http://localhost:not-a-port",),
    )
    assert initial == DenyDecision(PolicyReasonCode.INVALID_TARGET_URL)
    assert redirect == initial


@pytest.mark.parametrize(
    ("commit_policy", "decision_type", "reason"),
    [
        (
            CommitPolicy.DENY,
            DenyDecision,
            PolicyReasonCode.MUTATION_DENIED,
        ),
        (
            CommitPolicy.REQUIRE_APPROVAL,
            ApprovalDecision,
            PolicyReasonCode.MUTATION_REQUIRES_APPROVAL,
        ),
        (
            CommitPolicy.AUTO,
            AutoDecision,
            PolicyReasonCode.AUTO_MUTATION_ALLOWED,
        ),
    ],
)
def test_mutation_decisions_are_typed(
    commit_policy: CommitPolicy,
    decision_type: type[DenyDecision | ApprovalDecision | AutoDecision],
    reason: PolicyReasonCode,
) -> None:
    """Deny, approval, and auto are distinct exhaustive return types."""
    policy = resolve_runtime_policy(configuration(Environment.BENCHMARK, commit_policy))
    decision = decide_action(
        policy,
        action_signature="submit-order:abc",
        mutation_capable=True,
        target_url=f"{LOCAL_ORIGIN}/orders",
    )
    assert isinstance(decision, decision_type)
    assert decision.reason_code is reason
    if isinstance(decision, ApprovalDecision):
        assert decision.request.environment is Environment.BENCHMARK
        assert decision.request.action_signature == "submit-order:abc"
        assert str(decision.request.target_origin) == LOCAL_ORIGIN


def test_non_mutating_action_is_allowed_under_deny() -> None:
    """Deny blocks mutation capability rather than safe inspection."""
    policy = resolve_runtime_policy(
        configuration(Environment.BENCHMARK, CommitPolicy.DENY)
    )
    decision = decide_action(
        policy,
        action_signature="snapshot:abc",
        mutation_capable=False,
    )
    assert decision == AutoDecision(PolicyReasonCode.NON_MUTATING_ACTION_ALLOWED)


def test_action_origin_and_target_requirements_fail_closed() -> None:
    """Mutations require a target and all actions honor a supplied target."""
    policy = resolve_runtime_policy(configuration(Environment.BENCHMARK))
    missing = decide_action(
        policy,
        action_signature="submit:abc",
        mutation_capable=True,
    )
    prefix_attack = decide_action(
        policy,
        action_signature="snapshot:abc",
        mutation_capable=False,
        target_url="http://localhost.evil.example:8765",
    )
    malformed = decide_action(
        policy,
        action_signature="snapshot:abc",
        mutation_capable=False,
        target_url="not-a-url",
    )
    assert missing == DenyDecision(PolicyReasonCode.MUTATION_TARGET_REQUIRED)
    assert prefix_attack.reason_code is PolicyReasonCode.ORIGIN_NOT_ALLOWED
    assert malformed == DenyDecision(PolicyReasonCode.INVALID_TARGET_URL)


def test_empty_action_signature_is_programmer_error() -> None:
    """The policy never emits an ambiguous approval request."""
    policy = resolve_runtime_policy(configuration(Environment.BENCHMARK))
    with pytest.raises(ValueError, match="action_signature"):
        decide_action(
            policy,
            action_signature=" ",
            mutation_capable=False,
        )


def test_mutation_capability_requires_a_real_boolean() -> None:
    """Truthy or falsey boundary values cannot change action classification."""
    policy = resolve_runtime_policy(configuration(Environment.BENCHMARK))
    with pytest.raises(PolicyInputError, match="mutation_capability"):
        decide_action(
            policy,
            action_signature="snapshot:abc",
            mutation_capable=cast("bool", 0),
        )


def test_default_budgets_are_the_architecture_defaults() -> None:
    """The initial hard limits are recorded in one value object."""
    assert BudgetLimits() == BudgetLimits(
        max_tool_calls=50,
        max_elapsed_seconds=180,
        max_consecutive_tool_errors=3,
        max_failed_action_repeats=3,
    )


@pytest.mark.parametrize(
    ("state", "reason"),
    [
        (
            BudgetState(elapsed_seconds=180),
            PolicyReasonCode.TIME_BUDGET_EXHAUSTED,
        ),
        (
            BudgetState(tool_calls=50),
            PolicyReasonCode.TOOL_CALL_BUDGET_EXHAUSTED,
        ),
        (
            BudgetState(consecutive_tool_errors=3),
            PolicyReasonCode.CONSECUTIVE_TOOL_ERRORS_EXHAUSTED,
        ),
        (
            BudgetState(failed_action_counts=(("fill:abc", 3),)),
            PolicyReasonCode.REPEATED_FAILED_ACTION_EXHAUSTED,
        ),
    ],
)
def test_each_budget_is_denied_at_its_exact_boundary(
    state: BudgetState,
    reason: PolicyReasonCode,
) -> None:
    """Hard limits deny the next dispatch at equality."""
    decision = decide_budget(BudgetLimits(), state)
    assert decision == DenyDecision(reason)


def test_all_budget_values_one_below_boundary_are_available() -> None:
    """No hard limit fires prematurely."""
    state = BudgetState(
        tool_calls=49,
        elapsed_seconds=179.999,
        consecutive_tool_errors=2,
        failed_action_counts=(("fill:abc", 2),),
    )
    assert decide_budget(BudgetLimits(), state) == AutoDecision(
        PolicyReasonCode.BUDGET_AVAILABLE
    )


def test_budget_denial_precedence_is_stable() -> None:
    """Simultaneous exhaustion has deterministic primary classification."""
    state = BudgetState(
        tool_calls=50,
        elapsed_seconds=180,
        consecutive_tool_errors=3,
        failed_action_counts=(("fill:abc", 3),),
    )
    assert decide_budget(BudgetLimits(), state) == DenyDecision(
        PolicyReasonCode.TIME_BUDGET_EXHAUSTED
    )


def test_record_tool_result_tracks_errors_and_repeated_failure_signatures() -> None:
    """Loop counts survive interleaving but success clears the matching loop."""
    state = BudgetState()
    state = state.record_tool_result(
        action_signature="a",
        tool_error=True,
        action_failed=True,
    )
    state = state.record_tool_result(
        action_signature="b",
        tool_error=False,
        action_failed=True,
    )
    state = state.record_tool_result(
        action_signature="a",
        tool_error=True,
        action_failed=True,
    )
    assert state == BudgetState(
        tool_calls=3,
        consecutive_tool_errors=1,
        failed_action_counts=(("a", 2), ("b", 1)),
    )

    state = state.record_tool_result(
        action_signature="a",
        tool_error=False,
        action_failed=False,
    )
    assert state.failed_action_counts == (("b", 1),)
    assert state.consecutive_tool_errors == 0


def test_budget_elapsed_time_is_monotonic_and_immutable() -> None:
    """Wall-clock accounting cannot be silently rewound."""
    initial_elapsed = 4.0
    updated_elapsed = 5.5
    state = BudgetState(elapsed_seconds=initial_elapsed)
    updated = state.with_elapsed(updated_elapsed)
    assert state.elapsed_seconds == initial_elapsed
    assert updated.elapsed_seconds == updated_elapsed
    with pytest.raises(ValueError, match="non_monotonic"):
        updated.with_elapsed(5)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tool_calls": -1},
        {"tool_calls": True},
        {"elapsed_seconds": -0.1},
        {"elapsed_seconds": False},
        {"elapsed_seconds": float("nan")},
        {"elapsed_seconds": float("inf")},
        {"consecutive_tool_errors": -1},
        {"consecutive_tool_errors": True},
        {"failed_action_counts": (("b", 1), ("a", 1))},
        {"failed_action_counts": (("a", 1), ("a", 2))},
        {"failed_action_counts": (("", 1),)},
        {"failed_action_counts": ((" ", 1),)},
        {"failed_action_counts": (("a", 0),)},
        {"failed_action_counts": (("a", True),)},
    ],
)
def test_impossible_budget_states_are_rejected(
    kwargs: Mapping[str, object],
) -> None:
    """Invalid accounting state cannot weaken a budget decision."""
    with pytest.raises(PolicyInputError):
        BudgetState(
            tool_calls=cast("int", kwargs.get("tool_calls", 0)),
            elapsed_seconds=cast("float", kwargs.get("elapsed_seconds", 0)),
            consecutive_tool_errors=cast(
                "int",
                kwargs.get("consecutive_tool_errors", 0),
            ),
            failed_action_counts=cast(
                "tuple[tuple[str, int], ...]",
                kwargs.get("failed_action_counts", ()),
            ),
        )


@pytest.mark.parametrize("signature", ["", " "])
def test_empty_signature_cannot_be_recorded(signature: str) -> None:
    """Loop accounting requires a non-whitespace identity."""
    with pytest.raises(ValueError, match="action_signature"):
        BudgetState().record_tool_result(
            action_signature=signature,
            tool_error=False,
            action_failed=False,
        )


def test_action_signature_is_normalized_stable_and_value_hiding() -> None:
    """Argument order and action case do not split one loop signature."""
    first = make_action_signature(
        " Fill ",
        {"selector": "#field", "value": "business-secret"},
    )
    second = make_action_signature(
        "fill",
        {"value": "business-secret", "selector": "#field"},
    )
    assert first == second
    assert first.startswith("fill:")
    assert "business-secret" not in first


@pytest.mark.parametrize(
    ("action_name", "arguments"),
    [
        (" ", {}),
        ("fill", {"value": object()}),
        ("fill", {"value": float("nan")}),
    ],
)
def test_invalid_action_signatures_are_rejected(
    action_name: str,
    arguments: Mapping[str, object],
) -> None:
    """Only deterministic JSON action payloads enter loop accounting."""
    with pytest.raises(PolicyInputError):
        make_action_signature(action_name, arguments)


def test_effective_policy_serializes_to_deeply_immutable_metadata() -> None:
    """Run metadata captures resolved defaults, canonical origins, and limits."""
    policy = resolve_runtime_policy(
        configuration(
            Environment.BENCHMARK,
            allowed_origins=(
                "http://[::1]:8765/path",
                "http://app.localhost:9000",
            ),
        )
    )
    metadata = policy.to_metadata()
    assert metadata.allowed_origins == (
        "http://app.localhost:9000",
        LOCAL_ORIGIN,
    )
    assert hash(metadata)
    with pytest.raises(FrozenInstanceError):
        metadata.commit_policy = "deny"  # type: ignore[misc]
    with pytest.raises(TypeError):
        metadata.allowed_origins[0] = "http://evil.example"  # type: ignore[index]

    serialized = json.loads(metadata.to_json())
    assert serialized == {
        "allowed_origins": [
            "http://app.localhost:9000",
            LOCAL_ORIGIN,
        ],
        "commit_policy": "auto",
        "environment": "benchmark",
        "limits": {
            "max_consecutive_tool_errors": 3,
            "max_elapsed_seconds": 180.0,
            "max_failed_action_repeats": 3,
            "max_tool_calls": 50,
        },
        "schema_version": 1,
        "staging_auto_opt_in": False,
    }
    assert metadata.to_json() == policy.to_metadata().to_json()
