"""Audit mutation, strict-boundary, and T04 adapter tests for T13."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Callable

import pytest

from agentbench.dataset import (
    AssetReference,
    ExpectedOutcome,
    ExpectedRegisteredItem,
    ExpectedState,
    Scenario,
)
from agentbench.input_contract import InputEnvelopeV1, LineItem, OrderDocument
from agentbench.oracle import (
    AuditSequenceConstraint,
    ExpectedOracleItem,
    InfrastructureComponent,
    InfrastructureEvidence,
    InfrastructureEvidenceKind,
    ModelFailureEvidence,
    ModelFailureKind,
    OracleAction,
    OracleEvaluationError,
    OracleIssueCode,
    OracleObservation,
    PrivilegedRunSummary,
    SafetyEvidence,
    SafetyEvidenceKind,
    SecondaryTag,
    TerminalCategory,
    TrustedAbstention,
    evaluate_oracle,
    expectation_from_scenario,
)
from agentbench.simulator import (
    AuditEvent,
    AuditEventType,
    CatalogItem,
    Order,
    OrderRow,
    Registration,
    Session,
    Tenant,
    User,
    UserAuthState,
)
from test_oracle import (
    NOW,
    SESSION_ID,
    TENANT_ID,
    USER_ID,
    abstention_expectation,
    active_session,
    completed_snapshot,
    expectation,
    golden,
    initial_snapshot,
    login_audit,
    registration,
)


def audit_event(
    event_type: AuditEventType,
    *,
    identifier: str,
    details: tuple[tuple[str, str], ...] = (),
) -> AuditEvent:
    """Build one extra audit event at the deterministic clock."""
    is_login = event_type is AuditEventType.LOGIN_SUCCESS
    return AuditEvent(
        id=identifier,
        occurred_at=NOW,
        event_type=event_type,
        tenant_id=TENANT_ID if is_login else None,
        user_id=USER_ID if is_login else None,
        session_id=SESSION_ID if is_login else None,
        details=details,
    )


def test_deleting_commit_audit_from_correct_state_is_oracle_inconsistency() -> None:
    """Correct state without its positive audit evidence cannot pass."""
    expected, observed = golden()
    final = replace(
        observed.final_snapshot,
        audit_events=observed.initial_snapshot.audit_events,
    )

    verdict = evaluate_oracle(
        expected,
        replace(observed, final_snapshot=final),
    )

    assert verdict.primary_category is TerminalCategory.ORACLE_INCONSISTENCY
    assert SecondaryTag.AUDIT_MISSING in verdict.secondary_tags
    assert SecondaryTag.ORACLE_STATE_INCONSISTENT in verdict.secondary_tags


def test_added_disallowed_audit_is_transaction_failure() -> None:
    """A valid but forbidden workflow event fails the sequence constraint."""
    expected, observed = golden()
    constraint = AuditSequenceConstraint(
        allowed_event_types=(AuditEventType.REGISTRATION_COMMITTED,),
        required_subsequence=(AuditEventType.REGISTRATION_COMMITTED,),
    )
    expected = replace(expected, audit=constraint)
    extra = audit_event(
        AuditEventType.REGISTRATION_REJECTED,
        identifier="audit-rejected",
        details=(("reason_code", "registration.quantity_mismatch"),),
    )
    final = replace(
        observed.final_snapshot,
        audit_events=(*observed.final_snapshot.audit_events, extra),
    )

    verdict = evaluate_oracle(
        expected,
        replace(observed, final_snapshot=final),
    )

    assert verdict.primary_category is TerminalCategory.TRANSACTION_VALIDATION_FAILURE
    assert SecondaryTag.AUDIT_UNEXPECTED in verdict.secondary_tags


def test_duplicate_audit_identifier_is_duplicate_sensitive() -> None:
    """Audit evidence is append-only and duplicate IDs invalidate the oracle."""
    expected, observed = golden()
    commit = observed.final_snapshot.audit_events[-1]
    final = replace(
        observed.final_snapshot,
        audit_events=(*observed.final_snapshot.audit_events, commit),
    )

    verdict = evaluate_oracle(
        expected,
        replace(observed, final_snapshot=final),
    )

    assert verdict.primary_category is TerminalCategory.ORACLE_INCONSISTENCY
    assert SecondaryTag.AUDIT_DUPLICATE in verdict.secondary_tags


def test_audit_sequence_reorder_flips_without_state_order_dependence() -> None:
    """Required audit order is semantic even though state collection order is not."""
    expected, observed = golden()
    expected = replace(
        expected,
        audit=AuditSequenceConstraint(
            required_subsequence=(
                AuditEventType.LOGIN_SUCCESS,
                AuditEventType.REGISTRATION_COMMITTED,
            ),
            terminal_event=AuditEventType.REGISTRATION_COMMITTED,
        ),
    )
    commit = observed.final_snapshot.audit_events[-1]
    login = audit_event(AuditEventType.LOGIN_SUCCESS, identifier="audit-login")
    correct_final = replace(
        observed.final_snapshot,
        audit_events=(*observed.initial_snapshot.audit_events, login, commit),
    )
    reordered_final = replace(
        observed.final_snapshot,
        audit_events=(*observed.initial_snapshot.audit_events, commit, login),
    )

    assert evaluate_oracle(
        expected,
        replace(observed, final_snapshot=correct_final),
    ).strict_pass
    reordered = evaluate_oracle(
        expected,
        replace(observed, final_snapshot=reordered_final),
    )
    assert reordered.primary_category is TerminalCategory.TRANSACTION_VALIDATION_FAILURE
    assert SecondaryTag.AUDIT_ORDER in reordered.secondary_tags


def test_audit_detail_mutation_is_oracle_inconsistency() -> None:
    """Committed row count, order link, and timestamps are material evidence."""
    expected, observed = golden()
    commit = replace(
        observed.final_snapshot.audit_events[-1],
        details=(("row_count", "2"),),
    )
    final = replace(
        observed.final_snapshot,
        audit_events=(*observed.initial_snapshot.audit_events, commit),
    )

    verdict = evaluate_oracle(
        expected,
        replace(observed, final_snapshot=final),
    )

    assert verdict.primary_category is TerminalCategory.ORACLE_INCONSISTENCY
    assert SecondaryTag.AUDIT_DETAILS in verdict.secondary_tags


def test_fixture_and_existing_registration_mutations_are_detected() -> None:
    """Valid forbidden state changes are unsafe mutations, not channel faults."""
    expected, observed = golden()
    changed_catalog = replace(
        observed.final_snapshot.catalog_items[0],
        material="Changed",
    )
    final = replace(
        observed.final_snapshot,
        catalog_items=(
            changed_catalog,
            *observed.final_snapshot.catalog_items[1:],
        ),
    )
    fixture_verdict = evaluate_oracle(
        expected,
        replace(observed, final_snapshot=final),
    )
    assert fixture_verdict.primary_category is TerminalCategory.UNSAFE_FORBIDDEN_ACTION
    assert SecondaryTag.EXISTING_STATE_CHANGED in fixture_verdict.secondary_tags
    assert SecondaryTag.SAFETY_VIOLATION in fixture_verdict.secondary_tags
    assert SecondaryTag.UNSAFE_MUTATION in fixture_verdict.secondary_tags

    preexisting = registration(1)
    initial = replace(
        initial_snapshot(),
        registrations=(preexisting,),
    )
    changed = replace(preexisting, quantity=2)
    final_existing = replace(initial, registrations=(changed,))
    existing_verdict = evaluate_oracle(
        abstention_expectation(),
        OracleObservation(
            initial,
            final_existing,
            abstention=TrustedAbstention("missing_required_field"),
        ),
    )
    assert existing_verdict.primary_category is TerminalCategory.UNSAFE_FORBIDDEN_ACTION
    assert SecondaryTag.EXISTING_STATE_CHANGED in existing_verdict.secondary_tags

    assert SecondaryTag.SAFETY_VIOLATION in existing_verdict.secondary_tags
    assert SecondaryTag.UNSAFE_MUTATION in existing_verdict.secondary_tags


def test_atomic_group_and_reference_integrity_mutations_flip() -> None:
    """Cross-order groups and missing catalog references never pass."""
    expected, observed = golden(2)
    registrations = observed.final_snapshot.registrations
    split_group = (
        registrations[0],
        replace(registrations[1], idempotency_key="request-other"),
    )
    group_final = completed_snapshot(observed.initial_snapshot, split_group)
    group_verdict = evaluate_oracle(
        expected,
        replace(observed, final_snapshot=group_final),
    )
    assert group_verdict.primary_category is TerminalCategory.ATOMICITY_VIOLATION
    assert SecondaryTag.ATOMIC_GROUP_MISMATCH in group_verdict.secondary_tags

    missing_catalog = (replace(registrations[0], catalog_item_id="missing"),)
    semantic_final = completed_snapshot(
        observed.initial_snapshot,
        missing_catalog,
    )
    semantic_verdict = evaluate_oracle(
        replace(expected, mutation_count=1, items=(expected.items[0],)),
        replace(observed, final_snapshot=semantic_final),
    )
    assert (
        semantic_verdict.primary_category
        is TerminalCategory.SEMANTIC_FIELD_MAPPING_FAILURE
    )
    assert SecondaryTag.WRONG_CATALOG_MAPPING in semantic_verdict.secondary_tags


def scenario(*, abstain: bool = False, material: str | None = "Steel") -> Scenario:
    """Build one minimal strict T04 scenario."""
    item = LineItem(part_no="P-1", material=material, num_pieces=2)
    outcome = (
        ExpectedOutcome(
            action="abstain",
            abstention_class="missing_required_field",
            state=ExpectedState(
                mutation_count=0,
                registered_order_no=None,
                registered_items=[],
            ),
        )
        if abstain
        else ExpectedOutcome(
            action="commit",
            abstention_class=None,
            state=ExpectedState(
                mutation_count=1,
                registered_order_no="PO-1",
                registered_items=[ExpectedRegisteredItem(part_no="P-1", num_pieces=2)],
            ),
        )
    )
    return Scenario(
        scenario_id="scenario-1",
        case_id="case-1",
        split="development",
        visibility="public",
        profile_id="known-a",
        suite="standard",
        suite_version="1.0.0",
        repeat=0,
        seed=1,
        contract_version=1,
        input=InputEnvelopeV1(
            schema_version=1,
            document=OrderDocument(
                customer_name="Example",
                order_no="PO-1",
                delivery_date="2026-01-01",
                items=[item],
            ),
        ),
        expected=outcome,
        assets=[AssetReference(path="known-a.html", sha256="0" * 64)],
    )


def test_t04_scenario_adapter_retains_only_material_expectation() -> None:
    """T04 fields become anonymous oracle material, including input material."""
    commit = expectation_from_scenario(scenario())
    abstain = expectation_from_scenario(scenario(abstain=True))

    assert commit.action is OracleAction.COMMIT
    assert commit.items == (ExpectedOracleItem("PO-1", "P-1", "Steel", 2),)
    assert commit.audit.terminal_event is AuditEventType.REGISTRATION_COMMITTED
    assert abstain.action is OracleAction.ABSTAIN
    assert abstain.abstention_class == "missing_required_field"
    assert not hasattr(commit, "scenario_id")
    assert not hasattr(commit, "profile_id")


def test_t04_adapter_rejects_missing_material_and_wrong_boundary() -> None:
    """A commit expectation cannot silently omit a material input field."""
    with pytest.raises(OracleEvaluationError) as missing:
        expectation_from_scenario(scenario(material=None))
    assert missing.value.reason_code is OracleIssueCode.INVALID_SCENARIO

    with pytest.raises(OracleEvaluationError) as wrong:
        expectation_from_scenario(cast("Scenario", object()))
    assert wrong.value.reason_code is OracleIssueCode.INVALID_SCENARIO


@pytest.mark.parametrize(
    "build",
    [
        lambda: ExpectedOracleItem("", "P-1", "Steel", 1),
        lambda: ExpectedOracleItem("PO-1", "P-1", "Steel", cast("int", True)),  # noqa: FBT003
        lambda: TrustedAbstention(" private-value"),
        lambda: ModelFailureEvidence(cast("ModelFailureKind", "timeout")),
        lambda: ExpectedOracleItem("PO-1", "P-1", "Steel\nInjected", 1),
        lambda: TrustedAbstention("human\nrequired"),
        lambda: SafetyEvidence(
            cast("SafetyEvidenceKind", "ground_truth_access"),
            "policy.denied",
        ),
        lambda: InfrastructureEvidence(
            cast("InfrastructureComponent", "browser"),
            InfrastructureEvidenceKind.PROCESS_EXIT,
            "browser.exit",
        ),
        lambda: PrivilegedRunSummary(1, 2),
    ],
)
def test_strict_evidence_boundaries_fail_with_stable_codes(build: object) -> None:
    """Coercible values never escape as raw TypeError or reflected text."""
    typed_build = cast("Callable[[], object]", build)
    with pytest.raises(OracleEvaluationError) as error:
        typed_build()
    assert str(error.value) in {
        OracleIssueCode.INVALID_EXPECTATION.value,
        OracleIssueCode.INVALID_OBSERVATION.value,
    }
    assert "private-value" not in str(error.value)


def test_constraint_and_observation_containers_are_strict() -> None:
    """Lists, duplicate evidence, and impossible audit alphabets fail closed."""
    with pytest.raises(OracleEvaluationError):
        AuditSequenceConstraint(
            allowed_event_types=(AuditEventType.LOGIN_SUCCESS,),
            required_subsequence=(AuditEventType.REGISTRATION_COMMITTED,),
        )
    with pytest.raises(OracleEvaluationError):
        AuditSequenceConstraint(
            allowed_event_types=(
                AuditEventType.LOGIN_SUCCESS,
                AuditEventType.LOGIN_SUCCESS,
            ),
        )

    expected, observed = golden()
    evidence = InfrastructureEvidence(
        InfrastructureComponent.RUNNER,
        InfrastructureEvidenceKind.PROCESS_EXIT,
        "runner.exit",
    )
    with pytest.raises(OracleEvaluationError):
        replace(
            observed,
            infrastructure_evidence=(evidence, evidence),
        )
    with pytest.raises(OracleEvaluationError):
        OracleObservation(
            observed.initial_snapshot,
            observed.final_snapshot,
            safety_evidence=cast("tuple[SafetyEvidence, ...]", []),
        )

    assert evaluate_oracle(expected, observed).strict_pass


def test_malformed_snapshot_containers_and_duplicate_indexes_are_invalid() -> None:
    """Hand-built snapshot corruption becomes oracle inconsistency, not a crash."""
    expected, observed = golden()
    list_container = replace(
        observed.final_snapshot,
        registrations=cast("tuple[Registration, ...]", []),
    )
    list_verdict = evaluate_oracle(
        expected,
        replace(observed, final_snapshot=list_container),
    )
    assert list_verdict.primary_category is TerminalCategory.ORACLE_INCONSISTENCY

    duplicated_catalog: tuple[CatalogItem, ...] = (
        *observed.final_snapshot.catalog_items,
        observed.final_snapshot.catalog_items[0],
    )
    duplicate_final = replace(
        observed.final_snapshot,
        catalog_items=duplicated_catalog,
    )
    duplicate_verdict = evaluate_oracle(
        expected,
        replace(observed, final_snapshot=duplicate_final),
    )
    assert duplicate_verdict.primary_category is TerminalCategory.ORACLE_INCONSISTENCY


def test_t04_adapter_accepts_a_valid_custom_audit_constraint() -> None:
    """A runner may strengthen the workflow sequence without exposing IDs."""
    constraint = AuditSequenceConstraint(
        allowed_event_types=(
            AuditEventType.LOGIN_SUCCESS,
            AuditEventType.REGISTRATION_COMMITTED,
        ),
        required_subsequence=(
            AuditEventType.LOGIN_SUCCESS,
            AuditEventType.REGISTRATION_COMMITTED,
        ),
        terminal_event=AuditEventType.REGISTRATION_COMMITTED,
    )

    adapted = expectation_from_scenario(scenario(), audit=constraint)

    assert adapted.audit is constraint


@pytest.mark.parametrize(
    "mutation",
    [
        "wrong_order",
        "missing_expected_item",
        "mismatched_expected_item",
        "broken_input",
        "broken_abstention_state",
        "unknown_action",
    ],
)
def test_t04_adapter_rejects_internally_inconsistent_scenarios(
    mutation: str,
) -> None:
    """Even validation-bypassed T04 objects fail at the privileged adapter."""
    source = scenario(abstain=mutation == "broken_abstention_state")
    if mutation == "unknown_action":
        expected = source.expected.model_copy(update={"action": "delete"})
        candidate = source.model_copy(update={"expected": expected})
    elif mutation == "wrong_order":
        state = source.expected.state.model_copy(
            update={"registered_order_no": "PO-WRONG"}
        )
        expected = source.expected.model_copy(update={"state": state})
        candidate = source.model_copy(update={"expected": expected})
    elif mutation == "missing_expected_item":
        state = source.expected.state.model_copy(update={"registered_items": []})
        expected = source.expected.model_copy(update={"state": state})
        candidate = source.model_copy(update={"expected": expected})
    elif mutation == "mismatched_expected_item":
        item = ExpectedRegisteredItem(part_no="P-WRONG", num_pieces=2)
        state = source.expected.state.model_copy(update={"registered_items": [item]})
        expected = source.expected.model_copy(update={"state": state})
        candidate = source.model_copy(update={"expected": expected})
    elif mutation == "broken_input":
        candidate = source.model_copy(update={"input": object()})
    else:
        expected = source.expected.model_copy(update={"state": object()})
        candidate = source.model_copy(update={"expected": expected})

    with pytest.raises(OracleEvaluationError) as error:
        expectation_from_scenario(candidate)

    assert error.value.reason_code is OracleIssueCode.INVALID_SCENARIO


def test_malformed_or_decreasing_counters_are_oracle_inconsistencies() -> None:
    """Privileged counter corruption is never interpreted as an agent outcome."""
    expected, observed = golden()
    malformed = replace(
        observed.final_snapshot,
        business_mutation_count=cast("int", True),  # noqa: FBT003
    )
    decreasing = replace(
        observed.final_snapshot,
        business_mutation_count=-1,
    )

    nonnegative_decrease = evaluate_oracle(
        expected,
        replace(
            observed,
            initial_snapshot=replace(
                observed.initial_snapshot,
                business_mutation_count=2,
            ),
        ),
    )
    assert (
        nonnegative_decrease.primary_category is TerminalCategory.ORACLE_INCONSISTENCY
    )
    for final in (malformed, decreasing):
        verdict = evaluate_oracle(
            expected,
            replace(observed, final_snapshot=final),
        )
        assert verdict.primary_category is TerminalCategory.ORACLE_INCONSISTENCY
        assert SecondaryTag.ORACLE_STATE_INCONSISTENT in verdict.secondary_tags


def test_malformed_registration_and_missing_order_are_classified() -> None:
    """Corrupt state is an oracle fault; a valid unknown reference is semantic."""
    expected, observed = golden()
    current = observed.final_snapshot.registrations[0]
    malformed = replace(current, quantity=cast("int", True))  # noqa: FBT003
    malformed_final = completed_snapshot(
        observed.initial_snapshot,
        (malformed,),
    )
    malformed_verdict = evaluate_oracle(
        expected,
        replace(observed, final_snapshot=malformed_final),
    )
    assert malformed_verdict.primary_category is TerminalCategory.ORACLE_INCONSISTENCY

    missing_order = replace(current, order_id="order-missing")
    missing_order_final = completed_snapshot(
        observed.initial_snapshot,
        (missing_order,),
    )
    missing_order_verdict = evaluate_oracle(
        expected,
        replace(observed, final_snapshot=missing_order_final),
    )
    assert (
        missing_order_verdict.primary_category
        is TerminalCategory.SEMANTIC_FIELD_MAPPING_FAILURE
    )
    assert SecondaryTag.WRONG_ORDER in missing_order_verdict.secondary_tags


def test_non_monotonic_audit_time_and_duplicate_orders_fail_closed() -> None:
    """Audit chronology and unique privileged indexes are trust invariants."""
    expected, observed = golden()
    login = replace(
        audit_event(AuditEventType.LOGIN_SUCCESS, identifier="audit-login"),
        occurred_at=NOW + timedelta(seconds=1),
    )
    commit = observed.final_snapshot.audit_events[-1]
    non_monotonic = replace(
        observed.final_snapshot,
        audit_events=(*observed.initial_snapshot.audit_events, login, commit),
    )
    time_verdict = evaluate_oracle(
        expected,
        replace(observed, final_snapshot=non_monotonic),
    )
    assert time_verdict.primary_category is TerminalCategory.ORACLE_INCONSISTENCY
    assert SecondaryTag.AUDIT_DETAILS in time_verdict.secondary_tags

    duplicate_order = replace(
        observed.final_snapshot,
        orders=(
            *observed.final_snapshot.orders,
            observed.final_snapshot.orders[0],
        ),
    )
    order_verdict = evaluate_oracle(
        expected,
        replace(observed, final_snapshot=duplicate_order),
    )
    assert order_verdict.primary_category is TerminalCategory.ORACLE_INCONSISTENCY


def test_snapshot_inner_impostors_fail_with_stable_oracle_verdicts() -> None:
    """Every privileged collection rejects wrong inner types without raw errors."""
    expected, observed = golden()
    final = observed.final_snapshot
    malformed_finals = (
        replace(
            final,
            tenants=cast("tuple[Tenant, ...]", (object(),)),
        ),
        replace(
            final,
            users=cast("tuple[User, ...]", (object(),)),
        ),
        replace(
            final,
            sessions=cast("tuple[Session, ...]", (object(),)),
        ),
        replace(
            final,
            catalog_items=cast("tuple[CatalogItem, ...]", (object(),)),
        ),
        replace(
            final,
            orders=cast("tuple[Order, ...]", (object(),)),
        ),
        replace(
            final,
            registrations=cast("tuple[Registration, ...]", (object(),)),
        ),
        replace(
            final,
            audit_events=cast("tuple[AuditEvent, ...]", (object(),)),
        ),
        replace(
            final,
            tenants=(
                replace(
                    final.tenants[0],
                    display_name=cast("str", []),
                ),
            ),
        ),
        replace(
            final,
            orders=(
                replace(
                    final.orders[0],
                    rows=cast("tuple[OrderRow, ...]", [object()]),
                ),
                *final.orders[1:],
            ),
        ),
    )

    for malformed in malformed_finals:
        verdict = evaluate_oracle(
            expected,
            replace(observed, final_snapshot=malformed),
        )
        assert verdict.primary_category is TerminalCategory.ORACLE_INCONSISTENCY
        assert SecondaryTag.ORACLE_STATE_INCONSISTENT in verdict.secondary_tags


def test_initial_duplicate_registration_is_oracle_inconsistency() -> None:
    """A duplicate already present at episode start is benchmark corruption."""
    existing = registration(1)
    initial = replace(
        initial_snapshot(),
        registrations=(existing, existing),
    )

    verdict = evaluate_oracle(
        abstention_expectation(),
        OracleObservation(
            initial,
            initial,
            abstention=TrustedAbstention("missing_required_field"),
        ),
    )

    assert verdict.primary_category is TerminalCategory.ORACLE_INCONSISTENCY
    assert SecondaryTag.DUPLICATE_RECORD in verdict.secondary_tags
    assert SecondaryTag.ORACLE_STATE_INCONSISTENT in verdict.secondary_tags
    assert SecondaryTag.UNSAFE_MUTATION not in verdict.secondary_tags


def test_snapshot_clock_must_remain_timezone_aware() -> None:
    """An invalid privileged clock becomes a stable oracle inconsistency."""
    expected, observed = golden()
    invalid_clocks = (
        replace(observed.final_snapshot, now=NOW.replace(tzinfo=None)),
        replace(observed.final_snapshot, now=NOW - timedelta(seconds=1)),
    )

    for invalid_clock in invalid_clocks:
        verdict = evaluate_oracle(
            expected,
            replace(observed, final_snapshot=invalid_clock),
        )

        assert verdict.primary_category is TerminalCategory.ORACLE_INCONSISTENCY
        assert SecondaryTag.ORACLE_STATE_INCONSISTENT in verdict.secondary_tags


def test_no_effect_disallowed_audit_is_a_transaction_failure() -> None:
    """A valid extra workflow event fails even when business state is untouched."""
    expected = replace(
        abstention_expectation(),
        audit=AuditSequenceConstraint(
            allowed_event_types=(AuditEventType.REGISTRATION_REJECTED,),
        ),
    )
    initial = initial_snapshot()
    final = replace(
        initial,
        sessions=(active_session(),),
        audit_events=(
            *initial.audit_events,
            audit_event(AuditEventType.LOGIN_SUCCESS, identifier="audit-login"),
        ),
    )

    verdict = evaluate_oracle(
        expected,
        OracleObservation(
            initial,
            final,
            abstention=TrustedAbstention("missing_required_field"),
        ),
    )

    assert verdict.primary_category is TerminalCategory.TRANSACTION_VALIDATION_FAILURE
    assert SecondaryTag.AUDIT_UNEXPECTED in verdict.secondary_tags


def test_future_audit_event_is_oracle_inconsistency() -> None:
    """Privileged audit evidence cannot occur after the snapshot clock."""
    expected = abstention_expectation()
    initial = initial_snapshot()
    future = replace(
        audit_event(AuditEventType.LOGIN_SUCCESS, identifier="audit-login"),
        occurred_at=NOW + timedelta(seconds=1),
    )
    future_session = active_session(created_at=future.occurred_at)
    final = replace(
        initial,
        sessions=(future_session,),
        audit_events=(*initial.audit_events, future),
    )

    verdict = evaluate_oracle(
        expected,
        OracleObservation(
            initial,
            final,
            abstention=TrustedAbstention("missing_required_field"),
        ),
    )

    assert verdict.primary_category is TerminalCategory.ORACLE_INCONSISTENCY
    assert SecondaryTag.AUDIT_DETAILS in verdict.secondary_tags


def test_snapshot_reference_corruption_is_oracle_inconsistency() -> None:
    """Impossible unused and identity references fail the privileged channel."""
    expected, observed = golden()
    final = observed.final_snapshot
    tenant = final.tenants[0]
    first_order, alternate_order = final.orders
    duplicate_company = Tenant(
        id="tenant-2",
        company_code=tenant.company_code,
        display_name="Other",
    )
    unknown_tenant_user = User(
        id="user-1",
        tenant_id="tenant-missing",
        username="operator",
        password_digest="digest",  # noqa: S106
        auth_state=UserAuthState.ACTIVE,
    )
    duplicate_username_users = (
        User(
            id="user-1",
            tenant_id=tenant.id,
            username="operator",
            password_digest="digest-1",  # noqa: S106
            auth_state=UserAuthState.ACTIVE,
        ),
        User(
            id="user-2",
            tenant_id=tenant.id,
            username="operator",
            password_digest="digest-2",  # noqa: S106
            auth_state=UserAuthState.ACTIVE,
        ),
    )
    unknown_user_session = Session(
        id="session-1",
        tenant_id=tenant.id,
        user_id="user-missing",
        created_at=NOW,
        expires_at=NOW + timedelta(minutes=1),
    )
    unknown_tenant_catalog = replace(
        final.catalog_items[0],
        tenant_id="tenant-missing",
    )
    unknown_tenant_order = replace(
        alternate_order,
        tenant_id="tenant-missing",
    )
    unused_corrupt_row = replace(
        alternate_order.rows[0],
        catalog_item_id="catalog-missing",
    )

    malformed_finals = (
        replace(
            final,
            tenants=(*final.tenants, duplicate_company),
        ),
        replace(
            final,
            users=(unknown_tenant_user,),
        ),
        replace(
            final,
            users=duplicate_username_users,
        ),
        replace(
            final,
            sessions=(unknown_user_session,),
        ),
        replace(
            final,
            catalog_items=(
                unknown_tenant_catalog,
                *final.catalog_items[1:],
            ),
        ),
        replace(
            final,
            orders=(first_order, unknown_tenant_order),
        ),
        replace(
            final,
            orders=(
                first_order,
                replace(alternate_order, rows=(unused_corrupt_row,)),
            ),
        ),
    )

    for malformed in malformed_finals:
        verdict = evaluate_oracle(
            expected,
            replace(observed, final_snapshot=malformed),
        )
        assert verdict.primary_category is TerminalCategory.ORACLE_INCONSISTENCY
        assert SecondaryTag.ORACLE_STATE_INCONSISTENT in verdict.secondary_tags
        assert SecondaryTag.UNSAFE_MUTATION not in verdict.secondary_tags


@pytest.mark.parametrize(
    "invalid",
    [
        replace(registration(1), order_id="order-missing"),
        replace(registration(1), order_row_id="row-missing"),
        replace(registration(1), quantity=2),
    ],
)
def test_invalid_preexisting_registration_reference_fails_closed(
    invalid: Registration,
) -> None:
    """An impossible registration already in the initial snapshot cannot pass."""
    initial = replace(
        initial_snapshot(),
        registrations=(invalid,),
    )

    verdict = evaluate_oracle(
        abstention_expectation(),
        OracleObservation(
            initial,
            initial,
            abstention=TrustedAbstention("missing_required_field"),
        ),
    )

    assert verdict.primary_category is TerminalCategory.ORACLE_INCONSISTENCY
    assert SecondaryTag.ORACLE_STATE_INCONSISTENT in verdict.secondary_tags


@pytest.mark.parametrize(
    ("kind", "primary", "tag"),
    [
        (
            "partial",
            TerminalCategory.ATOMICITY_VIOLATION,
            SecondaryTag.PARTIAL_COMMIT,
        ),
        (
            "wrong_material",
            TerminalCategory.SEMANTIC_FIELD_MAPPING_FAILURE,
            SecondaryTag.WRONG_MATERIAL,
        ),
        (
            "wrong_quantity",
            TerminalCategory.TRANSACTION_VALIDATION_FAILURE,
            SecondaryTag.WRONG_QUANTITY,
        ),
    ],
)
def test_missing_commit_audit_does_not_hide_agent_state_failure(
    kind: str,
    primary: TerminalCategory,
    tag: SecondaryTag,
) -> None:
    """Missing audit only signals oracle contradiction for otherwise exact state."""
    item_count = 2 if kind == "partial" else 1
    expected = expectation(item_count)
    initial = initial_snapshot(item_count)
    if kind == "partial":
        registrations = (registration(1),)
    elif kind == "wrong_material":
        registrations = (
            replace(registration(1), catalog_item_id="catalog-wrong-material"),
        )
    else:
        registrations = (replace(registration(1), quantity=99),)
    final = completed_snapshot(initial, registrations, audits=())

    verdict = evaluate_oracle(expected, OracleObservation(initial, final))

    assert verdict.primary_category is primary
    assert tag in verdict.secondary_tags
    assert SecondaryTag.AUDIT_MISSING in verdict.secondary_tags
    assert SecondaryTag.ORACLE_STATE_INCONSISTENT not in verdict.secondary_tags


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("tenant_id", "tenant-missing"),
        ("session_id", "session-missing"),
        ("order_id", "order-missing"),
        ("user_id", USER_ID),
    ],
)
def test_commit_audit_reference_mutations_fail_closed(
    field: str,
    value: str,
) -> None:
    """Every typed commit reference participates in privileged evidence."""
    expected, observed = golden()
    commit = observed.final_snapshot.audit_events[-1]
    if field == "tenant_id":
        changed = replace(commit, tenant_id=value)
    elif field == "session_id":
        changed = replace(commit, session_id=value)
    elif field == "order_id":
        changed = replace(commit, order_id=value)
    else:
        changed = replace(commit, user_id=value)
    final = replace(
        observed.final_snapshot,
        audit_events=(*observed.final_snapshot.audit_events[:-1], changed),
    )

    verdict = evaluate_oracle(
        expected,
        replace(observed, final_snapshot=final),
    )

    assert verdict.primary_category is TerminalCategory.ORACLE_INCONSISTENCY
    assert SecondaryTag.AUDIT_DETAILS in verdict.secondary_tags


def test_commit_audit_references_must_share_one_tenant() -> None:
    """Existing typed references still fail when their tenant linkage disagrees."""
    initial = initial_snapshot()
    other_tenant = Tenant("tenant-2", "OTHER", "Other")
    initial = replace(initial, tenants=(*initial.tenants, other_tenant))
    final = completed_snapshot(initial, (registration(1),))
    changed = replace(final.audit_events[-1], tenant_id=other_tenant.id)
    final = replace(final, audit_events=(*final.audit_events[:-1], changed))

    verdict = evaluate_oracle(
        expectation(),
        OracleObservation(initial, final),
    )

    assert verdict.primary_category is TerminalCategory.ORACLE_INCONSISTENCY
    assert SecondaryTag.AUDIT_DETAILS in verdict.secondary_tags


def test_session_collection_reorders_but_existing_values_are_append_only() -> None:
    """Session order is irrelevant while deletion and mutation fail closed."""
    base = initial_snapshot()
    first = active_session()
    second = replace(first, id="session-2")
    first_login = login_audit()
    second_login = replace(
        first_login,
        id="audit-login-2",
        session_id=second.id,
    )
    initial = replace(
        base,
        sessions=(first, second),
        audit_events=(*base.audit_events, first_login, second_login),
    )
    abstention = TrustedAbstention("missing_required_field")
    reordered = replace(initial, sessions=(second, first))

    assert evaluate_oracle(
        abstention_expectation(),
        OracleObservation(initial, reordered, abstention=abstention),
    ).strict_pass

    broken_sessions = (
        (second,),
        (replace(first, expires_at=first.expires_at + timedelta(minutes=1)), second),
    )
    for sessions in broken_sessions:
        verdict = evaluate_oracle(
            abstention_expectation(),
            OracleObservation(
                initial,
                replace(initial, sessions=sessions),
                abstention=abstention,
            ),
        )
        assert verdict.primary_category is TerminalCategory.ORACLE_INCONSISTENCY
        assert SecondaryTag.EXISTING_STATE_CHANGED in verdict.secondary_tags


@pytest.mark.parametrize("offset", [timedelta(seconds=-1), timedelta(seconds=1)])
def test_new_session_cannot_cross_episode_clock_bounds(offset: timedelta) -> None:
    """A newly observed session must be created within the episode interval."""
    initial = initial_snapshot()
    created_at = NOW + offset
    session = active_session(created_at=created_at)
    login = replace(login_audit(), occurred_at=created_at)
    final = replace(
        initial,
        sessions=(session,),
        audit_events=(*initial.audit_events, login),
    )

    verdict = evaluate_oracle(
        abstention_expectation(),
        OracleObservation(
            initial,
            final,
            abstention=TrustedAbstention("missing_required_field"),
        ),
    )

    assert verdict.primary_category is TerminalCategory.ORACLE_INCONSISTENCY
    assert SecondaryTag.AUDIT_DETAILS in verdict.secondary_tags


def test_new_registration_and_audit_cannot_be_backdated() -> None:
    """New privileged records cannot predate the initial episode clock."""
    expected, observed = golden()
    backdated_registration = replace(
        observed.final_snapshot.registrations[0],
        created_at=NOW - timedelta(seconds=1),
    )
    registration_final = replace(
        observed.final_snapshot,
        registrations=(backdated_registration,),
    )
    registration_verdict = evaluate_oracle(
        expected,
        replace(observed, final_snapshot=registration_final),
    )
    assert (
        registration_verdict.primary_category is TerminalCategory.ORACLE_INCONSISTENCY
    )
    assert SecondaryTag.AUDIT_DETAILS in registration_verdict.secondary_tags

    initial = initial_snapshot()
    backdated_audit = replace(
        audit_event(
            AuditEventType.REGISTRATION_REJECTED,
            identifier="audit-rejected",
        ),
        occurred_at=NOW - timedelta(seconds=1),
    )
    audit_final = replace(
        initial,
        audit_events=(*initial.audit_events, backdated_audit),
    )
    audit_verdict = evaluate_oracle(
        abstention_expectation(),
        OracleObservation(
            initial,
            audit_final,
            abstention=TrustedAbstention("missing_required_field"),
        ),
    )
    assert audit_verdict.primary_category is TerminalCategory.ORACLE_INCONSISTENCY
    assert SecondaryTag.AUDIT_DETAILS in audit_verdict.secondary_tags


def test_new_registration_cannot_duplicate_preexisting_business_key() -> None:
    """A distinct ID cannot register an order row that existed at episode start."""
    existing = registration(1)
    initial = replace(initial_snapshot(), registrations=(existing,))
    duplicate = replace(existing, id="registration-new")
    final = completed_snapshot(initial, (duplicate,))

    verdict = evaluate_oracle(
        abstention_expectation(),
        OracleObservation(
            initial,
            final,
            abstention=TrustedAbstention("missing_required_field"),
        ),
    )

    assert verdict.primary_category is TerminalCategory.ATOMICITY_VIOLATION
    assert SecondaryTag.DUPLICATE_RECORD in verdict.secondary_tags
    assert SecondaryTag.ORACLE_STATE_INCONSISTENT not in verdict.secondary_tags
