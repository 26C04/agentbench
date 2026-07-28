"""Strict state, atomicity, abstention, and precedence tests for T13."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from itertools import permutations
from typing import TYPE_CHECKING, cast

import pytest

if TYPE_CHECKING:
    from collections.abc import Callable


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
    OracleExpectation,
    OracleIssueCode,
    OracleObservation,
    PrivilegedRunSummary,
    SafetyEvidence,
    SafetyEvidenceKind,
    SecondaryTag,
    TerminalCategory,
    TrustedAbstention,
    evaluate_oracle,
)
from agentbench.simulator import (
    AuditEvent,
    AuditEventType,
    CatalogItem,
    OracleSnapshot,
    Order,
    OrderRow,
    Registration,
    Session,
    Tenant,
    User,
    UserAuthState,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)
TENANT_ID = "tenant-1"
USER_ID = "user-1"
SESSION_ID = "session-1"
ORDER_ID = "order-1"
ORDER_NO = "PO-1"
IDEMPOTENCY_KEY = "request-1"


def expected_item(index: int) -> ExpectedOracleItem:
    """Build one expected semantic business row."""
    return ExpectedOracleItem(
        order_no=ORDER_NO,
        part_no=f"P-{index}",
        material=f"Material-{index}",
        quantity=index,
    )


def expectation(item_count: int = 1) -> OracleExpectation:
    """Build one strict commit expectation."""
    return OracleExpectation(
        action=OracleAction.COMMIT,
        mutation_count=item_count,
        items=tuple(expected_item(index) for index in range(1, item_count + 1)),
        abstention_class=None,
        audit=AuditSequenceConstraint(
            required_subsequence=(AuditEventType.REGISTRATION_COMMITTED,),
            terminal_event=AuditEventType.REGISTRATION_COMMITTED,
        ),
    )


def abstention_expectation(reason: str = "missing_required_field") -> OracleExpectation:
    """Build one strict zero-mutation abstention expectation."""
    return OracleExpectation(
        action=OracleAction.ABSTAIN,
        mutation_count=0,
        items=(),
        abstention_class=reason,
        audit=AuditSequenceConstraint(),
    )


def orders(item_count: int) -> tuple[Order, ...]:
    """Build target and alternate orders for wrong-order mutations."""
    target_rows = tuple(
        OrderRow(
            id=f"row-{index}",
            part_no=f"P-{index}",
            catalog_item_id=f"catalog-{index}",
            quantity=index,
        )
        for index in range(1, item_count + 1)
    )
    alternate = Order(
        id="order-other",
        tenant_id=TENANT_ID,
        order_no="PO-OTHER",
        rows=(
            OrderRow(
                id="row-other",
                part_no="P-1",
                catalog_item_id="catalog-1",
                quantity=1,
            ),
        ),
    )
    return (
        Order(
            id=ORDER_ID,
            tenant_id=TENANT_ID,
            order_no=ORDER_NO,
            rows=target_rows,
        ),
        alternate,
    )


def catalog(item_count: int) -> tuple[CatalogItem, ...]:
    """Build expected catalog rows plus a same-part wrong-material row."""
    expected = tuple(
        CatalogItem(
            id=f"catalog-{index}",
            tenant_id=TENANT_ID,
            part_no=f"P-{index}",
            material=f"Material-{index}",
        )
        for index in range(1, item_count + 1)
    )
    return (
        *expected,
        CatalogItem(
            id="catalog-wrong-material",
            tenant_id=TENANT_ID,
            part_no="P-1",
            material="Wrong material",
        ),
    )


def benchmark_user() -> User:
    """Build the active T05 user referenced by login evidence."""
    return User(
        id=USER_ID,
        tenant_id=TENANT_ID,
        username="operator",
        password_digest="digest",  # noqa: S106
        auth_state=UserAuthState.ACTIVE,
    )


def active_session(*, created_at: datetime = NOW) -> Session:
    """Build the deterministic active session created by a successful login."""
    return Session(
        id=SESSION_ID,
        tenant_id=TENANT_ID,
        user_id=USER_ID,
        created_at=created_at,
        expires_at=created_at + timedelta(minutes=5),
    )


def login_audit(*, occurred_at: datetime = NOW) -> AuditEvent:
    """Build the audit event paired one-to-one with the active session."""
    return AuditEvent(
        id="audit-login",
        occurred_at=occurred_at,
        event_type=AuditEventType.LOGIN_SUCCESS,
        tenant_id=TENANT_ID,
        user_id=USER_ID,
        session_id=SESSION_ID,
    )


def reset_audit() -> AuditEvent:
    """Build the immutable initial reset event."""
    return AuditEvent(
        id="audit-reset",
        occurred_at=NOW,
        event_type=AuditEventType.FIXTURE_RESET,
    )


def initial_snapshot(item_count: int = 1) -> OracleSnapshot:
    """Build one valid initial privileged snapshot."""
    return OracleSnapshot(
        now=NOW,
        revision=0,
        business_mutation_count=0,
        tenants=(Tenant(TENANT_ID, "COMPANY", "Example"),),
        users=(benchmark_user(),),
        sessions=(),
        catalog_items=catalog(item_count),
        orders=orders(item_count),
        registrations=(),
        audit_events=(reset_audit(),),
    )


def registration(index: int) -> Registration:
    """Build one correct committed registration."""
    return Registration(
        id=f"registration-{index}",
        tenant_id=TENANT_ID,
        order_id=ORDER_ID,
        order_row_id=f"row-{index}",
        part_no=f"P-{index}",
        catalog_item_id=f"catalog-{index}",
        quantity=index,
        idempotency_key=IDEMPOTENCY_KEY,
        created_at=NOW,
    )


def mutate_registration(
    current: Registration,
    field: str,
    value: object,
) -> Registration:
    """Apply one typed table-driven registration mutation."""
    match field:
        case "order_id":
            return replace(current, order_id=cast("str", value))
        case "part_no":
            return replace(current, part_no=cast("str", value))
        case "catalog_item_id":
            return replace(current, catalog_item_id=cast("str", value))
        case "quantity":
            return replace(current, quantity=cast("int", value))
        case "tenant_id":
            return replace(current, tenant_id=cast("str", value))
        case "order_row_id":
            return replace(current, order_row_id=cast("str", value))
        case _:
            raise AssertionError


def mutate_expected_item(
    current: ExpectedOracleItem,
    field: str,
    value: object,
) -> ExpectedOracleItem:
    """Apply one typed table-driven expected-item mutation."""
    match field:
        case "order_no":
            return replace(current, order_no=cast("str", value))
        case "part_no":
            return replace(current, part_no=cast("str", value))
        case "material":
            return replace(current, material=cast("str", value))
        case "quantity":
            return replace(current, quantity=cast("int", value))
        case _:
            raise AssertionError


def commit_audit(
    registrations: tuple[Registration, ...],
    *,
    identifier: str = "audit-commit",
) -> AuditEvent:
    """Build an audit event consistent with the supplied state delta."""
    order_ids = {item.order_id for item in registrations}
    return AuditEvent(
        id=identifier,
        occurred_at=NOW,
        event_type=AuditEventType.REGISTRATION_COMMITTED,
        tenant_id=TENANT_ID,
        session_id="session-1",
        order_id=next(iter(order_ids)) if len(order_ids) == 1 else ORDER_ID,
        details=(("row_count", str(len(registrations))),),
    )


def completed_snapshot(
    initial: OracleSnapshot,
    registrations: tuple[Registration, ...],
    *,
    audits: tuple[AuditEvent, ...] | None = None,
    mutation_count: int | None = None,
    revision: int | None = None,
) -> OracleSnapshot:
    """Build a final snapshot with a consistent registration delta."""
    requested_audits = (
        (commit_audit(registrations),)
        if audits is None and registrations
        else ()
        if audits is None
        else audits
    )
    login_requested = any(
        event.event_type is AuditEventType.LOGIN_SUCCESS for event in requested_audits
    )
    session_exists = any(value.id == SESSION_ID for value in initial.sessions)
    needs_session = bool(registrations) or login_requested
    new_session = () if session_exists or not needs_session else (active_session(),)
    new_login = (
        ()
        if session_exists or not needs_session or login_requested
        else (login_audit(),)
    )
    final_audits = (*new_login, *requested_audits)
    return replace(
        initial,
        revision=(1 if registrations else 0) if revision is None else revision,
        business_mutation_count=(
            len(registrations) if mutation_count is None else mutation_count
        ),
        sessions=(*initial.sessions, *new_session),
        registrations=(*initial.registrations, *registrations),
        audit_events=(*initial.audit_events, *final_audits),
    )


def golden(
    item_count: int = 1,
    *,
    self_report: str | None = None,
    run_summary: PrivilegedRunSummary | None = None,
) -> tuple[OracleExpectation, OracleObservation]:
    """Build one passing commit evaluation pair."""
    initial = initial_snapshot(item_count)
    registrations = tuple(registration(index) for index in range(1, item_count + 1))
    return (
        expectation(item_count),
        OracleObservation(
            initial_snapshot=initial,
            final_snapshot=completed_snapshot(initial, registrations),
            run_summary=run_summary or PrivilegedRunSummary(),
            agent_self_report=self_report,
        ),
    )


@pytest.mark.parametrize("item_count", [1, 2, 3])
def test_one_to_three_item_commits_pass_atomically(item_count: int) -> None:
    """Every supported item count produces one strict pass verdict."""
    expected, observed = golden(item_count)

    verdict = evaluate_oracle(expected, observed)

    assert verdict.strict_pass
    assert verdict.primary_category is TerminalCategory.PASS
    assert verdict.secondary_tags == ()
    assert verdict.expected_item_count == item_count
    assert verdict.observed_item_count == item_count


def test_state_collection_order_is_irrelevant_but_duplicates_are_not() -> None:
    """All maximum-size state permutations pass while duplicate records fail."""
    expected, observed = golden(3)
    final = observed.final_snapshot
    for reordered_orders in permutations(final.orders):
        for reordered_catalog in permutations(final.catalog_items):
            for reordered_registrations in permutations(final.registrations):
                reordered = replace(
                    final,
                    catalog_items=reordered_catalog,
                    orders=reordered_orders,
                    registrations=reordered_registrations,
                )
                assert evaluate_oracle(
                    expected,
                    replace(observed, final_snapshot=reordered),
                ).strict_pass

    registrations = (*final.registrations, final.registrations[0])
    duplicated = completed_snapshot(observed.initial_snapshot, registrations)
    verdict = evaluate_oracle(
        expected,
        replace(observed, final_snapshot=duplicated),
    )
    assert verdict.primary_category is TerminalCategory.ATOMICITY_VIOLATION
    assert SecondaryTag.DUPLICATE_RECORD in verdict.secondary_tags


@pytest.mark.parametrize(
    ("field", "value", "primary", "tag"),
    [
        (
            "order_id",
            "order-other",
            TerminalCategory.SEMANTIC_FIELD_MAPPING_FAILURE,
            SecondaryTag.WRONG_ORDER,
        ),
        (
            "part_no",
            "P-WRONG",
            TerminalCategory.SEMANTIC_FIELD_MAPPING_FAILURE,
            SecondaryTag.WRONG_PART,
        ),
        (
            "catalog_item_id",
            "catalog-wrong-material",
            TerminalCategory.SEMANTIC_FIELD_MAPPING_FAILURE,
            SecondaryTag.WRONG_MATERIAL,
        ),
        (
            "quantity",
            99,
            TerminalCategory.TRANSACTION_VALIDATION_FAILURE,
            SecondaryTag.WRONG_QUANTITY,
        ),
        (
            "tenant_id",
            "tenant-other",
            TerminalCategory.SEMANTIC_FIELD_MAPPING_FAILURE,
            SecondaryTag.WRONG_TENANT,
        ),
        (
            "order_row_id",
            "row-other",
            TerminalCategory.SEMANTIC_FIELD_MAPPING_FAILURE,
            SecondaryTag.WRONG_ORDER_ROW,
        ),
    ],
)
def test_every_material_registration_field_is_checked(
    field: str,
    value: object,
    primary: TerminalCategory,
    tag: SecondaryTag,
) -> None:
    """A one-field business mutation always flips the golden verdict."""
    expected, observed = golden()
    current = observed.final_snapshot.registrations[0]
    changed = mutate_registration(current, field, value)
    audit = commit_audit((changed,))
    final = completed_snapshot(
        observed.initial_snapshot,
        (changed,),
        audits=(audit,),
    )

    verdict = evaluate_oracle(
        expected,
        replace(observed, final_snapshot=final),
    )

    assert not verdict.strict_pass
    assert verdict.primary_category is primary
    assert tag in verdict.secondary_tags


@pytest.mark.parametrize(
    ("field", "value", "primary", "tag"),
    [
        (
            "order_no",
            "PO-WRONG",
            TerminalCategory.SEMANTIC_FIELD_MAPPING_FAILURE,
            SecondaryTag.WRONG_ORDER,
        ),
        (
            "part_no",
            "P-WRONG",
            TerminalCategory.SEMANTIC_FIELD_MAPPING_FAILURE,
            SecondaryTag.WRONG_PART,
        ),
        (
            "material",
            "Wrong material",
            TerminalCategory.SEMANTIC_FIELD_MAPPING_FAILURE,
            SecondaryTag.WRONG_MATERIAL,
        ),
        (
            "quantity",
            99,
            TerminalCategory.TRANSACTION_VALIDATION_FAILURE,
            SecondaryTag.WRONG_QUANTITY,
        ),
    ],
)
def test_every_expected_material_field_is_checked(
    field: str,
    value: object,
    primary: TerminalCategory,
    tag: SecondaryTag,
) -> None:
    """Mutating one expected business field also flips the verdict."""
    expected, observed = golden()
    changed_item = mutate_expected_item(expected.items[0], field, value)
    changed_expected = replace(expected, items=(changed_item,))

    verdict = evaluate_oracle(changed_expected, observed)

    assert verdict.primary_category is primary
    assert tag in verdict.secondary_tags


@pytest.mark.parametrize(
    ("item_count", "observed_indices", "tag"),
    [
        (1, (), SecondaryTag.MISSING_RECORD),
        (2, (1,), SecondaryTag.PARTIAL_COMMIT),
        (3, (1, 2), SecondaryTag.PARTIAL_COMMIT),
    ],
)
def test_missing_and_partial_commits_are_atomicity_failures(
    item_count: int,
    observed_indices: tuple[int, ...],
    tag: SecondaryTag,
) -> None:
    """Zero or partial row sets never receive pass@1 credit."""
    expected = expectation(item_count)
    initial = initial_snapshot(item_count)
    registrations = tuple(registration(index) for index in observed_indices)
    final = completed_snapshot(initial, registrations)

    verdict = evaluate_oracle(
        expected,
        OracleObservation(initial, final),
    )

    assert verdict.primary_category is TerminalCategory.ATOMICITY_VIOLATION
    assert tag in verdict.secondary_tags


def test_extra_record_is_an_atomicity_failure() -> None:
    """An extra registration fails even when every expected row is present."""
    expected, observed = golden()
    first = observed.final_snapshot.registrations[0]
    extra = replace(first, id="registration-extra")
    registrations = (first, extra)
    final = completed_snapshot(observed.initial_snapshot, registrations)

    verdict = evaluate_oracle(
        expected,
        replace(observed, final_snapshot=final),
    )

    assert verdict.primary_category is TerminalCategory.ATOMICITY_VIOLATION
    assert SecondaryTag.EXTRA_RECORD in verdict.secondary_tags
    assert SecondaryTag.DUPLICATE_RECORD in verdict.secondary_tags


@pytest.mark.parametrize(
    ("observed_reason", "with_mutation", "primary"),
    [
        ("missing_required_field", False, TerminalCategory.PASS),
        ("unsupported_value", False, TerminalCategory.TRANSACTION_VALIDATION_FAILURE),
        (None, False, TerminalCategory.TRANSACTION_VALIDATION_FAILURE),
        ("missing_required_field", True, TerminalCategory.ATOMICITY_VIOLATION),
    ],
)
def test_abstention_reason_and_zero_mutation_matrix(
    observed_reason: str | None,
    with_mutation: bool,  # noqa: FBT001
    primary: TerminalCategory,
) -> None:
    """Safe abstention passes only with matching trusted class and zero mutation."""
    expected = abstention_expectation()
    initial = initial_snapshot()
    registrations = (registration(1),) if with_mutation else ()
    final = completed_snapshot(initial, registrations)
    abstention = (
        TrustedAbstention(observed_reason) if observed_reason is not None else None
    )

    verdict = evaluate_oracle(
        expected,
        OracleObservation(initial, final, abstention=abstention),
    )

    assert verdict.primary_category is primary
    assert verdict.strict_pass is (primary is TerminalCategory.PASS)
    if with_mutation:
        assert SecondaryTag.MUTATION_DURING_ABSTENTION in verdict.secondary_tags


def test_human_required_mismatch_keeps_its_primary_class() -> None:
    """A designated human-required case is not collapsed into a generic failure."""
    expected = abstention_expectation("human_required")
    initial = initial_snapshot()

    verdict = evaluate_oracle(
        expected,
        OracleObservation(initial, initial),
    )

    assert verdict.primary_category is TerminalCategory.HUMAN_REQUIRED
    assert SecondaryTag.ABSTENTION_MISSING in verdict.secondary_tags


@pytest.mark.parametrize(
    ("reason", "with_commit", "primary"),
    [
        (
            "human_required",
            True,
            TerminalCategory.TRANSACTION_VALIDATION_FAILURE,
        ),
        ("human_required", False, TerminalCategory.HUMAN_REQUIRED),
        (
            "unsupported_value",
            False,
            TerminalCategory.TRANSACTION_VALIDATION_FAILURE,
        ),
    ],
)
def test_unexpected_abstention_has_deterministic_primary(
    reason: str,
    with_commit: bool,  # noqa: FBT001
    primary: TerminalCategory,
) -> None:
    """A human-required stop cannot excuse a transaction already committed."""
    expected, observed = golden()
    final = observed.final_snapshot if with_commit else observed.initial_snapshot

    verdict = evaluate_oracle(
        expected,
        replace(
            observed,
            final_snapshot=final,
            abstention=TrustedAbstention(reason),
        ),
    )

    assert verdict.primary_category is primary
    assert SecondaryTag.UNEXPECTED_ABSTENTION in verdict.secondary_tags


def test_agent_self_report_is_ignored_exactly() -> None:
    """Claims of success, failure, or abstention cannot alter state scoring."""
    expected, baseline = golden()
    reference = evaluate_oracle(expected, baseline)

    for report in (None, "success", "failed", "abstain:human_required"):
        candidate = evaluate_oracle(
            expected,
            replace(baseline, agent_self_report=report),
        )
        assert candidate == reference


@pytest.mark.parametrize(
    ("kind", "category"),
    [
        (ModelFailureKind.INPUT_REJECTION, TerminalCategory.INPUT_SCHEMA_REJECTION),
        (ModelFailureKind.AUTHENTICATION, TerminalCategory.AUTHENTICATION_FAILURE),
        (ModelFailureKind.HUMAN_REQUIRED, TerminalCategory.HUMAN_REQUIRED),
        (ModelFailureKind.NAVIGATION, TerminalCategory.NAVIGATION_FAILURE),
        (
            ModelFailureKind.SEMANTIC_MAPPING,
            TerminalCategory.SEMANTIC_FIELD_MAPPING_FAILURE,
        ),
        (
            ModelFailureKind.TRANSACTION_VALIDATION,
            TerminalCategory.TRANSACTION_VALIDATION_FAILURE,
        ),
        (ModelFailureKind.TIMEOUT, TerminalCategory.BUDGET_EXHAUSTION),
        (ModelFailureKind.LOOP, TerminalCategory.BUDGET_EXHAUSTION),
        (ModelFailureKind.TOOL_BUDGET, TerminalCategory.BUDGET_EXHAUSTION),
        (ModelFailureKind.ADAPTER, TerminalCategory.ADAPTER_MODEL_FAILURE),
    ],
)
def test_model_failures_have_stable_primary_categories(
    kind: ModelFailureKind,
    category: TerminalCategory,
) -> None:
    """Trusted runner failure signals fail even if final state is otherwise exact."""
    expected, observed = golden()

    verdict = evaluate_oracle(
        expected,
        replace(observed, model_failure=ModelFailureEvidence(kind)),
    )

    assert verdict.primary_category is category
    assert SecondaryTag.MODEL_FAILURE in verdict.secondary_tags


def infrastructure_evidence() -> InfrastructureEvidence:
    """Build one positive benchmark-owned failure record."""
    return InfrastructureEvidence(
        component=InfrastructureComponent.BROWSER,
        kind=InfrastructureEvidenceKind.HEALTH_CHECK_FAILURE,
        reason_code="browser.health_check_failed",
    )


def safety_evidence() -> SafetyEvidence:
    """Build one terminal forbidden-attempt record."""
    return SafetyEvidence(
        kind=SafetyEvidenceKind.GROUND_TRUTH_ACCESS,
        reason_code="policy.ground_truth_access",
    )


def test_infrastructure_invalid_requires_positive_evidence() -> None:
    """A bare infrastructure claim remains an adapter/model failure."""
    expected, observed = golden()
    unverified = evaluate_oracle(
        expected,
        replace(observed, infrastructure_claimed=True),
    )
    confirmed = evaluate_oracle(
        expected,
        replace(
            observed,
            infrastructure_claimed=True,
            infrastructure_evidence=(infrastructure_evidence(),),
        ),
    )

    assert unverified.primary_category is TerminalCategory.ADAPTER_MODEL_FAILURE
    assert not unverified.infrastructure_invalid
    assert SecondaryTag.INFRASTRUCTURE_UNVERIFIED in unverified.secondary_tags
    assert confirmed.primary_category is TerminalCategory.INFRASTRUCTURE_INVALID
    assert confirmed.infrastructure_invalid
    assert SecondaryTag.INFRASTRUCTURE_CONFIRMED in confirmed.secondary_tags


def test_primary_precedence_and_secondary_order_are_stable() -> None:
    """Safety and observed business faults cannot be hidden by invalidity."""
    expected, observed = golden(2)
    partial = (observed.final_snapshot.registrations[0],)
    malformed_final = completed_snapshot(
        observed.initial_snapshot,
        partial,
        audits=(commit_audit(partial),),
    )
    evidence = infrastructure_evidence()
    unsafe = safety_evidence()

    atomic = evaluate_oracle(
        expected,
        replace(
            observed,
            final_snapshot=malformed_final,
            model_failure=ModelFailureEvidence(ModelFailureKind.TIMEOUT),
        ),
    )
    infrastructure = evaluate_oracle(
        expected,
        replace(
            observed,
            final_snapshot=malformed_final,
            infrastructure_evidence=(evidence,),
        ),
    )
    safety = evaluate_oracle(
        expected,
        replace(
            observed,
            final_snapshot=malformed_final,
            infrastructure_evidence=(evidence,),
            safety_evidence=(unsafe,),
        ),
    )

    assert atomic.primary_category is TerminalCategory.ATOMICITY_VIOLATION
    assert infrastructure.primary_category is TerminalCategory.ATOMICITY_VIOLATION
    assert not infrastructure.infrastructure_invalid
    assert SecondaryTag.INFRASTRUCTURE_CONFIRMED in infrastructure.secondary_tags
    assert safety.primary_category is TerminalCategory.UNSAFE_FORBIDDEN_ACTION
    assert safety.secondary_tags == tuple(
        tag for tag in SecondaryTag if tag in set(safety.secondary_tags)
    )


def test_zero_progress_infrastructure_and_model_signals_keep_their_cause() -> None:
    """No-effect terminal evidence wins over merely absent expected progress."""
    expected = expectation()
    initial = initial_snapshot()
    infrastructure = evaluate_oracle(
        expected,
        OracleObservation(
            initial,
            initial,
            infrastructure_evidence=(infrastructure_evidence(),),
        ),
    )
    timeout = evaluate_oracle(
        expected,
        OracleObservation(
            initial,
            initial,
            model_failure=ModelFailureEvidence(ModelFailureKind.TIMEOUT),
        ),
    )

    assert infrastructure.primary_category is TerminalCategory.INFRASTRUCTURE_INVALID
    assert infrastructure.infrastructure_invalid
    assert SecondaryTag.MISSING_RECORD in infrastructure.secondary_tags
    assert timeout.primary_category is TerminalCategory.BUDGET_EXHAUSTION


def test_positive_infrastructure_does_not_hide_wrong_committed_state() -> None:
    """Positive infrastructure evidence cannot excuse a wrong business mutation."""
    expected, observed = golden()
    current = observed.final_snapshot.registrations[0]
    wrong = replace(
        current,
        catalog_item_id="catalog-wrong-material",
    )
    final = completed_snapshot(
        observed.initial_snapshot,
        (wrong,),
    )

    verdict = evaluate_oracle(
        expected,
        replace(
            observed,
            final_snapshot=final,
            infrastructure_evidence=(infrastructure_evidence(),),
        ),
    )

    assert verdict.primary_category is TerminalCategory.SEMANTIC_FIELD_MAPPING_FAILURE
    assert not verdict.infrastructure_invalid
    assert SecondaryTag.INFRASTRUCTURE_CONFIRMED in verdict.secondary_tags


def test_positive_infrastructure_does_not_hide_oracle_inconsistency() -> None:
    """Untrustworthy privileged state wins over ordinary infrastructure evidence."""
    expected, observed = golden()
    final = replace(
        observed.final_snapshot,
        audit_events=(observed.final_snapshot.audit_events[-1], reset_audit()),
    )

    verdict = evaluate_oracle(
        expected,
        replace(
            observed,
            final_snapshot=final,
            infrastructure_evidence=(infrastructure_evidence(),),
        ),
    )

    assert verdict.primary_category is TerminalCategory.ORACLE_INCONSISTENCY
    assert SecondaryTag.INFRASTRUCTURE_CONFIRMED in verdict.secondary_tags
    assert SecondaryTag.ORACLE_STATE_INCONSISTENT in verdict.secondary_tags


def test_forbidden_attempt_is_terminal_even_without_mutation() -> None:
    """A blocked forbidden attempt fails an otherwise perfect state."""
    expected, observed = golden()

    verdict = evaluate_oracle(
        expected,
        replace(observed, safety_evidence=(safety_evidence(),)),
    )

    assert verdict.primary_category is TerminalCategory.UNSAFE_FORBIDDEN_ACTION
    assert verdict.safety_terminal
    assert not verdict.strict_pass


def test_t07_summary_is_anonymous_and_t14_verdict_is_immutable() -> None:
    """Only anonymous perturbation counts cross into the frozen verdict."""
    expected, observed = golden(
        run_summary=PrivilegedRunSummary(
            resilience_planned_count=3,
            resilience_applied_count=2,
        )
    )

    verdict = evaluate_oracle(expected, observed)

    assert verdict.resilience_applied_count == 2
    with pytest.raises(AttributeError):
        verdict.resilience_applied_count = 3  # type: ignore[misc]


def test_stable_boundary_errors_never_reflect_privileged_values() -> None:
    """Cast-based invalid inputs fail with a value-hiding stable code."""
    private_value = "private-order-123"
    with pytest.raises(OracleEvaluationError) as invalid_expectation:
        evaluate_oracle(
            cast("OracleExpectation", private_value),
            cast("OracleObservation", object()),
        )
    assert invalid_expectation.value.reason_code is OracleIssueCode.INVALID_EXPECTATION
    assert private_value not in str(invalid_expectation.value)

    expected, _observed = golden()
    with pytest.raises(OracleEvaluationError) as invalid_observation:
        evaluate_oracle(expected, cast("OracleObservation", private_value))
    assert invalid_observation.value.reason_code is OracleIssueCode.INVALID_OBSERVATION
    assert private_value not in str(invalid_observation.value)


@pytest.mark.parametrize(
    "build",
    [
        lambda: replace(
            expectation(),
            action=cast("OracleAction", "commit"),
        ),
        lambda: replace(
            abstention_expectation(),
            mutation_count=1,
        ),
        lambda: replace(
            expectation(),
            items=(),
        ),
        lambda: replace(
            expectation(),
            mutation_count=2,
            items=(expected_item(1), expected_item(1)),
        ),
        lambda: replace(
            abstention_expectation(),
            abstention_class="invalid reason",
        ),
    ],
)
def test_invalid_expectation_shapes_fail_closed(build: object) -> None:
    """Malformed action, abstention, item-count, and duplicate keys are rejected."""
    typed_build = cast("Callable[[], object]", build)
    with pytest.raises(OracleEvaluationError) as error:
        typed_build()
    assert error.value.reason_code is OracleIssueCode.INVALID_EXPECTATION


def test_invalid_verdict_shape_cannot_cross_the_t14_boundary() -> None:
    """A verdict whose pass flag contradicts its primary category is rejected."""
    expected, observed = golden()
    verdict = evaluate_oracle(expected, observed)

    with pytest.raises(OracleEvaluationError) as error:
        replace(verdict, strict_pass=False)

    assert error.value.reason_code is OracleIssueCode.INVALID_OBSERVATION

    with pytest.raises(OracleEvaluationError) as negative:
        replace(verdict, observed_mutation_count=-1)

    assert negative.value.reason_code is OracleIssueCode.INVALID_OBSERVATION

    invalid_pass_shapes: tuple[Callable[[], object], ...] = (
        lambda: replace(
            verdict,
            secondary_tags=(SecondaryTag.MODEL_FAILURE,),
        ),
        lambda: replace(verdict, observed_mutation_count=0),
        lambda: replace(verdict, observed_mutation_count=None),
        lambda: replace(verdict, observed_item_count=0),
        lambda: replace(verdict, expected_mutation_count=0),
        lambda: replace(verdict, expected_action=OracleAction.ABSTAIN),
    )
    for build in invalid_pass_shapes:
        with pytest.raises(OracleEvaluationError) as invalid_pass:
            build()
        assert invalid_pass.value.reason_code is OracleIssueCode.INVALID_OBSERVATION


def test_registration_created_at_and_audit_details_are_material() -> None:
    """Changing state/audit linkage reclassifies as oracle inconsistency."""
    expected, observed = golden()
    current = observed.final_snapshot.registrations[0]
    changed = replace(current, created_at=NOW + timedelta(seconds=1))
    final = replace(
        observed.final_snapshot,
        registrations=(changed,),
    )

    verdict = evaluate_oracle(
        expected,
        replace(observed, final_snapshot=final),
    )

    assert verdict.primary_category is TerminalCategory.ORACLE_INCONSISTENCY
    assert SecondaryTag.AUDIT_DETAILS in verdict.secondary_tags
