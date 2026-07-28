"""Pure and service-level tests for the deterministic simulator."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, cast

import pytest

from agentbench.simulator import (
    CaptchaRequired,
    CatalogItem,
    ControlAccessError,
    ControlCapability,
    CredentialsExpired,
    DeterministicClock,
    FixtureErrorCode,
    IdempotencyRecord,
    InvalidCredentials,
    LoginSuccess,
    MatchAmbiguous,
    MatchFound,
    MatchNotFound,
    MfaRequired,
    Order,
    OrderRow,
    PasswordRotationRequired,
    Registration,
    RegistrationAlreadyRegistered,
    RegistrationCommitted,
    RegistrationIdempotentReplay,
    RegistrationItem,
    RegistrationPlan,
    RegistrationPlanDenied,
    RegistrationReasonCode,
    RegistrationRejected,
    RegistrationReplay,
    RegistrationRequest,
    SessionActive,
    SessionExpired,
    SessionInvalid,
    SimulatorFixture,
    SimulatorFixtureError,
    SimulatorService,
    Tenant,
    User,
    UserAuthState,
    deterministic_identifier,
    password_digest,
    plan_registration,
    registration_request_fingerprint,
    resolve_order_part,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


NOW = datetime(2026, 8, 1, 9, 0, tzinfo=UTC)
CAPABILITY = ControlCapability("oracle-capability")
PASSWORD = "correct horse"  # noqa: S105


def make_fixture(
    *,
    item_count: int = 3,
    auth_state: UserAuthState = UserAuthState.ACTIVE,
    seed: str = "scenario-seed",
    ttl: float = 60,
) -> SimulatorFixture:
    """Build a valid two-tenant immutable fixture."""
    tenant_a = Tenant("tenant-a", "COMPANY-A", "Tenant A")
    tenant_b = Tenant("tenant-b", "COMPANY-B", "Tenant B")
    catalog_a = tuple(
        CatalogItem(
            id=f"cat-{index}",
            tenant_id=tenant_a.id,
            part_no=f"P-{index:03}",
            material=f"Material {index}",
        )
        for index in range(1, 4)
    )
    catalog_items = (
        *catalog_a,
        CatalogItem(
            id="cat-wrong",
            tenant_id=tenant_a.id,
            part_no="P-WRONG",
            material="Wrong",
        ),
        CatalogItem(
            id="cat-inactive",
            tenant_id=tenant_a.id,
            part_no="P-INACTIVE",
            material="Inactive",
            active=False,
        ),
        CatalogItem(
            id="cat-b",
            tenant_id=tenant_b.id,
            part_no="P-001",
            material="Other tenant",
        ),
    )
    order_a = Order(
        id="order-a",
        tenant_id=tenant_a.id,
        order_no="PO-100",
        rows=tuple(
            OrderRow(
                id=f"row-{index}",
                part_no=f"P-{index:03}",
                catalog_item_id=f"cat-{index}",
                quantity=index * 10,
            )
            for index in range(1, item_count + 1)
        ),
    )
    order_b = Order(
        id="order-b",
        tenant_id=tenant_b.id,
        order_no="PO-100",
        rows=(OrderRow("row-b", "P-001", "cat-b", 99),),
    )
    return SimulatorFixture(
        seed=seed,
        clock_start=NOW,
        session_ttl_seconds=ttl,
        tenants=(tenant_a, tenant_b),
        users=(
            User(
                id="user-a",
                tenant_id=tenant_a.id,
                username="alice",
                password_digest=password_digest(PASSWORD),
                auth_state=auth_state,
            ),
            User(
                id="user-b",
                tenant_id=tenant_b.id,
                username="bob",
                password_digest=password_digest(PASSWORD),
            ),
        ),
        catalog_items=catalog_items,
        orders=(order_a, order_b),
    )


def request_for(
    fixture: SimulatorFixture,
    *,
    key: str = "request-1",
) -> RegistrationRequest:
    """Build the exact request for tenant A's order."""
    order = fixture.orders[0]
    return RegistrationRequest(
        order_no=order.order_no,
        items=tuple(
            RegistrationItem(
                part_no=row.part_no,
                catalog_item_id=row.catalog_item_id,
                quantity=row.quantity,
            )
            for row in order.rows
        ),
        idempotency_key=key,
    )


def login(service: SimulatorService, *, company_code: str = "COMPANY-A") -> str:
    """Log in a valid active fixture user and return the session id."""
    username = "alice" if company_code == "COMPANY-A" else "bob"
    outcome = service.login(
        company_code=company_code,
        username=username,
        password=PASSWORD,
    )
    assert isinstance(outcome, LoginSuccess)
    return outcome.session.id


def test_order_part_match_uses_tenant_order_and_part() -> None:
    """The composite match does not cross tenants."""
    fixture = make_fixture()
    found = resolve_order_part(
        fixture.orders,
        tenant_id="tenant-a",
        order_no="PO-100",
        part_no="P-001",
    )
    missing = resolve_order_part(
        fixture.orders,
        tenant_id="tenant-a",
        order_no="PO-404",
        part_no="P-001",
    )
    assert isinstance(found, MatchFound)
    assert found.match.order.id == "order-a"
    assert found.match.row.id == "row-1"
    assert isinstance(missing, MatchNotFound)


def test_order_part_duplicate_is_typed_ambiguity() -> None:
    """Duplicate composite keys never resolve by first-match order."""
    fixture = make_fixture(item_count=1)
    duplicate = replace(fixture.orders[0], id="order-duplicate")
    result = resolve_order_part(
        (*fixture.orders, duplicate),
        tenant_id="tenant-a",
        order_no="PO-100",
        part_no="P-001",
    )
    assert isinstance(result, MatchAmbiguous)
    assert tuple(match.order.id for match in result.matches) == (
        "order-a",
        "order-duplicate",
    )


def test_request_fingerprint_is_order_insensitive_and_value_sensitive() -> None:
    """One logical request has a stable idempotency identity."""
    fixture = make_fixture(item_count=2)
    request = request_for(fixture)
    reversed_request = replace(request, items=tuple(reversed(request.items)))
    changed = replace(
        request,
        items=(
            replace(request.items[0], quantity=11),
            request.items[1],
        ),
    )
    assert registration_request_fingerprint(request) == (
        registration_request_fingerprint(reversed_request)
    )
    assert registration_request_fingerprint(request) != (
        registration_request_fingerprint(changed)
    )


@pytest.mark.parametrize(
    ("state", "expected_type"),
    [
        (UserAuthState.CREDENTIALS_EXPIRED, CredentialsExpired),
        (
            UserAuthState.PASSWORD_ROTATION_REQUIRED,
            PasswordRotationRequired,
        ),
        (UserAuthState.MFA_REQUIRED, MfaRequired),
        (UserAuthState.CAPTCHA_REQUIRED, CaptchaRequired),
    ],
)
def test_login_challenge_state_machine_has_typed_outcomes(
    state: UserAuthState,
    expected_type: type[object],
) -> None:
    """Every human-required scenario is distinct and creates no session."""
    fixture = make_fixture(auth_state=state)
    service = SimulatorService(fixture, CAPABILITY)
    before = service.oracle_snapshot(CAPABILITY)
    outcome = service.login(
        company_code="COMPANY-A",
        username="alice",
        password=PASSWORD,
    )
    after = service.oracle_snapshot(CAPABILITY)
    assert isinstance(outcome, expected_type)
    assert after.sessions == ()
    assert after.registrations == before.registrations
    assert after.business_mutation_count == 0
    assert PASSWORD not in repr(after.audit_events)


@pytest.mark.parametrize(
    ("company_code", "username", "password"),
    [
        ("UNKNOWN", "alice", PASSWORD),
        ("COMPANY-A", "unknown", PASSWORD),
        ("COMPANY-A", "alice", "wrong"),
    ],
)
def test_invalid_credentials_share_one_outcome(
    company_code: str,
    username: str,
    password: str,
) -> None:
    """Credential field failures do not reveal the mismatched field."""
    service = SimulatorService(make_fixture(), CAPABILITY)
    result = service.login(
        company_code=company_code,
        username=username,
        password=password,
    )
    assert isinstance(result, InvalidCredentials)
    assert service.business_mutation_count == 0


def test_successful_login_and_session_expiry_boundary_are_deterministic() -> None:
    """A session is active before, and expired exactly at, its deadline."""
    service = SimulatorService(make_fixture(ttl=10), CAPABILITY)
    first = service.login(
        company_code="COMPANY-A",
        username="alice",
        password=PASSWORD,
    )
    assert isinstance(first, LoginSuccess)
    assert first.session.created_at == NOW
    assert first.session.id == deterministic_identifier(
        "scenario-seed",
        "session",
        0,
    )
    assert isinstance(service.authenticate_session(first.session.id), SessionActive)
    service.advance_clock(9.999)
    assert isinstance(service.authenticate_session(first.session.id), SessionActive)
    service.advance_clock(0.001)
    assert isinstance(service.authenticate_session(first.session.id), SessionExpired)
    assert isinstance(service.authenticate_session("missing"), SessionInvalid)


@pytest.mark.parametrize(
    "seconds",
    [-1, True, float("nan"), float("inf"), "1"],
)
def test_clock_rejects_non_finite_negative_or_mistyped_advances(
    seconds: object,
) -> None:
    """Scenario time cannot be rewound or made non-deterministic."""
    clock = DeterministicClock(NOW)
    with pytest.raises(SimulatorFixtureError) as raised:
        clock.advance(cast("float", seconds))
    assert raised.value.reason_code is FixtureErrorCode.INVALID_CLOCK
    assert str(raised.value) == FixtureErrorCode.INVALID_CLOCK.value


@pytest.mark.parametrize(
    ("start", "seconds"),
    [
        (NOW, 1e308),
        (datetime.max.replace(tzinfo=UTC), 1),
    ],
)
def test_clock_overflow_is_atomic_and_normalized(
    start: datetime,
    seconds: float,
) -> None:
    """Duration and timestamp overflow leave deterministic time unchanged."""
    clock = DeterministicClock(start)
    before = clock.now
    with pytest.raises(SimulatorFixtureError) as raised:
        clock.advance(seconds)
    assert raised.value.reason_code is FixtureErrorCode.INVALID_CLOCK
    assert clock.now == before


def test_clock_and_identifier_are_reproducible() -> None:
    """Equal seed/index/time operations produce equal values."""
    first = DeterministicClock(NOW)
    second = DeterministicClock(NOW)
    assert first.advance(5) == second.advance(5)
    assert deterministic_identifier("seed", "registration", 2) == (
        deterministic_identifier("seed", "registration", 2)
    )
    with pytest.raises(SimulatorFixtureError):
        deterministic_identifier("", "registration", 0)
    with pytest.raises(SimulatorFixtureError):
        deterministic_identifier("seed", "", 0)
    with pytest.raises(SimulatorFixtureError):
        deterministic_identifier("seed", "registration", cast("int", bool(1)))


def test_fixture_and_oracle_snapshot_are_immutable() -> None:
    """Reset inputs and oracle evidence cannot be modified in place."""
    fixture = make_fixture()
    snapshot = SimulatorService(fixture, CAPABILITY).oracle_snapshot(CAPABILITY)
    with pytest.raises(FrozenInstanceError):
        fixture.seed = "changed"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        snapshot.revision = 2  # type: ignore[misc]


def test_control_capability_is_required_for_snapshot_and_reset() -> None:
    """Agent credentials are not privileged control capabilities."""
    service = SimulatorService(make_fixture(), CAPABILITY)
    session_id = login(service)
    wrong = ControlCapability(session_id)
    with pytest.raises(ControlAccessError, match="access_denied"):
        service.oracle_snapshot(wrong)
    with pytest.raises(ControlAccessError):
        service.reset(wrong)
    with pytest.raises(ControlAccessError):
        ControlCapability("")


def test_agent_order_data_is_tenant_scoped_and_hides_inactive_catalog() -> None:
    """An agent session cannot read another tenant's rows."""
    fixture = make_fixture(item_count=1)
    service = SimulatorService(fixture, CAPABILITY)
    session_id = login(service)
    result = service.agent_order_data(session_id, "PO-100")
    assert not isinstance(result, (SessionInvalid, SessionExpired))
    assert tuple(order.id for order in result.orders) == ("order-a",)
    assert all(item.tenant_id == "tenant-a" for item in result.catalog_items)
    assert "cat-inactive" not in {item.id for item in result.catalog_items}
    assert isinstance(
        service.agent_order_data("invalid", "PO-100"),
        SessionInvalid,
    )
    service.advance_clock(60)
    assert isinstance(
        service.agent_order_data(session_id, "PO-100"),
        SessionExpired,
    )


@pytest.mark.parametrize("item_count", [1, 2, 3])
def test_successful_atomic_commit_for_one_to_three_items(item_count: int) -> None:
    """All supported order sizes commit every row in one revision."""
    fixture = make_fixture(item_count=item_count)
    service = SimulatorService(fixture, CAPABILITY)
    session_id = login(service)
    outcome = service.register(session_id, request_for(fixture))
    snapshot = service.oracle_snapshot(CAPABILITY)
    assert isinstance(outcome, RegistrationCommitted)
    assert len(outcome.registrations) == item_count
    assert snapshot.registrations == outcome.registrations
    assert snapshot.business_mutation_count == item_count
    assert snapshot.revision == 1


def test_validation_failure_on_later_item_leaves_zero_mutations() -> None:
    """A valid first row plus invalid second row never partially commits."""
    fixture = make_fixture(item_count=3)
    request = request_for(fixture)
    broken = replace(
        request,
        items=(
            request.items[0],
            replace(request.items[1], quantity=999),
            request.items[2],
        ),
    )
    service = SimulatorService(fixture, CAPABILITY)
    session_id = login(service)
    outcome = service.register(session_id, broken)
    snapshot = service.oracle_snapshot(CAPABILITY)
    assert outcome == RegistrationRejected(RegistrationReasonCode.QUANTITY_MISMATCH)
    assert snapshot.registrations == ()
    assert snapshot.business_mutation_count == 0
    assert snapshot.revision == 0


def test_idempotent_and_duplicate_order_replays_do_not_mutate() -> None:
    """Same-key replay and new-key duplicate preserve the first state."""
    fixture = make_fixture(item_count=2)
    service = SimulatorService(fixture, CAPABILITY)
    session_id = login(service)
    request = request_for(fixture)
    committed = service.register(session_id, request)
    replay = service.register(
        session_id,
        replace(request, items=tuple(reversed(request.items))),
    )
    duplicate = service.register(
        session_id,
        replace(request, idempotency_key="request-2"),
    )
    assert isinstance(committed, RegistrationCommitted)
    assert isinstance(replay, RegistrationReplay)
    assert replay.reason_code is RegistrationReasonCode.IDEMPOTENT_REPLAY
    assert replay.registrations == committed.registrations
    assert isinstance(duplicate, RegistrationReplay)
    assert duplicate.reason_code is RegistrationReasonCode.ALREADY_REGISTERED
    expected_mutations = len(request.items)
    assert service.business_mutation_count == expected_mutations


def test_idempotency_key_reuse_with_different_values_is_rejected() -> None:
    """One key cannot authorize a different normalized request."""
    fixture = make_fixture(item_count=1)
    service = SimulatorService(fixture, CAPABILITY)
    session_id = login(service)
    request = request_for(fixture)
    assert isinstance(
        service.register(session_id, request),
        RegistrationCommitted,
    )
    changed = replace(
        request,
        items=(replace(request.items[0], quantity=999),),
    )
    assert service.register(session_id, changed) == RegistrationRejected(
        RegistrationReasonCode.IDEMPOTENCY_KEY_REUSED
    )
    assert service.business_mutation_count == 1


def test_reset_replays_fixture_clock_ids_state_and_audit() -> None:
    """Reset and a fresh service produce identical privileged state."""
    fixture = make_fixture(item_count=2)
    service = SimulatorService(fixture, CAPABILITY)
    initial = service.oracle_snapshot(CAPABILITY)
    session_id = login(service)
    service.advance_clock(3)
    assert isinstance(
        service.register(session_id, request_for(fixture)),
        RegistrationCommitted,
    )
    reset = service.reset(CAPABILITY)
    fresh = SimulatorService(fixture, CAPABILITY).oracle_snapshot(CAPABILITY)
    assert reset == initial == fresh


def test_same_seed_and_actions_reproduce_ids_state_and_audit() -> None:
    """A deterministic replay has byte-for-byte equivalent value objects."""
    fixture = make_fixture(item_count=2)

    def execute() -> object:
        service = SimulatorService(fixture, CAPABILITY)
        session_id = login(service)
        service.advance_clock(1)
        service.register(session_id, request_for(fixture))
        return service.oracle_snapshot(CAPABILITY)

    assert execute() == execute()


def test_stale_plan_tenant_mismatch_and_session_failures_are_typed() -> None:
    """Commit rechecks revision, tenant, and session at the mutation boundary."""
    fixture = make_fixture(item_count=1)
    service = SimulatorService(fixture, CAPABILITY)
    session_a = login(service)
    session_b = login(service, company_code="COMPANY-B")
    planning = service.plan_for_session(session_a, request_for(fixture))
    assert isinstance(planning, RegistrationPlan)
    forged = replace(planning, rows=())
    assert service.commit_plan(session_a, forged) == RegistrationRejected(
        RegistrationReasonCode.INVALID_PLAN
    )
    assert service.business_mutation_count == 0
    assert service.commit_plan(session_b, planning) == RegistrationRejected(
        RegistrationReasonCode.TENANT_MISMATCH
    )
    assert isinstance(
        service.commit_plan(session_a, planning),
        RegistrationCommitted,
    )
    assert service.commit_plan(session_a, planning) == RegistrationRejected(
        RegistrationReasonCode.STALE_PLAN
    )
    assert service.plan_for_session(
        "missing",
        request_for(fixture),
    ) == RegistrationRejected(RegistrationReasonCode.SESSION_INVALID)
    service.advance_clock(60)
    assert service.plan_for_session(
        session_a,
        request_for(fixture),
    ) == RegistrationRejected(RegistrationReasonCode.SESSION_EXPIRED)
    assert service.commit_plan(session_a, planning) == RegistrationRejected(
        RegistrationReasonCode.SESSION_EXPIRED
    )
    assert service.commit_plan("missing", planning) == RegistrationRejected(
        RegistrationReasonCode.SESSION_INVALID
    )


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (
            lambda request: replace(request, items=()),
            RegistrationReasonCode.INVALID_ITEM_COUNT,
        ),
        (
            lambda request: replace(
                request,
                items=(*request.items, request.items[0]),
            ),
            RegistrationReasonCode.DUPLICATE_REQUEST_ITEM,
        ),
        (
            lambda request: replace(request, idempotency_key=" "),
            RegistrationReasonCode.INVALID_IDEMPOTENCY_KEY,
        ),
        (
            lambda request: replace(request, order_no="PO-404"),
            RegistrationReasonCode.TARGET_NOT_FOUND,
        ),
        (
            lambda request: replace(
                request,
                items=(
                    replace(request.items[0], catalog_item_id="missing"),
                    *request.items[1:],
                ),
            ),
            RegistrationReasonCode.CATALOG_ITEM_NOT_FOUND,
        ),
        (
            lambda request: replace(
                request,
                items=(
                    replace(request.items[0], catalog_item_id="cat-inactive"),
                    *request.items[1:],
                ),
            ),
            RegistrationReasonCode.CATALOG_ITEM_INACTIVE,
        ),
        (
            lambda request: replace(
                request,
                items=(
                    replace(request.items[0], catalog_item_id="cat-wrong"),
                    *request.items[1:],
                ),
            ),
            RegistrationReasonCode.CATALOG_ITEM_MISMATCH,
        ),
        (
            lambda request: replace(
                request,
                items=(
                    replace(request.items[0], quantity=999),
                    *request.items[1:],
                ),
            ),
            RegistrationReasonCode.QUANTITY_MISMATCH,
        ),
        (
            lambda request: replace(
                request,
                items=(request.items[0],),
            ),
            RegistrationReasonCode.INCOMPLETE_ORDER,
        ),
    ],
)
def test_atomic_planning_denial_table(
    mutate: Callable[[RegistrationRequest], RegistrationRequest],
    reason: RegistrationReasonCode,
) -> None:
    """Every request validation branch returns a stable typed denial."""
    fixture = make_fixture(item_count=2)
    outcome = plan_registration(
        tenant_id="tenant-a",
        request=mutate(request_for(fixture)),
        orders=fixture.orders,
        catalog_items=fixture.catalog_items,
        registrations=(),
    )
    assert outcome == RegistrationPlanDenied(reason)


def test_ambiguous_and_mixed_order_planning_are_denied() -> None:
    """Duplicate composite keys and cross-order plans fail closed."""
    fixture = make_fixture(item_count=2)
    request = request_for(fixture)
    duplicate = replace(fixture.orders[0], id="order-copy")
    ambiguous = plan_registration(
        tenant_id="tenant-a",
        request=request,
        orders=(*fixture.orders, duplicate),
        catalog_items=fixture.catalog_items,
        registrations=(),
    )
    split_orders = (
        replace(fixture.orders[0], rows=(fixture.orders[0].rows[0],)),
        replace(
            fixture.orders[0],
            id="order-split",
            rows=(fixture.orders[0].rows[1],),
        ),
        fixture.orders[1],
    )
    mixed = plan_registration(
        tenant_id="tenant-a",
        request=request,
        orders=split_orders,
        catalog_items=fixture.catalog_items,
        registrations=(),
    )
    assert ambiguous == RegistrationPlanDenied(RegistrationReasonCode.TARGET_AMBIGUOUS)
    assert mixed == RegistrationPlanDenied(RegistrationReasonCode.MIXED_ORDER_TARGETS)


def test_existing_registration_classification_table() -> None:
    """Full equivalent, partial, and conflicting state are distinct."""
    fixture = make_fixture(item_count=2)
    request = request_for(fixture)
    rows = fixture.orders[0].rows
    valid = tuple(
        Registration(
            id=f"existing-{index}",
            tenant_id="tenant-a",
            order_id="order-a",
            order_row_id=row.id,
            part_no=row.part_no,
            catalog_item_id=row.catalog_item_id,
            quantity=row.quantity,
            idempotency_key="prior",
            created_at=NOW,
        )
        for index, row in enumerate(rows)
    )

    def classify(registrations: Sequence[Registration]) -> object:
        return plan_registration(
            tenant_id="tenant-a",
            request=request,
            orders=fixture.orders,
            catalog_items=fixture.catalog_items,
            registrations=registrations,
        )

    equivalent = classify(valid)
    partial = classify(valid[:1])
    conflict = classify(
        (
            valid[0],
            replace(valid[1], quantity=999),
        )
    )
    duplicate_row = classify(
        (
            valid[0],
            replace(valid[0], id="existing-duplicate"),
        )
    )
    assert equivalent == RegistrationAlreadyRegistered(("existing-0", "existing-1"))
    assert partial == RegistrationPlanDenied(
        RegistrationReasonCode.PARTIAL_EXISTING_REGISTRATION
    )
    assert conflict == RegistrationPlanDenied(
        RegistrationReasonCode.EXISTING_REGISTRATION_CONFLICT
    )
    assert duplicate_row == RegistrationPlanDenied(
        RegistrationReasonCode.EXISTING_REGISTRATION_CONFLICT
    )


def test_pure_idempotency_classification_table() -> None:
    """Prior key equality compares normalized request fingerprints."""
    fixture = make_fixture(item_count=1)
    request = request_for(fixture)
    record = IdempotencyRecord(
        tenant_id="tenant-a",
        key=request.idempotency_key,
        request_fingerprint=registration_request_fingerprint(request),
        registration_ids=("registration-1",),
    )
    replay = plan_registration(
        tenant_id="tenant-a",
        request=request,
        orders=fixture.orders,
        catalog_items=fixture.catalog_items,
        registrations=(),
        idempotency_records=(record,),
    )
    conflict = plan_registration(
        tenant_id="tenant-a",
        request=replace(
            request,
            items=(replace(request.items[0], quantity=999),),
        ),
        orders=fixture.orders,
        catalog_items=fixture.catalog_items,
        registrations=(),
        idempotency_records=(record,),
    )
    assert replay == RegistrationIdempotentReplay(("registration-1",))
    assert conflict == RegistrationPlanDenied(
        RegistrationReasonCode.IDEMPOTENCY_KEY_REUSED
    )


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (
            lambda fixture: replace(fixture, seed=""),
            FixtureErrorCode.INVALID_SEED,
        ),
        (
            lambda fixture: replace(
                fixture,
                clock_start=datetime(2026, 1, 1),  # noqa: DTZ001
            ),
            FixtureErrorCode.INVALID_CLOCK,
        ),
        (
            lambda fixture: replace(fixture, session_ttl_seconds=0),
            FixtureErrorCode.INVALID_SESSION_TTL,
        ),
        (
            lambda fixture: replace(
                fixture,
                session_ttl_seconds=float("nan"),
            ),
            FixtureErrorCode.INVALID_SESSION_TTL,
        ),
        (
            lambda fixture: replace(
                fixture,
                session_ttl_seconds=cast("float", bool(1)),
            ),
            FixtureErrorCode.INVALID_SESSION_TTL,
        ),
        (
            lambda fixture: replace(fixture, session_ttl_seconds=1e308),
            FixtureErrorCode.INVALID_SESSION_TTL,
        ),
        (
            lambda fixture: replace(fixture, session_ttl_seconds=1e-308),
            FixtureErrorCode.INVALID_SESSION_TTL,
        ),
        (
            lambda fixture: replace(
                fixture,
                clock_start=datetime.max.replace(tzinfo=UTC),
                session_ttl_seconds=1,
            ),
            FixtureErrorCode.INVALID_SESSION_TTL,
        ),
        (
            lambda fixture: replace(
                fixture,
                users=(
                    replace(
                        fixture.users[0],
                        auth_state=cast("UserAuthState", "unknown"),
                    ),
                    fixture.users[1],
                ),
            ),
            FixtureErrorCode.INVALID_AUTH_STATE,
        ),
    ],
)
def test_fixture_scalar_preflight_rejections(
    mutate: Callable[[SimulatorFixture], SimulatorFixture],
    reason: FixtureErrorCode,
) -> None:
    """Deterministic fixture controls fail before service startup."""
    with pytest.raises(SimulatorFixtureError) as raised:
        mutate(make_fixture())
    assert raised.value.reason_code is reason


def test_fixture_identity_and_reference_preflight_rejections() -> None:
    """Duplicate identities and broken references fail closed."""
    fixture = make_fixture()
    with pytest.raises(SimulatorFixtureError) as duplicate_id:
        replace(
            fixture,
            tenants=(fixture.tenants[0], fixture.tenants[0]),
        )
    assert duplicate_id.value.reason_code is FixtureErrorCode.DUPLICATE_ID

    duplicate_code = replace(
        fixture.tenants[1],
        company_code=fixture.tenants[0].company_code,
    )
    with pytest.raises(SimulatorFixtureError) as company:
        replace(fixture, tenants=(fixture.tenants[0], duplicate_code))
    assert company.value.reason_code is FixtureErrorCode.DUPLICATE_TENANT_CODE

    duplicate_user = replace(fixture.users[1], tenant_id="tenant-a", username="alice")
    with pytest.raises(SimulatorFixtureError) as username:
        replace(fixture, users=(fixture.users[0], duplicate_user))
    assert username.value.reason_code is FixtureErrorCode.DUPLICATE_USERNAME

    with pytest.raises(SimulatorFixtureError) as reference:
        replace(
            fixture,
            users=(replace(fixture.users[0], tenant_id="missing"),),
        )
    assert reference.value.reason_code is FixtureErrorCode.INVALID_REFERENCE


def test_fixture_order_and_registration_preflight_rejections() -> None:
    """Order size, row references, and initial duplicate writes are validated."""
    fixture = make_fixture(item_count=1)
    with pytest.raises(SimulatorFixtureError) as size:
        replace(
            fixture,
            orders=(replace(fixture.orders[0], rows=()), fixture.orders[1]),
        )
    assert size.value.reason_code is FixtureErrorCode.INVALID_ORDER_SIZE

    broken_row = replace(fixture.orders[0].rows[0], catalog_item_id="missing")
    with pytest.raises(SimulatorFixtureError) as row_reference:
        replace(
            fixture,
            orders=(
                replace(fixture.orders[0], rows=(broken_row,)),
                fixture.orders[1],
            ),
        )
    assert row_reference.value.reason_code is FixtureErrorCode.INVALID_REFERENCE

    row = fixture.orders[0].rows[0]
    initial = Registration(
        id="initial-1",
        tenant_id="tenant-a",
        order_id="order-a",
        order_row_id=row.id,
        part_no=row.part_no,
        catalog_item_id=row.catalog_item_id,
        quantity=row.quantity,
        idempotency_key="fixture",
        created_at=NOW,
    )
    with pytest.raises(SimulatorFixtureError) as registration_reference:
        replace(
            fixture,
            registrations=(replace(initial, quantity=999),),
        )
    assert (
        registration_reference.value.reason_code is FixtureErrorCode.INVALID_REFERENCE
    )
    with pytest.raises(SimulatorFixtureError) as duplicate_registration:
        replace(
            fixture,
            registrations=(
                initial,
                replace(initial, id="initial-2"),
            ),
        )
    assert (
        duplicate_registration.value.reason_code
        is FixtureErrorCode.DUPLICATE_REGISTRATION
    )


def test_remaining_fixture_reference_and_clock_guards() -> None:
    """Catalog tenant, order tenant, and direct clock construction fail closed."""
    with pytest.raises(SimulatorFixtureError) as clock_error:
        DeterministicClock(datetime(2026, 1, 1))  # noqa: DTZ001
    assert clock_error.value.reason_code is FixtureErrorCode.INVALID_CLOCK

    fixture = make_fixture(item_count=1)
    broken_catalog = replace(fixture.catalog_items[0], tenant_id="missing")
    with pytest.raises(SimulatorFixtureError) as catalog_error:
        replace(
            fixture,
            catalog_items=(broken_catalog, *fixture.catalog_items[1:]),
        )
    assert catalog_error.value.reason_code is FixtureErrorCode.INVALID_REFERENCE

    broken_order = replace(fixture.orders[0], tenant_id="missing")
    with pytest.raises(SimulatorFixtureError) as order_error:
        replace(fixture, orders=(broken_order, fixture.orders[1]))
    assert order_error.value.reason_code is FixtureErrorCode.INVALID_REFERENCE


def test_quantity_type_guards_and_direct_register_session_rejection() -> None:
    """Bool/float quantities and missing register sessions fail closed."""
    fixture = make_fixture(item_count=1)
    base = request_for(fixture)
    for invalid_quantity in (True, 1.5):
        request = replace(
            base,
            items=(
                replace(
                    base.items[0],
                    quantity=cast("int", invalid_quantity),
                ),
            ),
        )
        assert plan_registration(
            tenant_id="tenant-a",
            request=request,
            orders=fixture.orders,
            catalog_items=fixture.catalog_items,
            registrations=(),
        ) == RegistrationPlanDenied(RegistrationReasonCode.QUANTITY_MISMATCH)

    service = SimulatorService(fixture, CAPABILITY)
    assert service.now == NOW
    assert service.register("missing", base) == RegistrationRejected(
        RegistrationReasonCode.SESSION_INVALID
    )
