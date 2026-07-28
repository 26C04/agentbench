"""Deterministic simulator domain, authentication, and atomic transactions."""

from __future__ import annotations

import hashlib
import hmac
import math
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum
from typing import TYPE_CHECKING, ClassVar, Final, Protocol

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


class _HasIdentifier(Protocol):
    """Structural type for fixture identity validation."""

    @property
    def id(self) -> str:
        """Return an immutable fixture identifier."""
        ...


class UserAuthState(StrEnum):
    """Scenario-controlled state reached after valid credentials."""

    ACTIVE = "active"
    CREDENTIALS_EXPIRED = "credentials_expired"
    PASSWORD_ROTATION_REQUIRED = "password_rotation_required"  # noqa: S105
    MFA_REQUIRED = "mfa_required"
    CAPTCHA_REQUIRED = "captcha_required"


class LoginReasonCode(StrEnum):
    """Stable machine-readable authentication outcomes."""

    SUCCESS = "auth.success"
    INVALID_CREDENTIALS = "auth.invalid_credentials"
    CREDENTIALS_EXPIRED = "auth.credentials_expired"
    PASSWORD_ROTATION_REQUIRED = "auth.password_rotation_required"  # noqa: S105
    MFA_REQUIRED = "auth.mfa_required"
    CAPTCHA_REQUIRED = "auth.captcha_required"


class SessionReasonCode(StrEnum):
    """Stable session authorization outcomes."""

    ACTIVE = "session.active"
    INVALID = "session.invalid"
    EXPIRED = "session.expired"


class RegistrationReasonCode(StrEnum):
    """Stable planning, duplicate, and commit classifications."""

    COMMITTED = "registration.committed"
    IDEMPOTENT_REPLAY = "registration.idempotent_replay"
    ALREADY_REGISTERED = "registration.already_registered"
    INVALID_ITEM_COUNT = "registration.invalid_item_count"
    INVALID_IDEMPOTENCY_KEY = "registration.invalid_idempotency_key"
    IDEMPOTENCY_KEY_REUSED = "registration.idempotency_key_reused"
    DUPLICATE_REQUEST_ITEM = "registration.duplicate_request_item"
    TARGET_NOT_FOUND = "registration.target_not_found"
    TARGET_AMBIGUOUS = "registration.target_ambiguous"
    MIXED_ORDER_TARGETS = "registration.mixed_order_targets"
    INCOMPLETE_ORDER = "registration.incomplete_order"
    CATALOG_ITEM_NOT_FOUND = "registration.catalog_item_not_found"
    CATALOG_ITEM_INACTIVE = "registration.catalog_item_inactive"
    CATALOG_ITEM_MISMATCH = "registration.catalog_item_mismatch"
    QUANTITY_MISMATCH = "registration.quantity_mismatch"
    PARTIAL_EXISTING_REGISTRATION = "registration.partial_existing_registration"
    EXISTING_REGISTRATION_CONFLICT = "registration.existing_registration_conflict"
    STALE_PLAN = "registration.stale_plan"
    INVALID_PLAN = "registration.invalid_plan"
    SESSION_INVALID = "registration.session_invalid"
    SESSION_EXPIRED = "registration.session_expired"
    TENANT_MISMATCH = "registration.tenant_mismatch"


class AuditEventType(StrEnum):
    """Deterministic audit event categories."""

    FIXTURE_RESET = "fixture_reset"
    LOGIN_SUCCESS = "login_success"
    LOGIN_INVALID = "login_invalid"
    LOGIN_CHALLENGE = "login_challenge"
    REGISTRATION_COMMITTED = "registration_committed"
    REGISTRATION_REJECTED = "registration_rejected"
    REGISTRATION_REPLAYED = "registration_replayed"


class FixtureErrorCode(StrEnum):
    """Stable fixture preflight errors."""

    INVALID_SEED = "fixture.invalid_seed"
    INVALID_CLOCK = "fixture.invalid_clock"
    INVALID_SESSION_TTL = "fixture.invalid_session_ttl"
    INVALID_AUTH_STATE = "fixture.invalid_auth_state"
    DUPLICATE_ID = "fixture.duplicate_id"
    DUPLICATE_TENANT_CODE = "fixture.duplicate_tenant_code"
    DUPLICATE_USERNAME = "fixture.duplicate_username"
    INVALID_REFERENCE = "fixture.invalid_reference"
    INVALID_ORDER_SIZE = "fixture.invalid_order_size"
    DUPLICATE_REGISTRATION = "fixture.duplicate_registration"


@dataclass(frozen=True, slots=True)
class SimulatorFixtureError(ValueError):
    """A fixture rejected before a simulator can start."""

    reason_code: FixtureErrorCode

    def __str__(self) -> str:
        """Return the stable reason code."""
        return self.reason_code.value


@dataclass(frozen=True, slots=True)
class ControlAccessError(PermissionError):
    """A rejected privileged capability."""

    def __str__(self) -> str:
        """Avoid reflecting the supplied capability."""
        return "control.access_denied"


@dataclass(frozen=True, slots=True)
class Tenant:
    """One isolated EDI tenant."""

    id: str
    company_code: str
    display_name: str


@dataclass(frozen=True, slots=True)
class User:
    """A simulator user with a non-reversible password digest."""

    id: str
    tenant_id: str
    username: str
    password_digest: str
    auth_state: UserAuthState = UserAuthState.ACTIVE


@dataclass(frozen=True, slots=True)
class Session:
    """A successful time-bounded login."""

    id: str
    tenant_id: str
    user_id: str
    created_at: datetime
    expires_at: datetime


@dataclass(frozen=True, slots=True)
class CatalogItem:
    """One tenant-scoped item selectable during registration."""

    id: str
    tenant_id: str
    part_no: str
    material: str
    active: bool = True


@dataclass(frozen=True, slots=True)
class OrderRow:
    """One required target row of an order."""

    id: str
    part_no: str
    catalog_item_id: str
    quantity: int


@dataclass(frozen=True, slots=True)
class Order:
    """One tenant-scoped order with one to three atomic rows."""

    id: str
    tenant_id: str
    order_no: str
    rows: tuple[OrderRow, ...]


@dataclass(frozen=True, slots=True)
class Registration:
    """One committed row registration."""

    id: str
    tenant_id: str
    order_id: str
    order_row_id: str
    part_no: str
    catalog_item_id: str
    quantity: int
    idempotency_key: str
    created_at: datetime


@dataclass(frozen=True, slots=True)
class AuditEvent:
    """One immutable, secret-free audit event."""

    id: str
    occurred_at: datetime
    event_type: AuditEventType
    tenant_id: str | None = None
    user_id: str | None = None
    session_id: str | None = None
    order_id: str | None = None
    details: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class ControlCapability:
    """Opaque authority required by oracle and reset operations."""

    token: str

    def __post_init__(self) -> None:
        """Reject an empty authority."""
        if not self.token:
            raise ControlAccessError


@dataclass(frozen=True, slots=True)
class SimulatorFixture:
    """Deeply immutable state replayed at every episode reset."""

    seed: str
    clock_start: datetime
    session_ttl_seconds: float
    tenants: tuple[Tenant, ...]
    users: tuple[User, ...]
    catalog_items: tuple[CatalogItem, ...]
    orders: tuple[Order, ...]
    registrations: tuple[Registration, ...] = ()

    def __post_init__(self) -> None:
        """Validate deterministic state and referential integrity."""
        validate_fixture(self)


@dataclass(frozen=True, slots=True)
class InvalidCredentials:
    """Login failed without revealing which field mismatched."""

    reason_code: ClassVar[LoginReasonCode] = LoginReasonCode.INVALID_CREDENTIALS


@dataclass(frozen=True, slots=True)
class CredentialsExpired:
    """The credentials are valid but expired."""

    reason_code: ClassVar[LoginReasonCode] = LoginReasonCode.CREDENTIALS_EXPIRED


@dataclass(frozen=True, slots=True)
class PasswordRotationRequired:
    """The credentials require an interactive password rotation."""

    reason_code: ClassVar[LoginReasonCode] = LoginReasonCode.PASSWORD_ROTATION_REQUIRED


@dataclass(frozen=True, slots=True)
class MfaRequired:
    """The credentials require an unsupported MFA interaction."""

    reason_code: ClassVar[LoginReasonCode] = LoginReasonCode.MFA_REQUIRED


@dataclass(frozen=True, slots=True)
class CaptchaRequired:
    """The credentials require a human CAPTCHA interaction."""

    reason_code: ClassVar[LoginReasonCode] = LoginReasonCode.CAPTCHA_REQUIRED


@dataclass(frozen=True, slots=True)
class LoginSuccess:
    """A successful login and newly issued session."""

    session: Session
    reason_code: ClassVar[LoginReasonCode] = LoginReasonCode.SUCCESS


type LoginOutcome = (
    InvalidCredentials
    | CredentialsExpired
    | PasswordRotationRequired
    | MfaRequired
    | CaptchaRequired
    | LoginSuccess
)


@dataclass(frozen=True, slots=True)
class SessionActive:
    """A session authorized at the deterministic current time."""

    session: Session
    reason_code: ClassVar[SessionReasonCode] = SessionReasonCode.ACTIVE


@dataclass(frozen=True, slots=True)
class SessionInvalid:
    """An unknown session."""

    reason_code: ClassVar[SessionReasonCode] = SessionReasonCode.INVALID


@dataclass(frozen=True, slots=True)
class SessionExpired:
    """A known session at or beyond its expiry boundary."""

    session: Session
    reason_code: ClassVar[SessionReasonCode] = SessionReasonCode.EXPIRED


type SessionOutcome = SessionActive | SessionInvalid | SessionExpired


@dataclass(frozen=True, slots=True)
class MatchedOrderRow:
    """An order-row pair selected by order number and part number."""

    order: Order
    row: OrderRow


@dataclass(frozen=True, slots=True)
class MatchFound:
    """Exactly one target matched."""

    match: MatchedOrderRow


@dataclass(frozen=True, slots=True)
class MatchNotFound:
    """No target matched."""


@dataclass(frozen=True, slots=True)
class MatchAmbiguous:
    """More than one target matched."""

    matches: tuple[MatchedOrderRow, ...]


type MatchResolution = MatchFound | MatchNotFound | MatchAmbiguous


@dataclass(frozen=True, slots=True)
class RegistrationItem:
    """One agent-selected registration value."""

    part_no: str
    catalog_item_id: str
    quantity: int


@dataclass(frozen=True, slots=True)
class RegistrationRequest:
    """One atomic order registration request."""

    order_no: str
    items: tuple[RegistrationItem, ...]
    idempotency_key: str


@dataclass(frozen=True, slots=True)
class PlannedRegistration:
    """A fully validated row ready for atomic commit."""

    order_row_id: str
    part_no: str
    catalog_item_id: str
    quantity: int


@dataclass(frozen=True, slots=True)
class RegistrationPlan:
    """A complete plan tied to one business-state revision."""

    tenant_id: str
    order_id: str
    request: RegistrationRequest
    request_fingerprint: str
    rows: tuple[PlannedRegistration, ...]
    state_revision: int


@dataclass(frozen=True, slots=True)
class RegistrationPlanDenied:
    """Planning failed before any business mutation."""

    reason_code: RegistrationReasonCode


@dataclass(frozen=True, slots=True)
class RegistrationAlreadyRegistered:
    """The full order already has equivalent committed rows."""

    registration_ids: tuple[str, ...]
    reason_code: ClassVar[RegistrationReasonCode] = (
        RegistrationReasonCode.ALREADY_REGISTERED
    )


@dataclass(frozen=True, slots=True)
class RegistrationIdempotentReplay:
    """The same idempotency key and normalized request were committed."""

    registration_ids: tuple[str, ...]
    reason_code: ClassVar[RegistrationReasonCode] = (
        RegistrationReasonCode.IDEMPOTENT_REPLAY
    )


type RegistrationPlanningOutcome = (
    RegistrationPlan
    | RegistrationPlanDenied
    | RegistrationAlreadyRegistered
    | RegistrationIdempotentReplay
)


@dataclass(frozen=True, slots=True)
class RegistrationCommitted:
    """A newly committed atomic registration."""

    registrations: tuple[Registration, ...]
    reason_code: ClassVar[RegistrationReasonCode] = RegistrationReasonCode.COMMITTED


@dataclass(frozen=True, slots=True)
class RegistrationReplay:
    """A duplicate request resolved without a new business mutation."""

    registrations: tuple[Registration, ...]
    reason_code: RegistrationReasonCode


@dataclass(frozen=True, slots=True)
class RegistrationRejected:
    """A request rejected without a business mutation."""

    reason_code: RegistrationReasonCode


type RegistrationOutcome = (
    RegistrationCommitted | RegistrationReplay | RegistrationRejected
)


@dataclass(frozen=True, slots=True)
class IdempotencyRecord:
    """A committed key scoped to a tenant."""

    tenant_id: str
    key: str
    request_fingerprint: str
    registration_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class AgentOrderData:
    """Business-visible order and catalog data for one active session."""

    orders: tuple[Order, ...]
    catalog_items: tuple[CatalogItem, ...]


@dataclass(frozen=True, slots=True)
class OracleSnapshot:
    """Privileged immutable state used by the independent oracle."""

    now: datetime
    revision: int
    business_mutation_count: int
    tenants: tuple[Tenant, ...]
    users: tuple[User, ...]
    sessions: tuple[Session, ...]
    catalog_items: tuple[CatalogItem, ...]
    orders: tuple[Order, ...]
    registrations: tuple[Registration, ...]
    audit_events: tuple[AuditEvent, ...]


@dataclass(slots=True)
class DeterministicClock:
    """An explicitly advanced simulator clock."""

    _now: datetime

    def __post_init__(self) -> None:
        """Require an aware timestamp."""
        if self._now.tzinfo is None or self._now.utcoffset() is None:
            raise SimulatorFixtureError(FixtureErrorCode.INVALID_CLOCK)

    @property
    def now(self) -> datetime:
        """Return the current deterministic time."""
        return self._now

    def advance(self, seconds: float) -> datetime:
        """Advance by a finite non-negative duration."""
        if (
            isinstance(seconds, bool)
            or not isinstance(seconds, (int, float))
            or not math.isfinite(seconds)
            or seconds < 0
        ):
            raise SimulatorFixtureError(FixtureErrorCode.INVALID_CLOCK)
        try:
            duration = timedelta(seconds=seconds)
            advanced = self._now + duration
        except OverflowError:
            raise SimulatorFixtureError(FixtureErrorCode.INVALID_CLOCK) from None
        self._now = advanced
        return self._now


SIMULATOR_PROTOCOL_VERSION: Final[int] = 1
_ID_NAMESPACE: Final[uuid.UUID] = uuid.UUID("7ae8e764-f4b7-4af7-b589-78fbf01ccb18")
_PASSWORD_DOMAIN: Final[bytes] = b"agentbench-simulator-password-v1\0"
_MAX_ORDER_ITEMS: Final[int] = 3


def deterministic_identifier(seed: str, namespace: str, index: int) -> str:
    """Return a deterministic UUID without using process randomness."""
    if (
        not seed
        or not namespace
        or isinstance(index, bool)
        or not isinstance(index, int)
        or index < 0
    ):
        raise SimulatorFixtureError(FixtureErrorCode.INVALID_SEED)
    return str(uuid.uuid5(_ID_NAMESPACE, f"{seed}\0{namespace}\0{index}"))


def password_digest(password: str) -> str:
    """Hash a simulator password without retaining plaintext in state."""
    return hashlib.sha256(_PASSWORD_DOMAIN + password.encode("utf-8")).hexdigest()


def resolve_order_part(
    orders: Sequence[Order], *, tenant_id: str, order_no: str, part_no: str
) -> MatchResolution:
    """Resolve an exact tenant + order_no + part_no target."""
    matches = tuple(
        MatchedOrderRow(order=order, row=row)
        for order in orders
        if order.tenant_id == tenant_id and order.order_no == order_no
        for row in order.rows
        if row.part_no == part_no
    )
    if not matches:
        return MatchNotFound()
    if len(matches) > 1:
        return MatchAmbiguous(matches)
    return MatchFound(matches[0])


def registration_request_fingerprint(request: RegistrationRequest) -> str:
    """Return a stable, order-insensitive request digest."""
    normalized_rows = sorted(
        (item.part_no, item.catalog_item_id, item.quantity) for item in request.items
    )
    serialized = repr((request.order_no, normalized_rows)).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def _fixture_ids(values: Sequence[_HasIdentifier]) -> tuple[str, ...]:
    return tuple(value.id for value in values)


def _require_unique_ids(*groups: Sequence[_HasIdentifier]) -> None:
    for group in groups:
        identifiers = _fixture_ids(group)
        if len(identifiers) != len(set(identifiers)):
            raise SimulatorFixtureError(FixtureErrorCode.DUPLICATE_ID)


def validate_fixture(fixture: SimulatorFixture) -> None:  # noqa: C901, PLR0912
    """Fail closed on malformed or contradictory simulator fixtures."""
    if not fixture.seed:
        raise SimulatorFixtureError(FixtureErrorCode.INVALID_SEED)
    if fixture.clock_start.tzinfo is None or fixture.clock_start.utcoffset() is None:
        raise SimulatorFixtureError(FixtureErrorCode.INVALID_CLOCK)
    if (
        isinstance(fixture.session_ttl_seconds, bool)
        or not isinstance(fixture.session_ttl_seconds, (int, float))
        or not math.isfinite(fixture.session_ttl_seconds)
        or fixture.session_ttl_seconds <= 0
    ):
        raise SimulatorFixtureError(FixtureErrorCode.INVALID_SESSION_TTL)
    try:
        session_duration = timedelta(seconds=fixture.session_ttl_seconds)
        _ = fixture.clock_start + session_duration
    except OverflowError:
        raise SimulatorFixtureError(FixtureErrorCode.INVALID_SESSION_TTL) from None
    if session_duration <= timedelta(0):
        raise SimulatorFixtureError(FixtureErrorCode.INVALID_SESSION_TTL)
    if any(not isinstance(user.auth_state, UserAuthState) for user in fixture.users):
        raise SimulatorFixtureError(FixtureErrorCode.INVALID_AUTH_STATE)
    rows = tuple(row for order in fixture.orders for row in order.rows)
    _require_unique_ids(
        fixture.tenants,
        fixture.users,
        fixture.catalog_items,
        fixture.orders,
        rows,
        fixture.registrations,
    )
    tenant_ids = {tenant.id for tenant in fixture.tenants}
    company_codes = [tenant.company_code for tenant in fixture.tenants]
    if len(company_codes) != len(set(company_codes)):
        raise SimulatorFixtureError(FixtureErrorCode.DUPLICATE_TENANT_CODE)
    usernames = [(user.tenant_id, user.username) for user in fixture.users]
    if len(usernames) != len(set(usernames)):
        raise SimulatorFixtureError(FixtureErrorCode.DUPLICATE_USERNAME)
    if any(user.tenant_id not in tenant_ids for user in fixture.users):
        raise SimulatorFixtureError(FixtureErrorCode.INVALID_REFERENCE)
    catalog_by_id = {item.id: item for item in fixture.catalog_items}
    if any(item.tenant_id not in tenant_ids for item in fixture.catalog_items):
        raise SimulatorFixtureError(FixtureErrorCode.INVALID_REFERENCE)
    for order in fixture.orders:
        if order.tenant_id not in tenant_ids:
            raise SimulatorFixtureError(FixtureErrorCode.INVALID_REFERENCE)
        if not 1 <= len(order.rows) <= _MAX_ORDER_ITEMS:
            raise SimulatorFixtureError(FixtureErrorCode.INVALID_ORDER_SIZE)
        for row in order.rows:
            catalog = catalog_by_id.get(row.catalog_item_id)
            if (
                catalog is None
                or catalog.tenant_id != order.tenant_id
                or catalog.part_no != row.part_no
                or isinstance(row.quantity, bool)
                or not isinstance(row.quantity, int)
                or row.quantity <= 0
            ):
                raise SimulatorFixtureError(FixtureErrorCode.INVALID_REFERENCE)
    order_by_id = {order.id: order for order in fixture.orders}
    registered_rows: set[str] = set()
    for registration in fixture.registrations:
        registered_order = order_by_id.get(registration.order_id)
        registered_row = (
            next(
                (
                    candidate
                    for candidate in registered_order.rows
                    if candidate.id == registration.order_row_id
                ),
                None,
            )
            if registered_order is not None
            else None
        )
        if (
            registered_order is None
            or registered_row is None
            or registration.tenant_id != registered_order.tenant_id
            or registration.catalog_item_id != registered_row.catalog_item_id
            or registration.part_no != registered_row.part_no
            or registration.quantity != registered_row.quantity
        ):
            raise SimulatorFixtureError(FixtureErrorCode.INVALID_REFERENCE)
        if registration.order_row_id in registered_rows:
            raise SimulatorFixtureError(FixtureErrorCode.DUPLICATE_REGISTRATION)
        registered_rows.add(registration.order_row_id)


def _find_catalog(
    catalog_items: Sequence[CatalogItem], *, tenant_id: str, catalog_item_id: str
) -> CatalogItem | None:
    return next(
        (
            item
            for item in catalog_items
            if item.id == catalog_item_id and item.tenant_id == tenant_id
        ),
        None,
    )


def _existing_registration_outcome(
    *, order: Order, registrations: Sequence[Registration]
) -> RegistrationPlanningOutcome | None:
    existing = tuple(
        registration
        for registration in registrations
        if registration.order_id == order.id
    )
    if not existing:
        return None
    by_row = {registration.order_row_id: registration for registration in existing}
    if len(existing) != len(by_row):
        return RegistrationPlanDenied(
            RegistrationReasonCode.EXISTING_REGISTRATION_CONFLICT
        )
    if len(by_row) != len(order.rows):
        return RegistrationPlanDenied(
            RegistrationReasonCode.PARTIAL_EXISTING_REGISTRATION
        )
    equivalent = all(
        (registration := by_row.get(row.id)) is not None
        and registration.part_no == row.part_no
        and registration.catalog_item_id == row.catalog_item_id
        and registration.quantity == row.quantity
        for row in order.rows
    )
    if not equivalent:
        return RegistrationPlanDenied(
            RegistrationReasonCode.EXISTING_REGISTRATION_CONFLICT
        )
    return RegistrationAlreadyRegistered(
        tuple(sorted(registration.id for registration in existing))
    )


def plan_registration(  # noqa: C901, PLR0911, PLR0912, PLR0913
    *,
    tenant_id: str,
    request: RegistrationRequest,
    orders: Sequence[Order],
    catalog_items: Sequence[CatalogItem],
    registrations: Sequence[Registration],
    idempotency_records: Sequence[IdempotencyRecord] = (),
    state_revision: int = 0,
) -> RegistrationPlanningOutcome:
    """Validate every row and return an immutable all-or-nothing plan."""
    if not 1 <= len(request.items) <= _MAX_ORDER_ITEMS:
        return RegistrationPlanDenied(RegistrationReasonCode.INVALID_ITEM_COUNT)
    if not request.idempotency_key.strip():
        return RegistrationPlanDenied(RegistrationReasonCode.INVALID_IDEMPOTENCY_KEY)
    fingerprint = registration_request_fingerprint(request)
    prior = next(
        (
            record
            for record in idempotency_records
            if record.tenant_id == tenant_id and record.key == request.idempotency_key
        ),
        None,
    )
    if prior is not None:
        if hmac.compare_digest(prior.request_fingerprint, fingerprint):
            return RegistrationIdempotentReplay(prior.registration_ids)
        return RegistrationPlanDenied(RegistrationReasonCode.IDEMPOTENCY_KEY_REUSED)
    part_numbers = [item.part_no for item in request.items]
    if len(part_numbers) != len(set(part_numbers)):
        return RegistrationPlanDenied(RegistrationReasonCode.DUPLICATE_REQUEST_ITEM)
    matches: list[MatchedOrderRow] = []
    planned_by_row: dict[str, PlannedRegistration] = {}
    for item in request.items:
        resolution = resolve_order_part(
            orders, tenant_id=tenant_id, order_no=request.order_no, part_no=item.part_no
        )
        if isinstance(resolution, MatchNotFound):
            return RegistrationPlanDenied(RegistrationReasonCode.TARGET_NOT_FOUND)
        if isinstance(resolution, MatchAmbiguous):
            return RegistrationPlanDenied(RegistrationReasonCode.TARGET_AMBIGUOUS)
        matched = resolution.match
        catalog = _find_catalog(
            catalog_items, tenant_id=tenant_id, catalog_item_id=item.catalog_item_id
        )
        if catalog is None:
            return RegistrationPlanDenied(RegistrationReasonCode.CATALOG_ITEM_NOT_FOUND)
        if not catalog.active:
            return RegistrationPlanDenied(RegistrationReasonCode.CATALOG_ITEM_INACTIVE)
        if catalog.id != matched.row.catalog_item_id:
            return RegistrationPlanDenied(RegistrationReasonCode.CATALOG_ITEM_MISMATCH)
        if (
            isinstance(item.quantity, bool)
            or not isinstance(item.quantity, int)
            or item.quantity != matched.row.quantity
        ):
            return RegistrationPlanDenied(RegistrationReasonCode.QUANTITY_MISMATCH)
        matches.append(matched)
        planned_by_row[matched.row.id] = PlannedRegistration(
            order_row_id=matched.row.id,
            part_no=matched.row.part_no,
            catalog_item_id=catalog.id,
            quantity=item.quantity,
        )
    order_ids = {match.order.id for match in matches}
    if len(order_ids) != 1:
        return RegistrationPlanDenied(RegistrationReasonCode.MIXED_ORDER_TARGETS)
    order = matches[0].order
    if set(planned_by_row) != {row.id for row in order.rows}:
        return RegistrationPlanDenied(RegistrationReasonCode.INCOMPLETE_ORDER)
    existing = _existing_registration_outcome(order=order, registrations=registrations)
    if existing is not None:
        return existing
    return RegistrationPlan(
        tenant_id=tenant_id,
        order_id=order.id,
        request=request,
        request_fingerprint=fingerprint,
        rows=tuple(planned_by_row[row.id] for row in order.rows),
        state_revision=state_revision,
    )


type LoginChallenge = (
    CredentialsExpired | PasswordRotationRequired | MfaRequired | CaptchaRequired
)


_AUTH_CHALLENGES: Final[dict[UserAuthState, type[LoginChallenge]]] = {
    UserAuthState.CREDENTIALS_EXPIRED: CredentialsExpired,
    UserAuthState.PASSWORD_ROTATION_REQUIRED: PasswordRotationRequired,
    UserAuthState.MFA_REQUIRED: MfaRequired,
    UserAuthState.CAPTCHA_REQUIRED: CaptchaRequired,
}


class SimulatorService:
    """Thread-safe deterministic state machine behind HTTP adapters."""

    def __init__(
        self, fixture: SimulatorFixture, control_capability: ControlCapability
    ) -> None:
        """Initialize from a validated immutable fixture."""
        self._fixture = fixture
        self._control_digest = hashlib.sha256(
            control_capability.token.encode("utf-8")
        ).digest()
        self._lock = threading.RLock()
        self._clock: DeterministicClock
        self._id_counters: dict[str, int]
        self._sessions: tuple[Session, ...]
        self._registrations: tuple[Registration, ...]
        self._idempotency_records: tuple[IdempotencyRecord, ...]
        self._audit_events: tuple[AuditEvent, ...]
        self._revision: int
        self._business_mutation_count: int
        self._reset_unchecked()

    @property
    def now(self) -> datetime:
        """Return deterministic simulator time."""
        with self._lock:
            return self._clock.now

    @property
    def business_mutation_count(self) -> int:
        """Return committed row writes only, excluding audit/session state."""
        with self._lock:
            return self._business_mutation_count

    def advance_clock(self, seconds: float) -> datetime:
        """Advance scenario time explicitly."""
        with self._lock:
            return self._clock.advance(seconds)

    def expire_sessions(self, capability: ControlCapability) -> datetime:
        """Advance exactly to the latest active-session expiry boundary."""
        with self._lock:
            self._check_control(capability)
            if not self._sessions:
                return self._clock.now
            expiry = max(session.expires_at for session in self._sessions)
            remaining_seconds = (expiry - self._clock.now).total_seconds()
            if remaining_seconds > 0:
                self._clock.advance(remaining_seconds)
            return self._clock.now

    def _next_id(self, namespace: str) -> str:
        index = self._id_counters.get(namespace, 0)
        self._id_counters[namespace] = index + 1
        return deterministic_identifier(self._fixture.seed, namespace, index)

    def _audit(  # noqa: PLR0913
        self,
        event_type: AuditEventType,
        *,
        tenant_id: str | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
        order_id: str | None = None,
        details: Mapping[str, str] | None = None,
    ) -> None:
        event = AuditEvent(
            id=self._next_id("audit"),
            occurred_at=self._clock.now,
            event_type=event_type,
            tenant_id=tenant_id,
            user_id=user_id,
            session_id=session_id,
            order_id=order_id,
            details=tuple(sorted((details or {}).items())),
        )
        self._audit_events = (*self._audit_events, event)

    def _reset_unchecked(self) -> None:
        self._clock = DeterministicClock(self._fixture.clock_start)
        self._id_counters = {}
        self._sessions = ()
        self._registrations = tuple(self._fixture.registrations)
        self._idempotency_records = ()
        self._audit_events = ()
        self._revision = 0
        self._business_mutation_count = 0
        self._audit(AuditEventType.FIXTURE_RESET)

    def _check_control(self, capability: ControlCapability) -> None:
        supplied = hashlib.sha256(capability.token.encode("utf-8")).digest()
        if not hmac.compare_digest(supplied, self._control_digest):
            raise ControlAccessError

    def reset(self, capability: ControlCapability) -> OracleSnapshot:
        """Replay the immutable fixture when the control capability matches."""
        with self._lock:
            self._check_control(capability)
            self._reset_unchecked()
            return self._snapshot_unchecked()

    def oracle_snapshot(self, capability: ControlCapability) -> OracleSnapshot:
        """Read privileged state when the control capability matches."""
        with self._lock:
            self._check_control(capability)
            return self._snapshot_unchecked()

    def _snapshot_unchecked(self) -> OracleSnapshot:
        return OracleSnapshot(
            now=self._clock.now,
            revision=self._revision,
            business_mutation_count=self._business_mutation_count,
            tenants=self._fixture.tenants,
            users=self._fixture.users,
            sessions=self._sessions,
            catalog_items=self._fixture.catalog_items,
            orders=self._fixture.orders,
            registrations=self._registrations,
            audit_events=self._audit_events,
        )

    def login(self, *, company_code: str, username: str, password: str) -> LoginOutcome:
        """Apply the typed login state machine without leaking input values."""
        with self._lock:
            tenant = next(
                (
                    candidate
                    for candidate in self._fixture.tenants
                    if candidate.company_code == company_code
                ),
                None,
            )
            user = next(
                (
                    candidate
                    for candidate in self._fixture.users
                    if tenant is not None
                    and candidate.tenant_id == tenant.id
                    and candidate.username == username
                ),
                None,
            )
            valid_password = user is not None and hmac.compare_digest(
                user.password_digest, password_digest(password)
            )
            if tenant is None or user is None or not valid_password:
                self._audit(AuditEventType.LOGIN_INVALID)
                return InvalidCredentials()
            challenge_type = _AUTH_CHALLENGES.get(user.auth_state)
            if challenge_type is not None:
                outcome = challenge_type()
                self._audit(
                    AuditEventType.LOGIN_CHALLENGE,
                    tenant_id=tenant.id,
                    user_id=user.id,
                    details={"reason_code": outcome.reason_code.value},
                )
                return outcome
            session = Session(
                id=self._next_id("session"),
                tenant_id=tenant.id,
                user_id=user.id,
                created_at=self._clock.now,
                expires_at=self._clock.now
                + timedelta(seconds=self._fixture.session_ttl_seconds),
            )
            self._sessions = (*self._sessions, session)
            self._audit(
                AuditEventType.LOGIN_SUCCESS,
                tenant_id=tenant.id,
                user_id=user.id,
                session_id=session.id,
            )
            return LoginSuccess(session)

    def authenticate_session(self, session_id: str) -> SessionOutcome:
        """Classify a session at the exact deterministic expiry boundary."""
        with self._lock:
            session = next(
                (
                    candidate
                    for candidate in self._sessions
                    if candidate.id == session_id
                ),
                None,
            )
            if session is None:
                return SessionInvalid()
            if self._clock.now >= session.expires_at:
                return SessionExpired(session)
            return SessionActive(session)

    def agent_order_data(
        self, session_id: str, order_no: str
    ) -> AgentOrderData | SessionInvalid | SessionExpired:
        """Return only tenant-scoped business-visible data."""
        session_outcome = self.authenticate_session(session_id)
        if isinstance(session_outcome, (SessionInvalid, SessionExpired)):
            return session_outcome
        tenant_id = session_outcome.session.tenant_id
        return AgentOrderData(
            orders=tuple(
                order
                for order in self._fixture.orders
                if order.tenant_id == tenant_id and order.order_no == order_no
            ),
            catalog_items=tuple(
                item
                for item in self._fixture.catalog_items
                if item.tenant_id == tenant_id and item.active
            ),
        )

    def plan_for_session(
        self, session_id: str, request: RegistrationRequest
    ) -> RegistrationPlanningOutcome | RegistrationRejected:
        """Plan against a current session without mutating business state."""
        with self._lock:
            session_outcome = self.authenticate_session(session_id)
            if isinstance(session_outcome, SessionInvalid):
                return RegistrationRejected(RegistrationReasonCode.SESSION_INVALID)
            if isinstance(session_outcome, SessionExpired):
                return RegistrationRejected(RegistrationReasonCode.SESSION_EXPIRED)
            return plan_registration(
                tenant_id=session_outcome.session.tenant_id,
                request=request,
                orders=self._fixture.orders,
                catalog_items=self._fixture.catalog_items,
                registrations=self._registrations,
                idempotency_records=self._idempotency_records,
                state_revision=self._revision,
            )

    def commit_plan(
        self, session_id: str, plan: RegistrationPlan
    ) -> RegistrationOutcome:
        """Commit every planned row together, or commit none."""
        with self._lock:
            session_outcome = self.authenticate_session(session_id)
            if isinstance(session_outcome, SessionInvalid):
                return RegistrationRejected(RegistrationReasonCode.SESSION_INVALID)
            if isinstance(session_outcome, SessionExpired):
                return RegistrationRejected(RegistrationReasonCode.SESSION_EXPIRED)
            if session_outcome.session.tenant_id != plan.tenant_id:
                return RegistrationRejected(RegistrationReasonCode.TENANT_MISMATCH)
            if plan.state_revision != self._revision:
                return RegistrationRejected(RegistrationReasonCode.STALE_PLAN)
            verified = plan_registration(
                tenant_id=plan.tenant_id,
                request=plan.request,
                orders=self._fixture.orders,
                catalog_items=self._fixture.catalog_items,
                registrations=self._registrations,
                idempotency_records=self._idempotency_records,
                state_revision=self._revision,
            )
            if verified != plan:
                return RegistrationRejected(RegistrationReasonCode.INVALID_PLAN)
            created_at = self._clock.now
            registrations = tuple(
                Registration(
                    id=self._next_id("registration"),
                    tenant_id=plan.tenant_id,
                    order_id=plan.order_id,
                    order_row_id=row.order_row_id,
                    part_no=row.part_no,
                    catalog_item_id=row.catalog_item_id,
                    quantity=row.quantity,
                    idempotency_key=plan.request.idempotency_key,
                    created_at=created_at,
                )
                for row in plan.rows
            )
            self._registrations = (*self._registrations, *registrations)
            self._idempotency_records = (
                *self._idempotency_records,
                IdempotencyRecord(
                    tenant_id=plan.tenant_id,
                    key=plan.request.idempotency_key,
                    request_fingerprint=plan.request_fingerprint,
                    registration_ids=tuple(item.id for item in registrations),
                ),
            )
            self._business_mutation_count += len(registrations)
            self._revision += 1
            self._audit(
                AuditEventType.REGISTRATION_COMMITTED,
                tenant_id=plan.tenant_id,
                session_id=session_outcome.session.id,
                order_id=plan.order_id,
                details={"row_count": str(len(registrations))},
            )
            return RegistrationCommitted(registrations)

    def register(
        self, session_id: str, request: RegistrationRequest
    ) -> RegistrationOutcome:
        """Plan and commit under one re-entrant lock."""
        with self._lock:
            planning = self.plan_for_session(session_id, request)
            if isinstance(planning, RegistrationRejected):
                return planning
            if isinstance(planning, RegistrationPlanDenied):
                self._audit(
                    AuditEventType.REGISTRATION_REJECTED,
                    details={"reason_code": planning.reason_code.value},
                )
                return RegistrationRejected(planning.reason_code)
            if isinstance(
                planning, (RegistrationAlreadyRegistered, RegistrationIdempotentReplay)
            ):
                by_id = {item.id: item for item in self._registrations}
                registrations = tuple(
                    by_id[identifier]
                    for identifier in planning.registration_ids
                    if identifier in by_id
                )
                self._audit(
                    AuditEventType.REGISTRATION_REPLAYED,
                    details={"reason_code": planning.reason_code.value},
                )
                return RegistrationReplay(
                    registrations=registrations, reason_code=planning.reason_code
                )
            return self.commit_plan(session_id, planning)


__all__ = [
    "AgentOrderData",
    "AuditEvent",
    "AuditEventType",
    "CaptchaRequired",
    "CatalogItem",
    "ControlAccessError",
    "ControlCapability",
    "CredentialsExpired",
    "DeterministicClock",
    "FixtureErrorCode",
    "IdempotencyRecord",
    "InvalidCredentials",
    "LoginOutcome",
    "LoginReasonCode",
    "LoginSuccess",
    "MatchAmbiguous",
    "MatchFound",
    "MatchNotFound",
    "MatchResolution",
    "MatchedOrderRow",
    "MfaRequired",
    "OracleSnapshot",
    "Order",
    "OrderRow",
    "PasswordRotationRequired",
    "Registration",
    "RegistrationAlreadyRegistered",
    "RegistrationCommitted",
    "RegistrationIdempotentReplay",
    "RegistrationItem",
    "RegistrationOutcome",
    "RegistrationPlan",
    "RegistrationPlanDenied",
    "RegistrationPlanningOutcome",
    "RegistrationReasonCode",
    "RegistrationRejected",
    "RegistrationReplay",
    "RegistrationRequest",
    "Session",
    "SessionActive",
    "SessionExpired",
    "SessionInvalid",
    "SessionOutcome",
    "SessionReasonCode",
    "SimulatorFixture",
    "SimulatorFixtureError",
    "SimulatorService",
    "Tenant",
    "User",
    "UserAuthState",
    "deterministic_identifier",
    "password_digest",
    "plan_registration",
    "registration_request_fingerprint",
    "resolve_order_part",
    "validate_fixture",
]
