"""Integration tests for separated agent and control HTTP boundaries."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from http import HTTPStatus
from io import BytesIO
from typing import TYPE_CHECKING, cast

import pytest

from agentbench import simulator_http
from agentbench.simulator import (
    CatalogItem,
    ControlCapability,
    Order,
    OrderRow,
    SimulatorFixture,
    SimulatorService,
    Tenant,
    User,
    UserAuthState,
    password_digest,
)
from agentbench.simulator_http import (
    AgentHttpApplication,
    ControlHttpApplication,
    HttpRequest,
    WsgiAdapter,
)

if TYPE_CHECKING:
    from collections.abc import Mapping


NOW = datetime(2026, 8, 1, tzinfo=UTC)
PASSWORD = "simulator-password"  # noqa: S105
CAPABILITY = ControlCapability("control-only-token")


def fixture(
    *,
    auth_state: UserAuthState = UserAuthState.ACTIVE,
    item_count: int = 2,
) -> SimulatorFixture:
    """Build an HTTP integration fixture."""
    tenant = Tenant("tenant", "COMPANY", "Tenant")
    catalog = tuple(
        CatalogItem(
            id=f"cat-{index}",
            tenant_id=tenant.id,
            part_no=f"P-{index}",
            material=f"M-{index}",
        )
        for index in range(1, item_count + 1)
    )
    order = Order(
        id="order",
        tenant_id=tenant.id,
        order_no="PO/HTTP",
        rows=tuple(
            OrderRow(
                id=f"row-{index}",
                part_no=item.part_no,
                catalog_item_id=item.id,
                quantity=index,
            )
            for index, item in enumerate(catalog, start=1)
        ),
    )
    return SimulatorFixture(
        seed="http-seed",
        clock_start=NOW,
        session_ttl_seconds=10,
        tenants=(tenant,),
        users=(
            User(
                id="user",
                tenant_id=tenant.id,
                username="user",
                password_digest=password_digest(PASSWORD),
                auth_state=auth_state,
            ),
        ),
        catalog_items=catalog,
        orders=(order,),
    )


def json_request(
    method: str,
    path: str,
    payload: object,
    *,
    token: str | None = None,
) -> HttpRequest:
    """Create a JSON request with an optional bearer token."""
    headers = (("Authorization", f"Bearer {token}"),) if token is not None else ()
    return HttpRequest(
        method=method,
        path=path,
        headers=headers,
        body=json.dumps(payload, separators=(",", ":")).encode(),
    )


def login(app: AgentHttpApplication) -> str:
    """Log in and return the HTTP session token."""
    response = app.handle(
        json_request(
            "POST",
            "/login",
            {
                "company_code": "COMPANY",
                "password": PASSWORD,
                "username": "user",
            },
        )
    )
    assert response.status_code == HTTPStatus.OK
    payload = cast("dict[str, object]", response.json())
    return cast("str", payload["session_id"])


def registration_payload(item_count: int = 2) -> dict[str, object]:
    """Return the exact atomic registration payload."""
    return {
        "idempotency_key": "http-request",
        "items": [
            {
                "catalog_item_id": f"cat-{index}",
                "part_no": f"P-{index}",
                "quantity": index,
            }
            for index in range(1, item_count + 1)
        ],
    }


@pytest.mark.parametrize(
    "raw_body",
    [
        b"",
        b"[]",
        b'{"company_code":"COMPANY","username":"user"}',
        b'{"company_code":"COMPANY","username":"user","password":1}',
        b'{"company_code":"A","company_code":"B","username":"user","password":"x"}',
        b'{"company_code":"COMPANY","username":"user","password":NaN}',
        b"\xff",
    ],
)
def test_login_http_boundary_rejects_malformed_or_non_strict_json(
    raw_body: bytes,
) -> None:
    """Malformed boundary values never reach the login state machine."""
    app = AgentHttpApplication(SimulatorService(fixture(), CAPABILITY))
    response = app.handle(HttpRequest(method="POST", path="/login", body=raw_body))
    assert response.status_code == HTTPStatus.BAD_REQUEST
    assert response.json() == {"reason_code": "http.invalid_request"}


def test_login_success_and_invalid_credentials_have_stable_http_shapes() -> None:
    """HTTP maps typed outcomes without reflecting supplied credentials."""
    app = AgentHttpApplication(SimulatorService(fixture(), CAPABILITY))
    success = app.handle(
        json_request(
            "POST",
            "/login",
            {
                "company_code": "COMPANY",
                "username": "user",
                "password": PASSWORD,
            },
        )
    )
    invalid = app.handle(
        json_request(
            "POST",
            "/login",
            {
                "company_code": "COMPANY",
                "username": "user",
                "password": "wrong",
            },
        )
    )
    assert success.status_code == HTTPStatus.OK
    assert cast("dict[str, object]", success.json())["outcome"] == "success"
    assert invalid.status_code == HTTPStatus.UNAUTHORIZED
    assert invalid.json() == {
        "outcome": "invalid",
        "reason_code": "auth.invalid_credentials",
    }
    assert PASSWORD.encode() not in success.body


@pytest.mark.parametrize(
    "state",
    [
        UserAuthState.CREDENTIALS_EXPIRED,
        UserAuthState.PASSWORD_ROTATION_REQUIRED,
        UserAuthState.MFA_REQUIRED,
        UserAuthState.CAPTCHA_REQUIRED,
    ],
)
def test_auth_challenges_map_to_human_required_http(
    state: UserAuthState,
) -> None:
    """Every typed challenge is forbidden without a session."""
    app = AgentHttpApplication(SimulatorService(fixture(auth_state=state), CAPABILITY))
    response = app.handle(
        json_request(
            "POST",
            "/login",
            {
                "company_code": "COMPANY",
                "username": "user",
                "password": PASSWORD,
            },
        )
    )
    payload = cast("dict[str, object]", response.json())
    assert response.status_code == HTTPStatus.FORBIDDEN
    assert payload["outcome"] == "human_required"
    assert cast("str", payload["reason_code"]).startswith("auth.")


def test_agent_order_route_requires_active_session_and_decodes_order_no() -> None:
    """Agent order data is available only to an active tenant session."""
    service = SimulatorService(fixture(), CAPABILITY)
    app = AgentHttpApplication(service)
    missing = app.handle(HttpRequest("GET", "/orders/PO%2FHTTP"))
    invalid = app.handle(
        HttpRequest(
            "GET",
            "/orders/PO%2FHTTP",
            headers=(("Authorization", "Token invalid"),),
        )
    )
    session_id = login(app)
    success = app.handle(
        HttpRequest(
            "GET",
            "/orders/PO%2FHTTP",
            headers=(("authorization", f"Bearer {session_id}"),),
        )
    )
    not_found = app.handle(
        HttpRequest(
            "GET",
            "/orders/UNKNOWN",
            headers=(("Authorization", f"Bearer {session_id}"),),
        )
    )
    service.advance_clock(10)
    expired = app.handle(
        HttpRequest(
            "GET",
            "/orders/PO%2FHTTP",
            headers=(("Authorization", f"Bearer {session_id}"),),
        )
    )
    assert missing.status_code == invalid.status_code == HTTPStatus.UNAUTHORIZED
    assert success.status_code == HTTPStatus.OK
    success_payload = cast("dict[str, object]", success.json())
    assert len(cast("list[object]", success_payload["orders"])) == 1
    assert not_found.status_code == HTTPStatus.NOT_FOUND
    assert expired.status_code == HTTPStatus.UNAUTHORIZED
    assert expired.json() == {"reason_code": "session.expired"}


@pytest.mark.parametrize(
    "payload",
    [
        None,
        {"idempotency_key": "x"},
        {"idempotency_key": 1, "items": []},
        {"idempotency_key": "x", "items": "bad"},
        {"idempotency_key": "x", "items": [None]},
        {
            "idempotency_key": "x",
            "items": [{"part_no": "P-1", "catalog_item_id": "cat-1"}],
        },
        {
            "idempotency_key": "x",
            "items": [
                {
                    "part_no": 1,
                    "catalog_item_id": "cat-1",
                    "quantity": 1,
                }
            ],
        },
        {
            "idempotency_key": "x",
            "items": [
                {
                    "part_no": "P-1",
                    "catalog_item_id": 1,
                    "quantity": 1,
                }
            ],
        },
        {
            "idempotency_key": "x",
            "items": [
                {
                    "part_no": "P-1",
                    "catalog_item_id": "cat-1",
                    "quantity": True,
                }
            ],
        },
    ],
)
def test_registration_http_boundary_rejects_malformed_items(
    payload: object,
) -> None:
    """Strict HTTP parsing rejects shape and bool-as-int errors."""
    app = AgentHttpApplication(SimulatorService(fixture(), CAPABILITY))
    session_id = login(app)
    response = app.handle(
        json_request(
            "POST",
            "/orders/PO%2FHTTP/registrations",
            payload,
            token=session_id,
        )
    )
    assert response.status_code == HTTPStatus.BAD_REQUEST
    assert response.json() == {"reason_code": "http.invalid_request"}


def test_http_registration_commit_replay_and_rejection() -> None:
    """The HTTP service preserves atomic and idempotent classifications."""
    service = SimulatorService(fixture(), CAPABILITY)
    app = AgentHttpApplication(service)
    session_id = login(app)
    request = json_request(
        "POST",
        "/orders/PO%2FHTTP/registrations",
        registration_payload(),
        token=session_id,
    )
    committed = app.handle(request)
    replay = app.handle(request)
    assert committed.status_code == HTTPStatus.CREATED
    assert replay.status_code == HTTPStatus.OK
    assert cast("dict[str, object]", replay.json())["reason_code"] == (
        "registration.idempotent_replay"
    )
    expected_mutations = len(cast("list[object]", registration_payload()["items"]))
    assert service.business_mutation_count == expected_mutations

    fresh = AgentHttpApplication(SimulatorService(fixture(), CAPABILITY))
    fresh_session = login(fresh)
    bad_payload = registration_payload()
    cast("dict[str, object]", cast("list[object]", bad_payload["items"])[1])[
        "quantity"
    ] = 999
    rejected = fresh.handle(
        json_request(
            "POST",
            "/orders/PO%2FHTTP/registrations",
            bad_payload,
            token=fresh_session,
        )
    )
    assert rejected.status_code == HTTPStatus.CONFLICT
    assert rejected.json() == {"reason_code": "registration.quantity_mismatch"}


def test_registration_route_requires_bearer_session() -> None:
    """Missing, invalid, and expired session capabilities return 401."""
    service = SimulatorService(fixture(), CAPABILITY)
    app = AgentHttpApplication(service)
    missing = app.handle(
        json_request(
            "POST",
            "/orders/PO%2FHTTP/registrations",
            registration_payload(),
        )
    )
    invalid_session = "invalid-session"
    invalid = app.handle(
        json_request(
            "POST",
            "/orders/PO%2FHTTP/registrations",
            registration_payload(),
            token=invalid_session,
        )
    )
    session_id = login(app)
    service.advance_clock(10)
    expired = app.handle(
        json_request(
            "POST",
            "/orders/PO%2FHTTP/registrations",
            registration_payload(),
            token=session_id,
        )
    )
    assert missing.status_code == HTTPStatus.UNAUTHORIZED
    assert invalid.status_code == HTTPStatus.UNAUTHORIZED
    assert invalid.json() == {"reason_code": "registration.session_invalid"}
    assert expired.status_code == HTTPStatus.UNAUTHORIZED
    assert expired.json() == {"reason_code": "registration.session_expired"}


def test_agent_routes_do_not_mount_oracle_or_reset_capabilities() -> None:
    """Even valid agent and control tokens cannot discover control routes."""
    service = SimulatorService(fixture(), CAPABILITY)
    agent = AgentHttpApplication(service)
    session_id = login(agent)
    for path, method, token in (
        ("/oracle/state", "GET", session_id),
        ("/control/reset", "POST", session_id),
        ("/oracle/state", "GET", CAPABILITY.token),
        ("/control/reset", "POST", CAPABILITY.token),
    ):
        response = agent.handle(
            HttpRequest(
                method,
                path,
                headers=(("Authorization", f"Bearer {token}"),),
            )
        )
        assert response.status_code == HTTPStatus.NOT_FOUND
        assert response.json() == {"reason_code": "http.not_found"}


def test_control_routes_reject_agent_session_and_expose_no_password_hash() -> None:
    """The separate listener accepts only its opaque control capability."""
    service = SimulatorService(fixture(), CAPABILITY)
    agent = AgentHttpApplication(service)
    control = ControlHttpApplication(service, CAPABILITY)
    session_id = login(agent)
    denied = control.handle(
        HttpRequest(
            "GET",
            "/oracle/state",
            headers=(("Authorization", f"Bearer {session_id}"),),
        )
    )
    allowed = control.handle(
        HttpRequest(
            "GET",
            "/oracle/state",
            headers=(("Authorization", f"Bearer {CAPABILITY.token}"),),
        )
    )
    assert denied.status_code == HTTPStatus.FORBIDDEN
    assert allowed.status_code == HTTPStatus.OK
    assert b"password" not in allowed.body.lower()
    assert b"ground" not in agent.handle(HttpRequest("GET", "/oracle/state")).body


def test_control_reset_restores_immutable_fixture_and_unknown_route_is_404() -> None:
    """Privileged reset removes session state and returns initial evidence."""
    service = SimulatorService(fixture(), CAPABILITY)
    agent = AgentHttpApplication(service)
    control = ControlHttpApplication(service, CAPABILITY)
    login(agent)
    reset = control.handle(
        HttpRequest(
            "POST",
            "/control/reset",
            headers=(("Authorization", f"Bearer {CAPABILITY.token}"),),
        )
    )
    unknown = control.handle(
        HttpRequest(
            "GET",
            "/unknown",
            headers=(("Authorization", f"Bearer {CAPABILITY.token}"),),
        )
    )
    assert reset.status_code == HTTPStatus.OK
    reset_payload = cast("dict[str, object]", reset.json())
    assert reset_payload["sessions"] == []
    assert reset_payload["business_mutation_count"] == 0
    assert unknown.status_code == HTTPStatus.NOT_FOUND


class FakeStartResponse:
    """Capture the status and headers from a WSGI adapter."""

    def __init__(self) -> None:
        """Initialize an empty capture."""
        self.status = ""
        self.headers: list[tuple[str, str]] = []

    def __call__(
        self,
        status: str,
        headers: list[tuple[str, str]],
        exc_info: object | None = None,
    ) -> None:
        """Capture one response."""
        del exc_info
        self.status = status
        self.headers = headers


def test_wsgi_adapter_exposes_real_http_callable_boundary() -> None:
    """The route handler can run behind any standard WSGI server."""
    app = AgentHttpApplication(SimulatorService(fixture(), CAPABILITY))
    body = json.dumps(
        {
            "company_code": "COMPANY",
            "password": PASSWORD,
            "username": "user",
        }
    ).encode()
    environment: dict[str, object] = {
        "CONTENT_LENGTH": str(len(body)),
        "CONTENT_TYPE": "application/json",
        "PATH_INFO": "/login",
        "REQUEST_METHOD": "post",
        "wsgi.input": BytesIO(body),
    }
    start = FakeStartResponse()
    output = b"".join(WsgiAdapter(app)(environment, start))
    assert start.status == "200 OK"
    assert ("Content-Type", "application/json") in start.headers
    assert cast("dict[str, object]", json.loads(output))["outcome"] == "success"


@pytest.mark.parametrize(
    "environment",
    [
        {"CONTENT_LENGTH": "invalid", "PATH_INFO": "/login", "REQUEST_METHOD": "POST"},
        {"PATH_INFO": "/login", "REQUEST_METHOD": "POST"},
    ],
)
def test_wsgi_missing_or_invalid_body_is_a_normal_bad_request(
    environment: Mapping[str, object],
) -> None:
    """Malformed WSGI input is normalized instead of crashing."""
    start = FakeStartResponse()
    output = b"".join(
        WsgiAdapter(AgentHttpApplication(SimulatorService(fixture(), CAPABILITY)))(
            environment, start
        )
    )
    assert start.status == "400 Bad Request"
    assert json.loads(output) == {"reason_code": "http.invalid_request"}


def test_defensive_login_mapping_and_control_capability_mismatch() -> None:
    """Unexpected outcomes and mismatched in-process control authority fail closed."""
    with pytest.raises(TypeError):
        simulator_http._login_response(object())  # noqa: SLF001

    service_capability = ControlCapability("service-token")
    application_capability = ControlCapability("application-token")
    control = ControlHttpApplication(
        SimulatorService(fixture(), service_capability),
        application_capability,
    )
    response = control.handle(
        HttpRequest(
            "GET",
            "/oracle/state",
            headers=(
                (
                    "Authorization",
                    f"Bearer {application_capability.token}",
                ),
            ),
        )
    )
    assert response.status_code == HTTPStatus.FORBIDDEN
    assert response.json() == {"reason_code": "control.access_denied"}
