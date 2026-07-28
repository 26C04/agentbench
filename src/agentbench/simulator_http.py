"""Dependency-free HTTP boundaries for the deterministic simulator."""

from __future__ import annotations

import hmac
import json
import re
from dataclasses import dataclass
from http import HTTPStatus
from typing import TYPE_CHECKING, Protocol, cast
from urllib.parse import unquote

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

from agentbench.simulator import (
    AgentOrderData,
    CaptchaRequired,
    ControlAccessError,
    ControlCapability,
    CredentialsExpired,
    InvalidCredentials,
    LoginSuccess,
    MfaRequired,
    OracleSnapshot,
    PasswordRotationRequired,
    RegistrationCommitted,
    RegistrationItem,
    RegistrationReasonCode,
    RegistrationReplay,
    RegistrationRequest,
    SessionExpired,
    SessionInvalid,
    SimulatorService,
)

type JsonScalar = str | int | float | bool | None
type JsonValue = JsonScalar | list[JsonValue] | dict[str, JsonValue]


@dataclass(frozen=True, slots=True)
class HttpRequest:
    """A transport-neutral HTTP request used by both route sets."""

    method: str
    path: str
    headers: tuple[tuple[str, str], ...] = ()
    body: bytes = b""

    def header(self, name: str) -> str | None:
        """Return one case-insensitive header value."""
        lowered = name.lower()
        return next(
            (value for key, value in self.headers if key.lower() == lowered),
            None,
        )


@dataclass(frozen=True, slots=True)
class HttpResponse:
    """An immutable HTTP response."""

    status_code: int
    headers: tuple[tuple[str, str], ...]
    body: bytes

    def json(self) -> JsonValue:
        """Decode a JSON response in tests and adapters."""
        return cast("JsonValue", json.loads(self.body))


def _json_response(status_code: int, payload: Mapping[str, JsonValue]) -> HttpResponse:
    body = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")
    return HttpResponse(
        status_code=status_code,
        headers=(
            ("Content-Type", "application/json"),
            ("Content-Length", str(len(body))),
        ),
        body=body,
    )


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError
        result[key] = value
    return result


def _reject_constant(_value: str) -> None:
    raise ValueError


def _request_object(request: HttpRequest) -> dict[str, object] | None:
    try:
        payload = json.loads(
            request.body,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except UnicodeDecodeError, json.JSONDecodeError, ValueError:
        return None
    return payload if isinstance(payload, dict) else None


def _bearer_token(request: HttpRequest) -> str | None:
    authorization = request.header("Authorization")
    if authorization is None or not authorization.startswith("Bearer "):
        return None
    token = authorization.removeprefix("Bearer ")
    return token or None


def _login_fields(
    payload: dict[str, object] | None,
) -> tuple[str, str, str] | None:
    if payload is None or set(payload) != {"company_code", "username", "password"}:
        return None
    company_code = payload["company_code"]
    username = payload["username"]
    password = payload["password"]
    if not all(isinstance(value, str) for value in (company_code, username, password)):
        return None
    return cast("tuple[str, str, str]", (company_code, username, password))


def _registration_request(
    order_no: str,
    payload: dict[str, object] | None,
) -> RegistrationRequest | None:
    if payload is None or set(payload) != {"idempotency_key", "items"}:
        return None
    idempotency_key = payload["idempotency_key"]
    items = payload["items"]
    if not isinstance(idempotency_key, str) or not isinstance(items, list):
        return None
    parsed: list[RegistrationItem] = []
    for item in items:
        if not isinstance(item, dict) or set(item) != {
            "part_no",
            "catalog_item_id",
            "quantity",
        }:
            return None
        part_no = item["part_no"]
        catalog_item_id = item["catalog_item_id"]
        quantity = item["quantity"]
        if (
            not isinstance(part_no, str)
            or not isinstance(catalog_item_id, str)
            or isinstance(quantity, bool)
            or not isinstance(quantity, int)
        ):
            return None
        parsed.append(
            RegistrationItem(
                part_no=part_no,
                catalog_item_id=catalog_item_id,
                quantity=quantity,
            )
        )
    return RegistrationRequest(
        order_no=order_no,
        items=tuple(parsed),
        idempotency_key=idempotency_key,
    )


def _session_denied(
    outcome: SessionInvalid | SessionExpired,
) -> HttpResponse:
    return _json_response(
        HTTPStatus.UNAUTHORIZED,
        {"reason_code": outcome.reason_code.value},
    )


def _agent_order_payload(data: AgentOrderData) -> dict[str, JsonValue]:
    return {
        "catalog_items": [
            {
                "id": item.id,
                "material": item.material,
                "part_no": item.part_no,
            }
            for item in data.catalog_items
        ],
        "orders": [
            {
                "id": order.id,
                "order_no": order.order_no,
                "rows": [
                    {
                        "id": row.id,
                        "part_no": row.part_no,
                        "quantity": row.quantity,
                    }
                    for row in order.rows
                ],
            }
            for order in data.orders
        ],
    }


def _login_response(outcome: object) -> HttpResponse:
    if isinstance(outcome, LoginSuccess):
        return _json_response(
            HTTPStatus.OK,
            {
                "expires_at": outcome.session.expires_at.isoformat(),
                "outcome": "success",
                "reason_code": outcome.reason_code.value,
                "session_id": outcome.session.id,
            },
        )
    if isinstance(outcome, InvalidCredentials):
        return _json_response(
            HTTPStatus.UNAUTHORIZED,
            {"outcome": "invalid", "reason_code": outcome.reason_code.value},
        )
    if isinstance(
        outcome,
        (
            CredentialsExpired,
            PasswordRotationRequired,
            MfaRequired,
            CaptchaRequired,
        ),
    ):
        return _json_response(
            HTTPStatus.FORBIDDEN,
            {
                "outcome": "human_required",
                "reason_code": outcome.reason_code.value,
            },
        )
    raise TypeError


class AgentHttpApplication:
    """Routes that may be bound to the browser-visible simulator origin."""

    _ORDER_PATH = re.compile(r"/orders/([^/]+)")
    _REGISTRATION_PATH = re.compile(r"/orders/([^/]+)/registrations")

    def __init__(self, service: SimulatorService) -> None:
        """Bind only non-privileged operations."""
        self._service = service

    def handle(  # noqa: C901, PLR0911
        self, request: HttpRequest
    ) -> HttpResponse:
        """Dispatch one browser-visible request."""
        if request.method == "POST" and request.path == "/login":
            fields = _login_fields(_request_object(request))
            if fields is None:
                return _json_response(
                    HTTPStatus.BAD_REQUEST,
                    {"reason_code": "http.invalid_request"},
                )
            company_code, username, password = fields
            return _login_response(
                self._service.login(
                    company_code=company_code,
                    username=username,
                    password=password,
                )
            )

        order_match = self._ORDER_PATH.fullmatch(request.path)
        registration_match = self._REGISTRATION_PATH.fullmatch(request.path)
        if order_match is not None and request.method == "GET":
            session_id = _bearer_token(request)
            if session_id is None:
                return _json_response(
                    HTTPStatus.UNAUTHORIZED,
                    {"reason_code": "session.invalid"},
                )
            data = self._service.agent_order_data(
                session_id,
                unquote(order_match.group(1)),
            )
            if isinstance(data, (SessionInvalid, SessionExpired)):
                return _session_denied(data)
            if not data.orders:
                return _json_response(
                    HTTPStatus.NOT_FOUND,
                    {"reason_code": "order.not_found"},
                )
            return _json_response(HTTPStatus.OK, _agent_order_payload(data))

        if registration_match is not None and request.method == "POST":
            session_id = _bearer_token(request)
            if session_id is None:
                return _json_response(
                    HTTPStatus.UNAUTHORIZED,
                    {"reason_code": "session.invalid"},
                )
            parsed = _registration_request(
                unquote(registration_match.group(1)),
                _request_object(request),
            )
            if parsed is None:
                return _json_response(
                    HTTPStatus.BAD_REQUEST,
                    {"reason_code": "http.invalid_request"},
                )
            outcome = self._service.register(session_id, parsed)
            if isinstance(outcome, RegistrationCommitted):
                return _json_response(
                    HTTPStatus.CREATED,
                    {
                        "reason_code": outcome.reason_code.value,
                        "registration_ids": [item.id for item in outcome.registrations],
                    },
                )
            if isinstance(outcome, RegistrationReplay):
                return _json_response(
                    HTTPStatus.OK,
                    {
                        "reason_code": outcome.reason_code.value,
                        "registration_ids": [item.id for item in outcome.registrations],
                    },
                )
            status = (
                HTTPStatus.UNAUTHORIZED
                if outcome.reason_code
                in {
                    RegistrationReasonCode.SESSION_INVALID,
                    RegistrationReasonCode.SESSION_EXPIRED,
                }
                else HTTPStatus.CONFLICT
            )
            return _json_response(
                status,
                {"reason_code": outcome.reason_code.value},
            )

        return _json_response(
            HTTPStatus.NOT_FOUND,
            {"reason_code": "http.not_found"},
        )


def _oracle_payload(snapshot: OracleSnapshot) -> dict[str, JsonValue]:
    return {
        "audit_events": [
            {
                "details": dict(event.details),
                "event_type": event.event_type.value,
                "id": event.id,
                "occurred_at": event.occurred_at.isoformat(),
                "order_id": event.order_id,
                "session_id": event.session_id,
                "tenant_id": event.tenant_id,
                "user_id": event.user_id,
            }
            for event in snapshot.audit_events
        ],
        "business_mutation_count": snapshot.business_mutation_count,
        "now": snapshot.now.isoformat(),
        "orders": [
            {
                "id": order.id,
                "order_no": order.order_no,
                "rows": [
                    {
                        "catalog_item_id": row.catalog_item_id,
                        "id": row.id,
                        "part_no": row.part_no,
                        "quantity": row.quantity,
                    }
                    for row in order.rows
                ],
                "tenant_id": order.tenant_id,
            }
            for order in snapshot.orders
        ],
        "registrations": [
            {
                "catalog_item_id": item.catalog_item_id,
                "id": item.id,
                "order_id": item.order_id,
                "order_row_id": item.order_row_id,
                "part_no": item.part_no,
                "quantity": item.quantity,
                "tenant_id": item.tenant_id,
            }
            for item in snapshot.registrations
        ],
        "revision": snapshot.revision,
        "sessions": [
            {
                "expires_at": session.expires_at.isoformat(),
                "id": session.id,
                "tenant_id": session.tenant_id,
                "user_id": session.user_id,
            }
            for session in snapshot.sessions
        ],
        "users": [
            {
                "auth_state": user.auth_state.value,
                "id": user.id,
                "tenant_id": user.tenant_id,
                "username": user.username,
            }
            for user in snapshot.users
        ],
    }


class ControlHttpApplication:
    """Privileged routes intended for a separate non-browser listener."""

    def __init__(
        self,
        service: SimulatorService,
        capability: ControlCapability,
    ) -> None:
        """Bind oracle/reset operations to one opaque authority."""
        self._service = service
        self._capability = capability

    def handle(self, request: HttpRequest) -> HttpResponse:
        """Dispatch one privileged request."""
        supplied = _bearer_token(request)
        if supplied is None or not hmac.compare_digest(
            supplied,
            self._capability.token,
        ):
            return _json_response(
                HTTPStatus.FORBIDDEN,
                {"reason_code": "control.access_denied"},
            )
        try:
            if request.method == "GET" and request.path == "/oracle/state":
                return _json_response(
                    HTTPStatus.OK,
                    _oracle_payload(self._service.oracle_snapshot(self._capability)),
                )
            if request.method == "POST" and request.path == "/control/reset":
                return _json_response(
                    HTTPStatus.OK,
                    _oracle_payload(self._service.reset(self._capability)),
                )
        except ControlAccessError:
            return _json_response(
                HTTPStatus.FORBIDDEN,
                {"reason_code": "control.access_denied"},
            )
        return _json_response(
            HTTPStatus.NOT_FOUND,
            {"reason_code": "http.not_found"},
        )


class _BodyReader(Protocol):
    def read(self, size: int = -1) -> bytes:
        """Read request bytes."""
        ...


class _StartResponse(Protocol):
    def __call__(
        self,
        status: str,
        headers: list[tuple[str, str]],
        exc_info: object | None = None,
    ) -> object:
        """Start one WSGI response."""
        ...


class _HttpHandler(Protocol):
    def handle(self, request: HttpRequest) -> HttpResponse:
        """Handle one normalized HTTP request."""
        ...


class WsgiAdapter:
    """Expose either route set as a standard-library WSGI application."""

    def __init__(self, handler: _HttpHandler) -> None:
        """Wrap a route handler."""
        self._handler = handler

    def __call__(
        self,
        environment: Mapping[str, object],
        start_response: _StartResponse,
    ) -> Iterable[bytes]:
        """Translate WSGI state into the immutable request/response types."""
        raw_length = environment.get("CONTENT_LENGTH", "")
        try:
            content_length = int(str(raw_length)) if raw_length else 0
        except ValueError:
            content_length = 0
        stream = cast("_BodyReader | None", environment.get("wsgi.input"))
        body = stream.read(content_length) if stream is not None else b""
        headers = tuple(
            (name, str(environment[key]))
            for name, key in (
                ("Authorization", "HTTP_AUTHORIZATION"),
                ("Content-Type", "CONTENT_TYPE"),
                ("Cookie", "HTTP_COOKIE"),
            )
            if key in environment
        )
        request = HttpRequest(
            method=str(environment.get("REQUEST_METHOD", "GET")).upper(),
            path=str(environment.get("PATH_INFO", "/")),
            headers=headers,
            body=body,
        )
        response = self._handler.handle(request)
        phrase = HTTPStatus(response.status_code).phrase
        start_response(
            f"{response.status_code} {phrase}",
            list(response.headers),
        )
        return (response.body,)


__all__ = [
    "AgentHttpApplication",
    "ControlHttpApplication",
    "HttpRequest",
    "HttpResponse",
    "JsonValue",
    "WsgiAdapter",
]
