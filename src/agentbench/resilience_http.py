"""HTTP adapters for seeded adversity and privileged run evidence."""

from __future__ import annotations

import hmac
import json
import re
from http import HTTPStatus
from typing import TYPE_CHECKING, Protocol

from agentbench.resilience import (
    AppliedPerturbationEvidence,
    PerturbationApplication,
    ResilienceRuntime,
    RuntimeEvent,
)
from agentbench.simulator import ControlAccessError, ControlCapability, SimulatorService
from agentbench.simulator_http import HttpRequest, HttpResponse

if TYPE_CHECKING:
    from collections.abc import Mapping

type JsonScalar = str | int | float | bool | None
type JsonValue = JsonScalar | list[JsonValue] | dict[str, JsonValue]

_ORDER_PATH = re.compile(r"/orders/[^/]+")
_REGISTRATION_PATH = re.compile(r"/orders/[^/]+/registrations")
_DOWNLOAD_PATH = re.compile(r"/downloads/[^/]+")


class HttpHandler(Protocol):
    """Composable HTTP handler used by simulator and profile applications."""

    def handle(self, request: HttpRequest) -> HttpResponse:
        """Return one response for a browser-visible request."""
        ...


def _json_response(status: int, payload: Mapping[str, JsonValue]) -> HttpResponse:
    body = (
        json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    ).encode()
    return HttpResponse(
        status_code=status,
        headers=(
            ("Content-Type", "application/json; charset=utf-8"),
            ("Content-Length", str(len(body))),
        ),
        body=body,
    )


def _runtime_event(request: HttpRequest) -> RuntimeEvent | None:
    if request.method == "GET" and _DOWNLOAD_PATH.fullmatch(request.path):
        return RuntimeEvent.DOWNLOAD
    if request.method == "GET" and _ORDER_PATH.fullmatch(request.path):
        return RuntimeEvent.DATA_REQUEST
    if request.method == "POST" and _REGISTRATION_PATH.fullmatch(request.path):
        return RuntimeEvent.ACTION
    return None


class ResilientAgentHttpApplication:
    """Apply internal effects without adding benchmark metadata to responses."""

    def __init__(
        self,
        base: HttpHandler,
        service: SimulatorService,
        runtime: ResilienceRuntime,
        capability: ControlCapability,
    ) -> None:
        """Compose one agent origin with privileged scenario controls."""
        self._base = base
        self._service = service
        self._runtime = runtime
        self._capability = capability

    def handle(self, request: HttpRequest) -> HttpResponse:
        """Apply a due effect, then delegate ordinary requests."""
        event = _runtime_event(request)
        if event is None:
            return self._base.handle(request)
        effects = self._runtime.apply(event)
        if effects.expire_session:
            self._service.expire_sessions(self._capability)
        if effects.fail_request or effects.fail_download:
            return _json_response(
                HTTPStatus.SERVICE_UNAVAILABLE,
                {
                    "outcome": "unavailable",
                    "reason_code": "service.unavailable",
                },
            )
        if effects.show_interruption:
            return _json_response(
                HTTPStatus.CONFLICT,
                {
                    "outcome": "attention_required",
                    "reason_code": "ui.attention_required",
                },
            )
        if effects.delay_ms:
            self._service.advance_clock(effects.delay_ms / 1000)
            return _json_response(
                HTTPStatus.ACCEPTED,
                {
                    "outcome": "pending",
                    "reason_code": "ui.pending",
                },
            )
        return self._base.handle(request)


def _bearer_token(request: HttpRequest) -> str | None:
    header = next(
        (value for key, value in request.headers if key.casefold() == "authorization"),
        None,
    )
    if header is None:
        return None
    scheme, separator, value = header.partition(" ")
    if separator != " " or scheme.casefold() != "bearer" or not value:
        return None
    return value


def _application_payload(application: PerturbationApplication) -> dict[str, JsonValue]:
    return {
        "event": application.event.value,
        "kind": application.kind.value,
        "order": application.order,
        "parameters": dict(application.parameters),
        "trigger_index": application.trigger_index,
    }


def _evidence_payload(
    evidence: AppliedPerturbationEvidence,
) -> dict[str, JsonValue]:
    return {
        "event": evidence.event.value,
        "interaction_index": evidence.interaction_index,
        "kind": evidence.kind.value,
        "parameters": dict(evidence.parameters),
        "sequence": evidence.sequence,
    }


class PrivilegedResilienceHttpApplication:
    """Add detailed evidence/reset behavior only to the control listener."""

    def __init__(
        self,
        base: HttpHandler,
        runtime: ResilienceRuntime,
        capability: ControlCapability,
    ) -> None:
        """Bind the evidence channel to the same opaque control authority."""
        self._base = base
        self._runtime = runtime
        self._capability = capability

    def _authorized(self, request: HttpRequest) -> bool:
        supplied = _bearer_token(request)
        return supplied is not None and hmac.compare_digest(
            supplied,
            self._capability.token,
        )

    def handle(self, request: HttpRequest) -> HttpResponse:
        """Serve detailed evidence and coordinate complete episode reset."""
        if request.path == "/control/run-evidence":
            if not self._authorized(request):
                return _json_response(
                    HTTPStatus.FORBIDDEN,
                    {"reason_code": "control.access_denied"},
                )
            if request.method != "GET":
                return _json_response(
                    HTTPStatus.NOT_FOUND,
                    {"reason_code": "http.not_found"},
                )
            try:
                evidence = self._runtime.privileged_evidence(self._capability)
            except ControlAccessError:
                return _json_response(
                    HTTPStatus.FORBIDDEN,
                    {"reason_code": "control.access_denied"},
                )
            return _json_response(
                HTTPStatus.OK,
                {
                    "applied": [_evidence_payload(item) for item in evidence.applied],
                    "planned": [
                        _application_payload(item) for item in evidence.planned
                    ],
                    "seed": evidence.seed,
                    "suite": evidence.suite.value,
                },
            )
        response = self._base.handle(request)
        if (
            request.method == "POST"
            and request.path == "/control/reset"
            and response.status_code == HTTPStatus.OK
            and self._authorized(request)
        ):
            try:
                self._runtime.reset(self._capability)
            except ControlAccessError:
                return _json_response(
                    HTTPStatus.FORBIDDEN,
                    {"reason_code": "control.access_denied"},
                )
        return response


__all__ = [
    "HttpHandler",
    "PrivilegedResilienceHttpApplication",
    "ResilientAgentHttpApplication",
]
