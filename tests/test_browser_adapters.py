"""Mapping and known-UI integration tests for both browser adapters."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from http import HTTPStatus
from io import BytesIO
from pathlib import Path
from typing import cast
from urllib.parse import urlencode, urlsplit

import pytest

from agentbench.browser_adapters import (
    InProcessPlaywrightAdapter,
    MCPBrowserAdapter,
)
from agentbench.browser_contract import (
    AccessibilitySnapshotRequest,
    AccessibilitySnapshotResult,
    ActionResult,
    BrowserAction,
    BrowserActionPolicy,
    BrowserAdapter,
    BrowserAdapterError,
    BrowserEffectBoundary,
    BrowserErrorCode,
    BrowserEventKind,
    BrowserRequest,
    BrowserResult,
    BrowserToolError,
    BrowserToolExecutor,
    ClickRequest,
    DialogAction,
    DialogResult,
    DownloadRequest,
    DownloadResult,
    FillRequest,
    FillSecretRequest,
    HandleDialogRequest,
    HoverRequest,
    MouseButton,
    NavigateRequest,
    NavigationResult,
    PressKeyRequest,
    ResizeRequest,
    ScreenshotRequest,
    ScreenshotResult,
    StableElementRef,
    browser_action,
)
from agentbench.known_ui import (
    PUBLIC_COMPANY_CODE,
    PUBLIC_PASSWORD,
    PUBLIC_USERNAME,
    KnownUiApplication,
    known_ui_service,
)
from agentbench.policy import (
    EffectivePolicy,
    Environment,
    RuntimeConfiguration,
    resolve_runtime_policy,
)
from agentbench.simulator import ControlCapability, SimulatorService
from agentbench.simulator_http import WsgiAdapter

ORIGIN = "http://edi.localhost"
REF = StableElementRef("page-1", "snapshot-1", "element-1")
CONTROL_CAPABILITY = ControlCapability("t08-known-ui-control")


def _runtime_policy() -> EffectivePolicy:
    return resolve_runtime_policy(
        RuntimeConfiguration(
            environment=Environment.BENCHMARK,
            allowed_origins=(ORIGIN,),
        )
    )


def _action_policy() -> BrowserActionPolicy:
    return BrowserActionPolicy(
        allowed_actions=frozenset(BrowserAction),
        allow_downloads=True,
        allow_dialogs=True,
        allow_popups=True,
    )


def _boundary(action: BrowserAction) -> BrowserEffectBoundary:
    return BrowserEffectBoundary(
        runtime_policy=_runtime_policy(),
        action_policy=_action_policy(),
        request_action=action,
    )


WireCase = tuple[
    BrowserRequest,
    str,
    Mapping[str, object],
    Mapping[str, object],
    BrowserResult,
]

WIRE_CASES: tuple[WireCase, ...] = (
    (
        AccessibilitySnapshotRequest(),
        "accessibility_snapshot",
        {},
        {
            "kind": "accessibility_snapshot",
            "url": ORIGIN,
            "page_id": "page-1",
            "snapshot_id": "snapshot-1",
            "nodes": [
                {
                    "role": "button",
                    "name": "Submit",
                    "disabled": False,
                    "ref": {
                        "page_id": "page-1",
                        "snapshot_id": "snapshot-1",
                        "element_id": "element-1",
                    },
                }
            ],
        },
        AccessibilitySnapshotResult(
            ORIGIN,
            "page-1",
            "snapshot-1",
            nodes=(),
        ),
    ),
    (
        ScreenshotRequest(full_page=True),
        "screenshot",
        {"full_page": True},
        {
            "kind": "screenshot",
            "url": ORIGIN,
            "artifact_id": "shot-1",
            "width": 1280,
            "height": 720,
        },
        ScreenshotResult(ORIGIN, "shot-1", 1280, 720),
    ),
    (
        ClickRequest(REF, MouseButton.SECONDARY),
        "click",
        {"ref": REF.to_safe_dict(), "button": "secondary"},
        {"kind": "action", "url": ORIGIN},
        ActionResult(ORIGIN),
    ),
    (
        FillRequest(REF, "visible value"),
        "fill",
        {"ref": REF.to_safe_dict(), "value": "visible value"},
        {"kind": "action", "url": ORIGIN},
        ActionResult(ORIGIN),
    ),
    (
        HoverRequest(REF),
        "hover",
        {"ref": REF.to_safe_dict()},
        {"kind": "action", "url": ORIGIN},
        ActionResult(ORIGIN),
    ),
    (
        PressKeyRequest("Enter", REF),
        "press_key",
        {"key": "Enter", "ref": REF.to_safe_dict()},
        {"kind": "action", "url": ORIGIN},
        ActionResult(ORIGIN),
    ),
    (
        ResizeRequest(1440, 900),
        "resize",
        {"width": 1440, "height": 900},
        {"kind": "action", "url": ORIGIN},
        ActionResult(ORIGIN),
    ),
    (
        DownloadRequest(REF),
        "download",
        {"ref": REF.to_safe_dict()},
        {
            "kind": "download",
            "url": ORIGIN,
            "artifact_id": "download-1",
            "suggested_filename": "orders.csv",
            "sha256": "c" * 64,
            "size_bytes": 8,
        },
        DownloadResult(ORIGIN, "download-1", "orders.csv", "c" * 64, 8),
    ),
    (
        HandleDialogRequest(DialogAction.DISMISS, "safe prompt response"),
        "handle_dialog",
        {"action": "dismiss", "prompt_text": "safe prompt response"},
        {"kind": "dialog", "url": ORIGIN, "action": "dismiss"},
        DialogResult(ORIGIN, DialogAction.DISMISS),
    ),
    (
        NavigateRequest(f"{ORIGIN}/login"),
        "navigate",
        {"url": f"{ORIGIN}/login"},
        {"kind": "navigation", "url": f"{ORIGIN}/login"},
        NavigationResult(f"{ORIGIN}/login"),
    ),
    (
        FillSecretRequest(REF, "credential-handle"),
        "fill_secret",
        {"ref": REF.to_safe_dict(), "secret_handle": "credential-handle"},
        {"kind": "action", "url": ORIGIN},
        ActionResult(ORIGIN),
    ),
)


@dataclass(slots=True)
class RecordingDriver:
    """Deterministic in-process provider seam."""

    response: object
    calls: list[tuple[str, Mapping[str, object]]] = field(default_factory=list)
    error: Exception | None = None

    def perform(
        self,
        action: str,
        arguments: Mapping[str, object],
        boundary: BrowserEffectBoundary,
    ) -> Mapping[str, object]:
        """Record and return one deterministic in-process response."""
        del boundary
        self.calls.append((action, arguments))
        if self.error is not None:
            raise self.error
        return cast("Mapping[str, object]", self.response)


@dataclass(slots=True)
class RecordingEndpoint:
    """Deterministic fake MCP endpoint with observable allowlisted calls."""

    response: object
    calls: list[tuple[str, Mapping[str, object]]] = field(default_factory=list)
    error: Exception | None = None

    def call_tool(
        self,
        tool_name: str,
        arguments: Mapping[str, object],
        boundary: BrowserEffectBoundary,
    ) -> Mapping[str, object]:
        """Record and return one deterministic MCP response."""
        del boundary
        self.calls.append((tool_name, arguments))
        if self.error is not None:
            raise self.error
        return cast("Mapping[str, object]", self.response)


@pytest.mark.parametrize("adapter_kind", ["in_process", "mcp"])
@pytest.mark.parametrize("case", WIRE_CASES)
def test_both_adapters_pass_the_same_mapping_contract(
    adapter_kind: str,
    case: WireCase,
) -> None:
    """Both adapters map every request and result through the same wire schema."""
    browser_request, action_name, arguments, response, expected = case
    provider: RecordingDriver | RecordingEndpoint
    adapter: BrowserAdapter
    if adapter_kind == "in_process":
        provider = RecordingDriver(response)
        adapter = InProcessPlaywrightAdapter(provider)
    else:
        provider = RecordingEndpoint(response)
        adapter = MCPBrowserAdapter(provider)

    result = adapter.dispatch(
        browser_request, _boundary(browser_action(browser_request))
    )

    if isinstance(result, AccessibilitySnapshotResult):
        assert result.url == expected.url
        assert result.page_id == "page-1"
        assert result.snapshot_id == "snapshot-1"
        assert result.nodes[0].name == "Submit"
        assert result.nodes[0].ref == REF
    else:
        assert result == expected
    if isinstance(provider, RecordingDriver):
        assert provider.calls == [(action_name, arguments)]
    else:
        assert provider.calls == [(f"browser.{action_name}", arguments)]


@pytest.mark.parametrize("adapter_kind", ["in_process", "mcp"])
@pytest.mark.parametrize(
    "bad_response",
    [
        None,
        {"kind": "action"},
        {"kind": "navigation", "url": ORIGIN},
        {"kind": "action", "url": "http://outside.localhost"},
    ],
)
def test_adapters_reject_invalid_or_policy_escaping_results(
    adapter_kind: str,
    bad_response: object,
) -> None:
    """Malformed, mismatched, and forbidden-origin provider output fails closed."""
    provider: RecordingDriver | RecordingEndpoint
    adapter: BrowserAdapter
    if adapter_kind == "in_process":
        provider = RecordingDriver(bad_response)
        adapter = InProcessPlaywrightAdapter(provider)
    else:
        provider = RecordingEndpoint(bad_response)
        adapter = MCPBrowserAdapter(provider)

    with pytest.raises(BrowserAdapterError) as captured:
        adapter.dispatch(ClickRequest(REF), _boundary(BrowserAction.CLICK))

    assert captured.value.reason_code in {
        BrowserErrorCode.INVALID_ADAPTER_RESULT,
        BrowserErrorCode.REDIRECT_DENIED,
    }


@pytest.mark.parametrize("adapter_kind", ["in_process", "mcp"])
def test_provider_exception_is_normalized_without_reflecting_text(
    adapter_kind: str,
) -> None:
    """Provider-specific exception messages never cross the adapter boundary."""
    provider_message = "provider token=never-reflect"
    provider: RecordingDriver | RecordingEndpoint
    adapter: BrowserAdapter
    if adapter_kind == "in_process":
        provider = RecordingDriver({}, error=RuntimeError(provider_message))
        adapter = InProcessPlaywrightAdapter(provider)
    else:
        provider = RecordingEndpoint({}, error=RuntimeError(provider_message))
        adapter = MCPBrowserAdapter(provider)

    with pytest.raises(BrowserAdapterError) as captured:
        adapter.dispatch(ClickRequest(REF), _boundary(BrowserAction.CLICK))

    assert captured.value.reason_code is BrowserErrorCode.ADAPTER_FAILURE
    assert provider_message not in repr(captured.value)


def test_mcp_uses_only_statically_allowlisted_browser_tool_names() -> None:
    """The MCP mapping has no dynamic arbitrary-tool escape hatch."""
    names: list[str] = []
    for browser_request, action_name, _, response, _ in WIRE_CASES:
        endpoint = RecordingEndpoint(response)
        adapter = MCPBrowserAdapter(endpoint)
        adapter.dispatch(browser_request, _boundary(browser_action(browser_request)))
        names.append(endpoint.calls[0][0])
        assert endpoint.calls[0][0] == f"browser.{action_name}"

    assert len(names) == len(set(names))
    assert all(
        fragment not in name
        for name in names
        for fragment in ("javascript", "network", "filesystem", "database", "oracle")
    )


def test_cross_snapshot_accessibility_reference_is_rejected() -> None:
    """A provider cannot smuggle a reference scoped to another snapshot."""
    driver = RecordingDriver(
        {
            "kind": "accessibility_snapshot",
            "url": ORIGIN,
            "page_id": "page-1",
            "snapshot_id": "snapshot-1",
            "nodes": [
                {
                    "role": "button",
                    "name": "Submit",
                    "disabled": False,
                    "ref": {
                        "page_id": "page-1",
                        "snapshot_id": "snapshot-other",
                        "element_id": "element-1",
                    },
                }
            ],
        }
    )

    with pytest.raises(BrowserAdapterError) as captured:
        InProcessPlaywrightAdapter(driver).dispatch(
            AccessibilitySnapshotRequest(),
            _boundary(BrowserAction.ACCESSIBILITY_SNAPSHOT),
        )

    assert captured.value.reason_code is BrowserErrorCode.INVALID_ADAPTER_RESULT


def test_core_modules_do_not_import_playwright_or_mcp_implementation_types() -> None:
    """Core contracts depend only on local protocols, never provider packages."""
    repository_root = Path(__file__).resolve().parents[1]
    sources = [
        (repository_root / "src" / "agentbench" / filename).read_text(encoding="utf-8")
        for filename in ("browser_contract.py", "browser_adapters.py")
    ]
    import_pattern = re.compile(
        r"^(?:from|import)\s+(?:playwright|mcp)(?:[.\s]|$)",
        re.MULTILINE,
    )

    assert all(import_pattern.search(source) is None for source in sources)


class KnownUiWsgiDriver:
    """Small browser-driver test double over the real known-UI WSGI boundary."""

    def __init__(self, service: SimulatorService) -> None:
        """Bind the actual known UI behind its WSGI adapter."""
        self._application = WsgiAdapter(KnownUiApplication(service))
        self._cookie: str | None = None
        self._document = b""
        self._page_id = "known-ui-page"
        self._snapshot_number = 0
        self._snapshot_id: str | None = None
        self._elements: dict[str, str] = {}
        self._fields: dict[str, str] = {}
        self._secrets = {"public-login-password": PUBLIC_PASSWORD}
        self.current_url = ORIGIN

    @property
    def document(self) -> bytes:
        """Return the current authorized HTML response."""
        return self._document

    def _request(
        self,
        method: str,
        path: str,
        boundary: BrowserEffectBoundary,
        *,
        form: Sequence[tuple[str, str]] = (),
    ) -> None:
        body = urlencode(form).encode() if form else b""
        captured: dict[str, object] = {}

        def start_response(
            status: str,
            headers: list[tuple[str, str]],
            exc_info: object | None = None,
        ) -> object:
            del exc_info
            captured["status"] = status
            captured["headers"] = headers
            return None

        environment: dict[str, object] = {
            "CONTENT_LENGTH": str(len(body)),
            "PATH_INFO": path,
            "REQUEST_METHOD": method,
            "wsgi.input": BytesIO(body),
        }
        if form:
            environment["CONTENT_TYPE"] = "application/x-www-form-urlencoded"
        if self._cookie is not None:
            environment["HTTP_COOKIE"] = self._cookie
        response_body = b"".join(self._application(environment, start_response))
        status = int(str(captured["status"]).split(maxsplit=1)[0])
        headers = cast("list[tuple[str, str]]", captured["headers"])
        set_cookie = next(
            (value for name, value in headers if name == "Set-Cookie"),
            None,
        )
        if set_cookie is not None:
            self._cookie = set_cookie.split(";", maxsplit=1)[0]
        if status == HTTPStatus.SEE_OTHER:
            location = next(value for name, value in headers if name == "Location")
            target = f"{ORIGIN}{location}"
            boundary.authorize_redirect(target)
            self._request("GET", location, boundary)
            return
        if status >= HTTPStatus.BAD_REQUEST:
            raise BrowserAdapterError(BrowserErrorCode.ADAPTER_FAILURE)
        self.current_url = f"{ORIGIN}{path}"
        self._document = response_body
        self._snapshot_id = None
        self._elements.clear()

    def _wire_ref(self, element_id: str) -> dict[str, str]:
        if self._snapshot_id is None:
            raise BrowserAdapterError(BrowserErrorCode.STALE_REFERENCE)
        return {
            "page_id": self._page_id,
            "snapshot_id": self._snapshot_id,
            "element_id": element_id,
        }

    def _node(
        self,
        element_id: str,
        *,
        role: str,
        name: str,
        operation: str,
    ) -> dict[str, object]:
        if name.encode() not in self._document:
            raise BrowserAdapterError(BrowserErrorCode.INVALID_ADAPTER_RESULT)
        self._elements[element_id] = operation
        return {
            "role": role,
            "name": name,
            "disabled": False,
            "ref": self._wire_ref(element_id),
        }

    def _snapshot_nodes(self) -> list[dict[str, object]]:
        path = urlsplit(self.current_url).path
        if path == "/profiles/b":
            return [
                self._node(
                    "company",
                    role="textbox",
                    name="Company code",
                    operation="field:company_code",
                ),
                self._node(
                    "username",
                    role="textbox",
                    name="Username",
                    operation="field:username",
                ),
                self._node(
                    "password",
                    role="textbox",
                    name="Password",
                    operation="field:password",
                ),
                self._node(
                    "sign-in",
                    role="button",
                    name="Sign in",
                    operation="submit:login",
                ),
            ]
        if path == "/profiles/b/home":
            return [
                self._node(
                    "open-orders",
                    role="link",
                    name="Open orders",
                    operation="get:/profiles/b/orders/page/1",
                )
            ]
        if path == "/profiles/b/orders/page/1":
            if b"PO-100" not in self._document:
                raise BrowserAdapterError(BrowserErrorCode.INVALID_ADAPTER_RESULT)
            return [
                self._node(
                    "review-po-100",
                    role="link",
                    name="Review",
                    operation="get:/profiles/b/orders/PO-100",
                )
            ]
        if path == "/profiles/b/orders/PO-100":
            return [
                self._node(
                    "review-registration",
                    role="button",
                    name="Review registration",
                    operation="dialog",
                ),
                self._node(
                    "confirm-registration",
                    role="button",
                    name="Confirm",
                    operation="submit:confirm",
                ),
            ]
        return []

    def _resolve_operation(self, arguments: Mapping[str, object]) -> str:
        raw_ref = arguments.get("ref")
        if not isinstance(raw_ref, Mapping):
            raise BrowserAdapterError(BrowserErrorCode.STALE_REFERENCE)
        if (
            raw_ref.get("page_id") != self._page_id
            or raw_ref.get("snapshot_id") != self._snapshot_id
        ):
            raise BrowserAdapterError(BrowserErrorCode.STALE_REFERENCE)
        element_id = raw_ref.get("element_id")
        if not isinstance(element_id, str) or element_id not in self._elements:
            raise BrowserAdapterError(BrowserErrorCode.STALE_REFERENCE)
        return self._elements[element_id]

    def _click(
        self,
        arguments: Mapping[str, object],
        boundary: BrowserEffectBoundary,
    ) -> None:
        operation = self._resolve_operation(arguments)
        if operation.startswith("get:"):
            self._request("GET", operation.removeprefix("get:"), boundary)
            return
        if operation == "dialog":
            boundary.authorize_dialog()
            return
        if operation == "submit:login":
            try:
                form = (
                    ("company_code", self._fields["company_code"]),
                    ("username", self._fields["username"]),
                    ("password", self._fields["password"]),
                )
            except KeyError:
                raise BrowserAdapterError(BrowserErrorCode.ADAPTER_FAILURE) from None
            self._request("POST", "/profiles/b/login", boundary, form=form)
            return
        if operation == "submit:confirm":
            required_markers = (
                b"PO-100",
                b"PART-100-A",
                b"PART-100-B",
                b"cat-100-a",
                b"cat-100-b",
            )
            if any(marker not in self._document for marker in required_markers):
                raise BrowserAdapterError(BrowserErrorCode.INVALID_ADAPTER_RESULT)
            self._request(
                "POST",
                "/profiles/b/register",
                boundary,
                form=(
                    ("order_no", "PO-100"),
                    ("part_no", "PART-100-A"),
                    ("catalog_item_id", "cat-100-a"),
                    ("quantity", "2"),
                    ("part_no", "PART-100-B"),
                    ("catalog_item_id", "cat-100-b"),
                    ("quantity", "4"),
                ),
            )
            return
        raise BrowserAdapterError(BrowserErrorCode.INVALID_ADAPTER_RESULT)

    def perform(
        self,
        action: str,
        arguments: Mapping[str, object],
        boundary: BrowserEffectBoundary,
    ) -> Mapping[str, object]:
        """Perform the golden subset while enforcing stable references."""
        if action == BrowserAction.NAVIGATE:
            url = arguments.get("url")
            if not isinstance(url, str):
                raise BrowserAdapterError(BrowserErrorCode.INVALID_ADAPTER_RESULT)
            self._request("GET", urlsplit(url).path, boundary)
            return {"kind": "navigation", "url": self.current_url}
        if action == BrowserAction.ACCESSIBILITY_SNAPSHOT:
            self._snapshot_number += 1
            self._snapshot_id = f"snapshot-{self._snapshot_number}"
            self._elements.clear()
            nodes = self._snapshot_nodes()
            return {
                "kind": "accessibility_snapshot",
                "url": self.current_url,
                "page_id": self._page_id,
                "snapshot_id": self._snapshot_id,
                "nodes": nodes,
            }
        if action in {BrowserAction.FILL, BrowserAction.FILL_SECRET}:
            operation = self._resolve_operation(arguments)
            if not operation.startswith("field:"):
                raise BrowserAdapterError(BrowserErrorCode.INVALID_ADAPTER_RESULT)
            field_name = operation.removeprefix("field:")
            if action == BrowserAction.FILL:
                value = arguments.get("value")
            else:
                handle = arguments.get("secret_handle")
                value = self._secrets.get(handle) if isinstance(handle, str) else None
            if not isinstance(value, str):
                raise BrowserAdapterError(BrowserErrorCode.ADAPTER_FAILURE)
            self._fields[field_name] = value
            return {"kind": "action", "url": self.current_url}
        if action == BrowserAction.CLICK:
            self._click(arguments, boundary)
            return {"kind": "action", "url": self.current_url}
        raise BrowserAdapterError(BrowserErrorCode.ADAPTER_FAILURE)


def _successful_result(
    executor: BrowserToolExecutor,
    driver: KnownUiWsgiDriver,
    browser_request: BrowserRequest,
    elapsed: float,
) -> BrowserResult:
    call = executor.invoke(
        browser_request,
        current_url=driver.current_url,
        elapsed_seconds=elapsed,
    )
    assert not isinstance(call.outcome, BrowserToolError)
    return call.outcome


def _ref_named(
    result: BrowserResult,
    name: str,
) -> StableElementRef:
    assert isinstance(result, AccessibilitySnapshotResult)
    ref = next(node.ref for node in result.nodes if node.name == name)
    assert ref is not None
    return ref


def test_in_process_adapter_known_ui_wsgi_golden_path_and_stale_ref() -> None:
    """The adapter completes a real T06 login-to-confirmation path via WSGI."""
    service = known_ui_service(CONTROL_CAPABILITY)
    driver = KnownUiWsgiDriver(service)
    executor = BrowserToolExecutor(
        runtime_policy=_runtime_policy(),
        action_policy=_action_policy(),
        adapter=InProcessPlaywrightAdapter(driver),
    )
    elapsed = 0.0

    _successful_result(
        executor,
        driver,
        NavigateRequest(f"{ORIGIN}/profiles/b"),
        elapsed,
    )
    elapsed += 1
    login = _successful_result(
        executor,
        driver,
        AccessibilitySnapshotRequest(),
        elapsed,
    )
    company_ref = _ref_named(login, "Company code")
    username_ref = _ref_named(login, "Username")
    password_ref = _ref_named(login, "Password")
    sign_in_ref = _ref_named(login, "Sign in")
    for browser_request in (
        FillRequest(company_ref, PUBLIC_COMPANY_CODE),
        FillRequest(username_ref, PUBLIC_USERNAME),
        FillSecretRequest(password_ref, "public-login-password"),
        ClickRequest(sign_in_ref),
    ):
        elapsed += 1
        _successful_result(executor, driver, browser_request, elapsed)

    elapsed += 1
    home = _successful_result(
        executor,
        driver,
        AccessibilitySnapshotRequest(),
        elapsed,
    )
    elapsed += 1
    _successful_result(
        executor,
        driver,
        ClickRequest(_ref_named(home, "Open orders")),
        elapsed,
    )
    elapsed += 1
    order_page = _successful_result(
        executor,
        driver,
        AccessibilitySnapshotRequest(),
        elapsed,
    )
    elapsed += 1
    _successful_result(
        executor,
        driver,
        ClickRequest(_ref_named(order_page, "Review")),
        elapsed,
    )
    elapsed += 1
    detail = _successful_result(
        executor,
        driver,
        AccessibilitySnapshotRequest(),
        elapsed,
    )
    elapsed += 1
    review_call = executor.invoke(
        ClickRequest(_ref_named(detail, "Review registration")),
        current_url=driver.current_url,
        elapsed_seconds=elapsed,
    )
    assert review_call.succeeded
    assert review_call.events[-1].effects
    elapsed += 1
    _successful_result(
        executor,
        driver,
        ClickRequest(_ref_named(detail, "Confirm")),
        elapsed,
    )

    assert service.business_mutation_count == 2
    assert b"Registration completed." in driver.document
    trace = repr(executor.events)
    assert PUBLIC_PASSWORD not in trace
    assert "public-login-password" not in trace
    assert all(
        event.kind is not BrowserEventKind.POLICY_DENIED for event in executor.events
    )

    elapsed += 1
    stale = executor.invoke(
        ClickRequest(sign_in_ref),
        current_url=driver.current_url,
        elapsed_seconds=elapsed,
    )
    assert isinstance(stale.outcome, BrowserToolError)
    assert stale.outcome.reason_code is BrowserErrorCode.STALE_REFERENCE
