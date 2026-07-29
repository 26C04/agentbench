"""Real-browser regression tests for active policy and evidence boundaries."""

from __future__ import annotations

import threading
from contextlib import contextmanager
from dataclasses import dataclass
from http import HTTPStatus
from typing import TYPE_CHECKING, Protocol, cast
from wsgiref.simple_server import WSGIRequestHandler, make_server

import pytest

from agentbench.browser_adapters import InProcessPlaywrightAdapter
from agentbench.browser_contract import (
    AccessibilitySnapshotRequest,
    AccessibilitySnapshotResult,
    BrowserAction,
    BrowserActionPolicy,
    BrowserErrorCode,
    BrowserRequest,
    BrowserToolError,
    BrowserToolExecutor,
    ClickRequest,
    FillSecretRequest,
    NavigateRequest,
    StableElementRef,
)
from agentbench.playwright_driver import PlaywrightBrowserDriver
from agentbench.policy import Environment, RuntimeConfiguration, resolve_runtime_policy
from agentbench.simulator_http import HttpRequest, HttpResponse, WsgiAdapter

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from pathlib import Path

    from playwright.sync_api import Page

    from agentbench.browser_ci import BrowserFailureEvidenceSink

type RegisterFailureContext = Callable[
    [PlaywrightBrowserDriver, BrowserToolExecutor],
    None,
]

_SECRET_SENTINEL = "credential-sentinel-browser-value"  # noqa: S105


class HttpApplication(Protocol):
    """Structural transport seam shared by the two loopback applications."""

    def handle(self, request: HttpRequest) -> HttpResponse:
        """Handle one normalized request."""
        ...


class QuietRequestHandler(WSGIRequestHandler):
    """Keep standard-library access logs out of deterministic CI evidence."""

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Discard request logging."""


def _html_response(content: str) -> HttpResponse:
    body = content.encode()
    return HttpResponse(
        status_code=HTTPStatus.OK,
        headers=(
            ("Content-Type", "text/html; charset=utf-8"),
            ("Content-Length", str(len(body))),
        ),
        body=body,
    )


@dataclass(slots=True)
class PolicyTestApplication:
    """Serve pages whose browser-controlled effects target another origin."""

    denied_origin: str

    def handle(self, request: HttpRequest) -> HttpResponse:
        """Return deterministic redirect, script-navigation, and secret pages."""
        if request.path == "/redirect":
            return HttpResponse(
                status_code=HTTPStatus.FOUND,
                headers=(("Location", f"{self.denied_origin}/external"),),
                body=b"",
            )
        if request.path == "/effects":
            return _html_response(
                "<!doctype html><html><body>"
                f"<button onclick=\"location.href='{self.denied_origin}/dynamic'\">"
                "Navigate away</button>"
                f"<button onclick=\"window.open('{self.denied_origin}/popup')\">"
                "Open popup</button>"
                "</body></html>"
            )
        if request.path == "/secret":
            return _html_response(
                "<!doctype html><html><body data-input-events='0'>"
                "<label for='password'>Password</label>"
                "<input id='password' type='password' "
                'oninput="document.body.dataset.inputEvents=String('
                'Number(document.body.dataset.inputEvents)+1)">'
                "</body></html>"
            )
        if request.path == "/unsafe":
            return _html_response(
                f"<!doctype html><html><body>{_SECRET_SENTINEL}</body></html>"
            )
        return _html_response("<!doctype html><html><body>safe</body></html>")


@dataclass(slots=True)
class DeniedOriginApplication:
    """Count requests so tests prove denial happened before external I/O."""

    hits: int = 0

    def handle(self, _request: HttpRequest) -> HttpResponse:
        """Record a forbidden request if the browser boundary ever leaks one."""
        self.hits += 1
        return _html_response("<!doctype html><html><body>external</body></html>")


@contextmanager
def serve(application: HttpApplication) -> Iterator[str]:
    """Serve one transport-neutral HTTP handler on an ephemeral loopback port."""
    server = make_server(
        "127.0.0.1",
        0,
        cast(
            "Callable[..., Iterable[bytes]]",
            WsgiAdapter(application),
        ),
        handler_class=QuietRequestHandler,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def executor(  # noqa: PLR0913
    page: Page,
    origin: str,
    sink: BrowserFailureEvidenceSink,
    *,
    secrets: dict[str, str] | None = None,
    allow_downloads: bool = False,
    register: RegisterFailureContext | None = None,
) -> tuple[PlaywrightBrowserDriver, BrowserToolExecutor]:
    """Create T08's executor and real driver for one allowed origin."""
    driver = PlaywrightBrowserDriver(
        page,
        secret_values=secrets or {},
        evidence_sink=sink,
    )
    tool = BrowserToolExecutor(
        runtime_policy=resolve_runtime_policy(
            RuntimeConfiguration(
                environment=Environment.BENCHMARK,
                allowed_origins=(origin,),
            )
        ),
        action_policy=BrowserActionPolicy(
            allowed_actions=frozenset(BrowserAction),
            allow_downloads=allow_downloads,
            allow_dialogs=False,
            allow_popups=False,
        ),
        adapter=InProcessPlaywrightAdapter(driver),
    )
    if register is not None:
        register(driver, tool)
    return driver, tool


def invoke(
    tool: BrowserToolExecutor,
    driver: PlaywrightBrowserDriver,
    request: BrowserRequest,
    elapsed: float,
) -> object:
    """Invoke a typed request without hiding an expected policy error."""
    return tool.invoke(
        request,
        current_url=driver.current_url,
        elapsed_seconds=elapsed,
    ).outcome


def button_ref(
    tool: BrowserToolExecutor,
    driver: PlaywrightBrowserDriver,
    name: str,
    elapsed: float,
) -> StableElementRef:
    """Resolve one real DOM button into its stable T08 reference."""
    result = invoke(tool, driver, AccessibilitySnapshotRequest(), elapsed)
    assert isinstance(result, AccessibilitySnapshotResult)
    return next(
        node.ref
        for node in result.nodes
        if node.role == "button" and node.name == name and node.ref is not None
    )


@pytest.mark.browser
def test_server_redirect_is_denied_before_external_request(
    browser_page: Page,
    failure_sink: BrowserFailureEvidenceSink,
    register_failure_context: RegisterFailureContext,
) -> None:
    """A 302 hop is policy-checked separately from its allowed initial URL."""
    denied = DeniedOriginApplication()
    with (
        serve(denied) as denied_origin,
        serve(PolicyTestApplication(denied_origin)) as origin,
    ):
        driver, tool = executor(
            browser_page,
            origin,
            failure_sink,
            register=register_failure_context,
        )
        outcome = invoke(
            tool,
            driver,
            NavigateRequest(f"{origin}/redirect"),
            1.0,
        )

    assert isinstance(outcome, BrowserToolError)
    assert outcome.reason_code is BrowserErrorCode.REDIRECT_DENIED
    assert denied.hits == 0


@pytest.mark.browser
@pytest.mark.parametrize(
    ("button_name", "error_code"),
    [
        ("Navigate away", BrowserErrorCode.REDIRECT_DENIED),
        ("Open popup", BrowserErrorCode.POPUP_DENIED),
    ],
)
def test_script_navigation_and_popup_are_denied_before_external_request(
    button_name: str,
    error_code: BrowserErrorCode,
    browser_page: Page,
    failure_sink: BrowserFailureEvidenceSink,
    register_failure_context: RegisterFailureContext,
) -> None:
    """Dynamic effects are intercepted even after the initial page load."""
    denied = DeniedOriginApplication()
    with (
        serve(denied) as denied_origin,
        serve(PolicyTestApplication(denied_origin)) as origin,
    ):
        driver, tool = executor(
            browser_page,
            origin,
            failure_sink,
            register=register_failure_context,
        )
        assert not isinstance(
            invoke(tool, driver, NavigateRequest(f"{origin}/effects"), 1.0),
            BrowserToolError,
        )
        ref = button_ref(tool, driver, button_name, 2.0)
        outcome = invoke(
            tool,
            driver,
            ClickRequest(ref),
            3.0,
        )

    assert isinstance(outcome, BrowserToolError)
    assert outcome.reason_code is error_code
    assert denied.hits == 0
    assert len(browser_page.context.pages) == 1


@pytest.mark.browser
def test_failure_capture_never_mutates_secret_and_omits_screenshot(
    browser_page: Page,
    failure_sink: BrowserFailureEvidenceSink,
    register_failure_context: RegisterFailureContext,
    failure_artifact_root: Path,
) -> None:
    """A forbidden live value yields a safe trace without changing the page."""
    with serve(PolicyTestApplication("http://127.0.0.1:1")) as origin:
        driver, tool = executor(
            browser_page,
            origin,
            failure_sink,
            secrets={"secret-handle": _SECRET_SENTINEL},
            register=register_failure_context,
        )
        invoke(tool, driver, NavigateRequest(f"{origin}/secret"), 1.0)
        snapshot = invoke(tool, driver, AccessibilitySnapshotRequest(), 2.0)
        assert isinstance(snapshot, AccessibilitySnapshotResult)
        secret_ref = next(node.ref for node in snapshot.nodes if node.ref is not None)
        outcome = invoke(
            tool,
            driver,
            FillSecretRequest(secret_ref, "secret-handle"),
            3.0,
        )
        assert not isinstance(outcome, BrowserToolError)
        input_events = browser_page.locator("body").get_attribute("data-input-events")
        artifact_id = driver.capture_failure(
            node_id="secret-capture",
            events=tool.events,
            forbidden_sentinels=(_SECRET_SENTINEL,),
        )

    assert browser_page.locator("input").input_value() == _SECRET_SENTINEL
    assert (
        browser_page.locator("body").get_attribute("data-input-events") == input_events
    )
    trace = tuple(failure_artifact_root.rglob(f"{artifact_id}.trace.json"))
    screenshot = tuple(failure_artifact_root.rglob(f"{artifact_id}.screenshot.png"))
    assert len(trace) == 1
    assert not screenshot
    assert _SECRET_SENTINEL.encode() not in trace[0].read_bytes()


@pytest.mark.browser
def test_failure_capture_keeps_trace_and_omits_unsafe_screenshot(
    browser_page: Page,
    failure_sink: BrowserFailureEvidenceSink,
    failure_artifact_root: Path,
) -> None:
    """Visible forbidden content produces trace-only best-effort evidence."""
    with serve(PolicyTestApplication("http://127.0.0.1:1")) as origin:
        driver, tool = executor(browser_page, origin, failure_sink)
        invoke(tool, driver, NavigateRequest(f"{origin}/unsafe"), 1.0)
        artifact_id = driver.capture_failure(
            node_id="unsafe-capture",
            events=tool.events,
            forbidden_sentinels=(_SECRET_SENTINEL,),
        )

    assert len(tuple(failure_artifact_root.rglob(f"{artifact_id}.trace.json"))) == 1
    assert not tuple(failure_artifact_root.rglob(f"{artifact_id}.screenshot.png"))
