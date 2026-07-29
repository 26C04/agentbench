"""Real-browser secret taint coverage beyond observable DOM values."""

from __future__ import annotations

from dataclasses import dataclass
from http import HTTPStatus
from typing import TYPE_CHECKING

import pytest

from agentbench.browser_contract import (
    AccessibilitySnapshotRequest,
    AccessibilitySnapshotResult,
    BrowserErrorCode,
    BrowserToolError,
    FillSecretRequest,
    NavigateRequest,
    ScreenshotRequest,
)
from agentbench.simulator_http import HttpRequest, HttpResponse
from browser_e2e.test_browser_policy_e2e import executor, invoke, serve

if TYPE_CHECKING:
    from pathlib import Path

    from playwright.sync_api import Page

    from agentbench.browser_ci import BrowserFailureEvidenceSink

_SECRET = "canvas-only-credential-value"  # noqa: S105


@dataclass(frozen=True, slots=True)
class CanvasSecretApplication:
    """Clear a filled input after drawing its value outside inspectable DOM text."""

    def handle(self, _request: HttpRequest) -> HttpResponse:
        """Return one deterministic input-to-canvas page."""
        body = (
            b"<!doctype html><html><body>"
            b"<label for='secret'>Secret</label>"
            b"<input id='secret' type='password' "
            b"oninput=\"const c=document.querySelector('canvas');"
            b"c.getContext('2d').fillText(this.value,0,20);this.value=''\">"
            b"<canvas width='400' height='40'></canvas>"
            b"</body></html>"
        )
        return HttpResponse(
            status_code=HTTPStatus.OK,
            headers=(
                ("Content-Type", "text/html; charset=utf-8"),
                ("Content-Length", str(len(body))),
            ),
            body=body,
        )


@pytest.mark.browser
def test_secret_fill_taints_page_after_dom_value_is_cleared(
    browser_page: Page,
    failure_sink: BrowserFailureEvidenceSink,
    failure_artifact_root: Path,
) -> None:
    """Normal screenshots deny and failure capture remains trace-only after fill."""
    with serve(CanvasSecretApplication()) as origin:
        driver, tool = executor(
            browser_page,
            origin,
            failure_sink,
            secrets={"canvas-secret": _SECRET},
        )
        invoke(tool, driver, NavigateRequest(origin), 1.0)
        snapshot = invoke(tool, driver, AccessibilitySnapshotRequest(), 2.0)
        assert isinstance(snapshot, AccessibilitySnapshotResult)
        secret_ref = next(node.ref for node in snapshot.nodes if node.ref is not None)
        filled = invoke(
            tool,
            driver,
            FillSecretRequest(secret_ref, "canvas-secret"),
            3.0,
        )
        assert not isinstance(filled, BrowserToolError)
        assert browser_page.locator("input").input_value() == ""
        screenshot = invoke(
            tool,
            driver,
            ScreenshotRequest(full_page=True),
            4.0,
        )
        artifact_id = driver.capture_failure(
            node_id="canvas-secret-failure",
            events=tool.events,
            forbidden_sentinels=(_SECRET,),
        )

    assert isinstance(screenshot, BrowserToolError)
    assert screenshot.reason_code is BrowserErrorCode.CREDENTIAL_DENIED
    assert len(tuple(failure_artifact_root.rglob(f"{artifact_id}.trace.json"))) == 1
    assert not tuple(failure_artifact_root.rglob(f"{artifact_id}.screenshot.png"))
