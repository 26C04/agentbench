"""Delayed background-request regressions for browser artifact actions."""
# ruff: noqa: SLF001

from __future__ import annotations

from dataclasses import dataclass
from http import HTTPStatus
from typing import TYPE_CHECKING

import pytest

import agentbench.playwright_driver as driver_module
from agentbench.browser_contract import (
    AccessibilitySnapshotRequest,
    AccessibilitySnapshotResult,
    BrowserAdapterError,
    BrowserErrorCode,
    BrowserToolError,
    DownloadRequest,
    NavigateRequest,
    ScreenshotRequest,
)
from agentbench.ci_artifacts import hash_bounded_file
from agentbench.simulator_http import HttpRequest, HttpResponse
from browser_e2e.test_browser_policy_e2e import (
    DeniedOriginApplication,
    executor,
    invoke,
    serve,
)

if TYPE_CHECKING:
    from pathlib import Path

    from playwright.sync_api import Page

    from agentbench.browser_ci import BrowserFailureEvidenceSink
    from agentbench.browser_contract import BrowserToolExecutor, StableElementRef
    from agentbench.ci_artifacts import FileEvidence
    from agentbench.playwright_driver import PlaywrightBrowserDriver


@dataclass(slots=True)
class DownloadApplication:
    """Serve one browser-visible download without external dependencies."""

    def handle(self, request: HttpRequest) -> HttpResponse:
        """Return a download button and a fixed small attachment."""
        if request.path == "/file":
            body = b"record,status\none,ready\n"
            return HttpResponse(
                status_code=HTTPStatus.OK,
                headers=(
                    ("Content-Type", "text/csv"),
                    ("Content-Length", str(len(body))),
                    (
                        "Content-Disposition",
                        'attachment; filename="private-customer-export.csv"',
                    ),
                ),
                body=body,
            )
        body = (
            b'<!doctype html><html><body><a href="/file" download>'
            b"Export</a></body></html>"
        )
        return HttpResponse(
            status_code=HTTPStatus.OK,
            headers=(
                ("Content-Type", "text/html; charset=utf-8"),
                ("Content-Length", str(len(body))),
            ),
            body=body,
        )


def _export_ref(
    tool: BrowserToolExecutor,
    driver: PlaywrightBrowserDriver,
) -> StableElementRef:
    snapshot = invoke(tool, driver, AccessibilitySnapshotRequest(), 2.0)
    assert isinstance(snapshot, AccessibilitySnapshotResult)
    return next(
        node.ref
        for node in snapshot.nodes
        if node.name == "Export" and node.ref is not None
    )


@pytest.mark.browser
def test_denied_request_during_screenshot_prevents_publication(
    browser_page: Page,
    failure_sink: BrowserFailureEvidenceSink,
    monkeypatch: pytest.MonkeyPatch,
    failure_artifact_root: Path,
) -> None:
    """A route denial arriving during capture is checked before sink write."""
    denied = DeniedOriginApplication()
    with serve(denied) as denied_origin, serve(DownloadApplication()) as origin:
        driver, tool = executor(browser_page, origin, failure_sink)
        invoke(tool, driver, NavigateRequest(origin), 1.0)
        original = driver._masked_screenshot

        def screenshot_then_request(*, full_page: bool) -> bytes:
            content = original(full_page=full_page)
            browser_page.evaluate(
                "(url) => { fetch(url).catch(() => {}); }",
                f"{denied_origin}/background",
            )
            browser_page.wait_for_timeout(50)
            return content

        monkeypatch.setattr(driver, "_masked_screenshot", screenshot_then_request)
        outcome = invoke(tool, driver, ScreenshotRequest(full_page=True), 3.0)

    assert isinstance(outcome, BrowserToolError)
    assert outcome.reason_code is BrowserErrorCode.REDIRECT_DENIED
    assert denied.hits == 0
    assert not tuple(failure_artifact_root.rglob("*.png"))


@pytest.mark.browser
def test_denied_request_during_failure_capture_prevents_all_artifacts(
    browser_page: Page,
    failure_sink: BrowserFailureEvidenceSink,
    monkeypatch: pytest.MonkeyPatch,
    failure_artifact_root: Path,
) -> None:
    """Best-effort capture cannot persist a trace before its page check finishes."""
    denied = DeniedOriginApplication()
    with serve(denied) as denied_origin, serve(DownloadApplication()) as origin:
        driver, tool = executor(browser_page, origin, failure_sink)
        invoke(tool, driver, NavigateRequest(origin), 1.0)
        original = driver._masked_screenshot

        def screenshot_then_request(*, full_page: bool) -> bytes:
            content = original(full_page=full_page)
            browser_page.evaluate(
                "(url) => { fetch(url).catch(() => {}); }",
                f"{denied_origin}/background",
            )
            browser_page.wait_for_timeout(50)
            return content

        monkeypatch.setattr(driver, "_masked_screenshot", screenshot_then_request)
        with pytest.raises(BrowserAdapterError) as captured:
            driver.capture_failure(
                node_id="delayed-denial",
                events=tool.events,
                forbidden_sentinels=("credential-sentinel",),
            )

    assert captured.value.reason_code is BrowserErrorCode.REDIRECT_DENIED
    assert denied.hits == 0
    assert not tuple(failure_artifact_root.rglob("*.json"))
    assert not tuple(failure_artifact_root.rglob("*.png"))


@pytest.mark.browser
def test_secret_tainted_capture_drains_denial_before_trace_write(
    browser_page: Page,
    failure_sink: BrowserFailureEvidenceSink,
    monkeypatch: pytest.MonkeyPatch,
    failure_artifact_root: Path,
) -> None:
    """The no-screenshot tainted branch still pumps and checks route events."""
    denied = DeniedOriginApplication()
    with serve(denied) as denied_origin, serve(DownloadApplication()) as origin:
        driver, tool = executor(browser_page, origin, failure_sink)
        invoke(tool, driver, NavigateRequest(origin), 1.0)
        driver._secret_tainted = True
        original_wait = browser_page.wait_for_timeout

        def trigger_request_during_drain(milliseconds: float) -> None:
            browser_page.evaluate(
                "(url) => { fetch(url).catch(() => {}); }",
                f"{denied_origin}/background",
            )
            original_wait(max(milliseconds, 50))

        monkeypatch.setattr(
            browser_page,
            "wait_for_timeout",
            trigger_request_during_drain,
        )
        with pytest.raises(BrowserAdapterError) as captured:
            driver.capture_failure(
                node_id="tainted-delayed-denial",
                events=tool.events,
                forbidden_sentinels=("credential-sentinel",),
            )

    assert captured.value.reason_code is BrowserErrorCode.REDIRECT_DENIED
    assert denied.hits == 0
    assert not tuple(failure_artifact_root.rglob("*.json"))
    assert not tuple(failure_artifact_root.rglob("*.png"))


@pytest.mark.browser
def test_denied_request_during_download_hash_prevents_result(
    browser_page: Page,
    failure_sink: BrowserFailureEvidenceSink,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hash completion is not a success boundary until route state is rechecked."""
    denied = DeniedOriginApplication()
    with serve(denied) as denied_origin, serve(DownloadApplication()) as origin:
        driver, tool = executor(
            browser_page,
            origin,
            failure_sink,
            allow_downloads=True,
        )
        invoke(tool, driver, NavigateRequest(origin), 1.0)
        reference = _export_ref(tool, driver)
        original_hash = hash_bounded_file

        def hash_then_request(path: Path, *, max_bytes: int) -> FileEvidence:
            evidence = original_hash(path, max_bytes=max_bytes)
            browser_page.evaluate(
                "(url) => { fetch(url).catch(() => {}); }",
                f"{denied_origin}/background",
            )
            browser_page.wait_for_timeout(50)
            return evidence

        monkeypatch.setattr(driver_module, "hash_bounded_file", hash_then_request)
        outcome = invoke(tool, driver, DownloadRequest(reference), 3.0)

    assert isinstance(outcome, BrowserToolError)
    assert outcome.reason_code is BrowserErrorCode.REDIRECT_DENIED
    assert denied.hits == 0


def test_huge_or_private_download_name_is_never_projected() -> None:
    """Raw suggested names are bounded before extension parsing and discarded."""
    assert (
        driver_module.PlaywrightBrowserDriver._safe_download_filename(
            f"{'x' * 300}.csv"
        )
        == "download.bin"
    )
    assert (
        driver_module.PlaywrightBrowserDriver._safe_download_filename(
            "private-customer-export.csv"
        )
        == "download.csv"
    )
    assert (
        driver_module.PlaywrightBrowserDriver._safe_download_filename(
            f"{'顧' * 100}.csv"
        )
        == "download.bin"
    )
