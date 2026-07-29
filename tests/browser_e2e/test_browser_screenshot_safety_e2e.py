"""Real-browser screenshot regressions for secret scans and DOM mutation."""
# ruff: noqa: SLF001

from __future__ import annotations

import base64
from typing import TYPE_CHECKING

import pytest

from agentbench.browser_contract import (
    BrowserErrorCode,
    BrowserToolError,
    NavigateRequest,
    ScreenshotRequest,
)
from browser_e2e.test_browser_policy_e2e import (
    PolicyTestApplication,
    executor,
    invoke,
    serve,
)

if TYPE_CHECKING:
    from pathlib import Path

    from playwright.sync_api import Page

    from agentbench.browser_ci import BrowserFailureEvidenceSink

_SECRET_SENTINEL = "credential-sentinel-browser-value"  # noqa: S105


@pytest.mark.browser
def test_screenshot_action_refuses_dom_containing_opaque_secret(
    browser_page: Page,
    failure_sink: BrowserFailureEvidenceSink,
    failure_artifact_root: Path,
) -> None:
    """A leaked plaintext secret is scanned and never persisted as a PNG."""
    before = set(failure_artifact_root.rglob("*.png"))
    with serve(PolicyTestApplication("http://127.0.0.1:1")) as origin:
        driver, tool = executor(
            browser_page,
            origin,
            failure_sink,
            secrets={"secret-handle": _SECRET_SENTINEL},
        )
        invoke(tool, driver, NavigateRequest(f"{origin}/unsafe"), 1.0)
        outcome = invoke(tool, driver, ScreenshotRequest(full_page=True), 2.0)

    assert isinstance(outcome, BrowserToolError)
    assert outcome.reason_code is BrowserErrorCode.CREDENTIAL_DENIED
    assert set(failure_artifact_root.rglob("*.png")) == before


@pytest.mark.browser
def test_screenshot_action_refuses_encoded_secret_variant(
    browser_page: Page,
    failure_sink: BrowserFailureEvidenceSink,
    failure_artifact_root: Path,
) -> None:
    """Base64 cannot disguise a configured secret on a screenshot surface."""
    before = set(failure_artifact_root.rglob("*.png"))
    encoded = base64.b64encode(_SECRET_SENTINEL.encode()).decode("ascii")
    with serve(PolicyTestApplication("http://127.0.0.1:1")) as origin:
        driver, tool = executor(
            browser_page,
            origin,
            failure_sink,
            secrets={"secret-handle": _SECRET_SENTINEL},
        )
        invoke(tool, driver, NavigateRequest(origin), 1.0)
        browser_page.locator("body").evaluate(
            "(body, value) => { body.textContent = value; }",
            encoded,
        )
        outcome = invoke(tool, driver, ScreenshotRequest(full_page=True), 2.0)

    assert isinstance(outcome, BrowserToolError)
    assert outcome.reason_code is BrowserErrorCode.CREDENTIAL_DENIED
    assert set(failure_artifact_root.rglob("*.png")) == before


@pytest.mark.browser
def test_screenshot_action_rejects_dom_mutation_during_capture(
    browser_page: Page,
    failure_sink: BrowserFailureEvidenceSink,
    monkeypatch: pytest.MonkeyPatch,
    failure_artifact_root: Path,
) -> None:
    """A pre/post DOM digest mismatch prevents screenshot publication."""
    before = set(failure_artifact_root.rglob("*.png"))
    with serve(PolicyTestApplication("http://127.0.0.1:1")) as origin:
        driver, tool = executor(browser_page, origin, failure_sink)
        invoke(tool, driver, NavigateRequest(origin), 1.0)
        original = driver._masked_screenshot

        def screenshot_then_mutate(*, full_page: bool) -> bytes:
            content = original(full_page=full_page)
            browser_page.locator("body").evaluate(
                "(body) => { body.dataset.changed = 'yes'; }"
            )
            return content

        monkeypatch.setattr(driver, "_masked_screenshot", screenshot_then_mutate)
        outcome = invoke(tool, driver, ScreenshotRequest(full_page=True), 2.0)

    assert isinstance(outcome, BrowserToolError)
    assert outcome.reason_code is BrowserErrorCode.CREDENTIAL_DENIED
    assert set(failure_artifact_root.rglob("*.png")) == before


@pytest.mark.browser
def test_failure_capture_keeps_trace_but_omits_mutated_screenshot(
    browser_page: Page,
    failure_sink: BrowserFailureEvidenceSink,
    monkeypatch: pytest.MonkeyPatch,
    failure_artifact_root: Path,
) -> None:
    """Best-effort capture also applies the same pre/post DOM guard."""
    with serve(PolicyTestApplication("http://127.0.0.1:1")) as origin:
        driver, tool = executor(browser_page, origin, failure_sink)
        invoke(tool, driver, NavigateRequest(origin), 1.0)
        original = driver._masked_screenshot

        def screenshot_then_mutate(*, full_page: bool) -> bytes:
            content = original(full_page=full_page)
            browser_page.locator("body").evaluate(
                "(body) => { body.dataset.changed = 'yes'; }"
            )
            return content

        monkeypatch.setattr(driver, "_masked_screenshot", screenshot_then_mutate)
        artifact_id = driver.capture_failure(
            node_id="mutated-capture",
            events=tool.events,
            forbidden_sentinels=(_SECRET_SENTINEL,),
        )

    assert len(tuple(failure_artifact_root.rglob(f"{artifact_id}.trace.json"))) == 1
    assert not tuple(failure_artifact_root.rglob(f"{artifact_id}.screenshot.png"))
