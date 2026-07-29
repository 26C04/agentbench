"""Real-browser positive coverage for masked failure screenshots."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from agentbench.browser_contract import NavigateRequest
from browser_e2e.test_browser_policy_e2e import (
    PolicyTestApplication,
    executor,
    invoke,
    serve,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from playwright.sync_api import Page

    from agentbench.browser_ci import BrowserFailureEvidenceSink
    from agentbench.browser_contract import BrowserToolExecutor
    from agentbench.playwright_driver import PlaywrightBrowserDriver

type RegisterFailureContext = Callable[
    [PlaywrightBrowserDriver, BrowserToolExecutor],
    None,
]


@pytest.mark.browser
def test_safe_page_writes_trace_and_masked_screenshot(
    browser_page: Page,
    failure_sink: BrowserFailureEvidenceSink,
    register_failure_context: RegisterFailureContext,
    failure_artifact_root: Path,
) -> None:
    """Safe DOM state permits both append-only failure evidence artifacts."""
    with serve(PolicyTestApplication("http://127.0.0.1:1")) as origin:
        driver, tool = executor(
            browser_page,
            origin,
            failure_sink,
            register=register_failure_context,
        )
        invoke(tool, driver, NavigateRequest(origin), 1.0)
        artifact_id = driver.capture_failure(
            node_id="safe-capture",
            events=tool.events,
            forbidden_sentinels=("absent-credential-value",),
        )

    assert len(tuple(failure_artifact_root.rglob(f"{artifact_id}.trace.json"))) == 1
    assert len(tuple(failure_artifact_root.rglob(f"{artifact_id}.screenshot.png"))) == 1
