"""Deterministic real-Chromium fixtures and failure evidence capture."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
from playwright.sync_api import Browser, Page, Playwright, sync_playwright

from agentbench.browser_ci import (
    BrowserDeterminism,
    DirectoryBrowserFailureEvidenceSink,
    JsonScalar,
    capture_failure_evidence_best_effort,
    logical_outcome_document,
)
from agentbench.browser_contract import BrowserToolExecutor
from agentbench.known_ui import PUBLIC_PASSWORD
from agentbench.playwright_driver import PlaywrightBrowserDriver

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

    from _pytest.nodes import Item
    from _pytest.runner import CallInfo

type FailureContext = tuple[PlaywrightBrowserDriver, BrowserToolExecutor]
type RegisterFailureContext = Callable[
    [PlaywrightBrowserDriver, BrowserToolExecutor],
    None,
]
type RecordLogicalOutcome = Callable[..., None]

_FAILURE_CONTEXTS: dict[str, FailureContext] = {}
_LOGICAL_OUTCOMES: list[Mapping[str, JsonScalar]] = []


def pytest_runtest_makereport(item: Item, call: CallInfo[object]) -> None:
    """Capture masked evidence while the failed test's page is still alive."""
    if call.when != "call" or call.excinfo is None:
        return
    context = _FAILURE_CONTEXTS.get(item.nodeid)
    if context is None:
        return
    driver, executor = context
    capture_failure_evidence_best_effort(
        driver,
        node_id=item.nodeid,
        events=executor.events,
        forbidden_sentinels=(PUBLIC_PASSWORD, "public-login-password"),
    )


@pytest.fixture(scope="session")
def browser_determinism() -> BrowserDeterminism:
    """Return the one settings object used by both supported OS jobs."""
    determinism = BrowserDeterminism()
    configured_seed = os.environ.get("AGENTBENCH_BROWSER_SEED")
    if configured_seed is not None and configured_seed != str(determinism.seed):
        pytest.fail("invalid configured browser seed")
    random.seed(determinism.seed)
    return determinism


@pytest.fixture(scope="session")
def playwright_runtime() -> Iterator[Playwright]:
    """Start Playwright exactly once for the single-worker test process."""
    with sync_playwright() as runtime:
        yield runtime


@pytest.fixture(scope="session")
def chromium(playwright_runtime: Playwright) -> Iterator[Browser]:
    """Launch the checked-in Chromium revision without retries."""
    browser = playwright_runtime.chromium.launch(headless=True)
    yield browser
    browser.close()


@pytest.fixture
def browser_page(
    chromium: Browser,
    browser_determinism: BrowserDeterminism,
) -> Iterator[Page]:
    """Create an isolated deterministic context for every test."""
    context = chromium.new_context(
        accept_downloads=True,
        color_scheme="light",
        locale=browser_determinism.locale,
        reduced_motion="reduce",
        timezone_id=browser_determinism.timezone,
        viewport={
            "width": browser_determinism.viewport_width,
            "height": browser_determinism.viewport_height,
        },
    )
    page = context.new_page()
    page.add_init_script(
        """
        (() => {
          const NativeDate = Date;
          const fixed = NativeDate.parse("2027-01-01T09:00:00.000Z");
          globalThis.Date = class extends NativeDate {
            constructor(...args) {
              super(...(args.length ? args : [fixed]));
            }
            static now() { return fixed; }
          };
        })();
        """
    )
    yield page
    context.close()


@pytest.fixture
def failure_artifact_root(
    tmp_path: Path,
) -> Path:
    """Resolve the one evidence root asserted by tests and used by the sink."""
    configured = os.environ.get("AGENTBENCH_BROWSER_ARTIFACT_DIR")
    return Path(configured) / "failures" if configured else tmp_path / "failures"


@pytest.fixture
def failure_sink(
    failure_artifact_root: Path,
) -> DirectoryBrowserFailureEvidenceSink:
    """Use the configured CI artifact root, or a disposable local directory."""
    return DirectoryBrowserFailureEvidenceSink(failure_artifact_root)


@pytest.fixture
def register_failure_context(
    request: pytest.FixtureRequest,
) -> Iterator[RegisterFailureContext]:
    """Register the active driver/executor for failure-only evidence."""

    def register(
        driver: PlaywrightBrowserDriver,
        executor: BrowserToolExecutor,
    ) -> None:
        _FAILURE_CONTEXTS[request.node.nodeid] = (driver, executor)

    yield register
    _FAILURE_CONTEXTS.pop(request.node.nodeid, None)


@pytest.fixture(scope="session")
def record_logical_outcome() -> Iterator[RecordLogicalOutcome]:
    """Collect timing-free outcomes and write one canonical session document."""

    def record(**values: JsonScalar) -> None:
        _LOGICAL_OUTCOMES.append(dict(values))

    yield cast("RecordLogicalOutcome", record)
    configured = os.environ.get("AGENTBENCH_LOGICAL_OUTCOMES")
    if configured is None:
        return
    target = Path(configured)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as output:
        output.write(logical_outcome_document(_LOGICAL_OUTCOMES))
