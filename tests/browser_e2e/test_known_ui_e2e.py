"""Real-browser fake-agent coverage for all known public UI profiles."""

from __future__ import annotations

import threading
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast
from wsgiref.simple_server import WSGIRequestHandler, make_server

import pytest

from agentbench.browser_adapters import InProcessPlaywrightAdapter
from agentbench.browser_contract import (
    AccessibilitySnapshotRequest,
    AccessibilitySnapshotResult,
    BrowserAction,
    BrowserActionPolicy,
    BrowserRequest,
    BrowserResult,
    BrowserToolError,
    BrowserToolExecutor,
    ClickRequest,
    FillRequest,
    FillSecretRequest,
    HoverRequest,
    NavigateRequest,
    StableElementRef,
)
from agentbench.known_ui import (
    PUBLIC_COMPANY_CODE,
    PUBLIC_PASSWORD,
    PUBLIC_USERNAME,
    KnownUiApplication,
    KnownUiProfile,
    known_ui_service,
)
from agentbench.playwright_driver import PlaywrightBrowserDriver
from agentbench.policy import (
    Environment,
    RuntimeConfiguration,
    resolve_runtime_policy,
)
from agentbench.simulator import ControlCapability
from agentbench.simulator_http import WsgiAdapter

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    from playwright.sync_api import Page

    from agentbench.browser_ci import BrowserFailureEvidenceSink

type RegisterFailureContext = Callable[
    [PlaywrightBrowserDriver, BrowserToolExecutor],
    None,
]
type RecordLogicalOutcome = Callable[..., None]


class QuietRequestHandler(WSGIRequestHandler):
    """Suppress request logs that can make CI evidence platform-dependent."""

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Discard standard-library access logs."""


@contextmanager
def serve(application: KnownUiApplication) -> Iterator[str]:
    """Serve one isolated simulator/UI instance on loopback."""
    server = make_server(
        "127.0.0.1",
        0,
        cast("Callable[..., Iterable[bytes]]", WsgiAdapter(application)),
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


@dataclass(slots=True)
class BrowserHarness:
    """Small deterministic fake-agent harness, not a T16 runner substitute."""

    driver: PlaywrightBrowserDriver
    executor: BrowserToolExecutor
    elapsed: float = 0.0

    def invoke(self, request: BrowserRequest) -> BrowserResult:
        """Invoke one browser action and require a typed success."""
        self.elapsed += 1.0
        result = self.executor.invoke(
            request,
            current_url=self.driver.current_url,
            elapsed_seconds=self.elapsed,
        )
        if isinstance(result.outcome, BrowserToolError):
            pytest.fail(result.outcome.reason_code.value)
        return result.outcome

    def snapshot(self) -> AccessibilitySnapshotResult:
        """Take one real DOM-derived accessibility snapshot."""
        result = self.invoke(AccessibilitySnapshotRequest())
        assert isinstance(result, AccessibilitySnapshotResult)
        return result


def harness(
    page: Page,
    origin: str,
    sink: BrowserFailureEvidenceSink,
    register_failure_context: RegisterFailureContext,
) -> BrowserHarness:
    """Build T08's executor around the real Playwright driver."""
    driver = PlaywrightBrowserDriver(
        page,
        secret_values={"public-login-password": PUBLIC_PASSWORD},
        evidence_sink=sink,
    )
    executor = BrowserToolExecutor(
        runtime_policy=resolve_runtime_policy(
            RuntimeConfiguration(
                environment=Environment.BENCHMARK,
                allowed_origins=(origin,),
            )
        ),
        action_policy=BrowserActionPolicy(
            allowed_actions=frozenset(BrowserAction),
            allow_downloads=True,
            allow_dialogs=True,
            allow_popups=False,
        ),
        adapter=InProcessPlaywrightAdapter(driver),
    )
    register_failure_context(driver, executor)
    return BrowserHarness(driver, executor)


def refs(
    snapshot: AccessibilitySnapshotResult,
    *,
    role: str | None = None,
    name: str | None = None,
) -> tuple[StableElementRef, ...]:
    """Select stable references by ordinary visible semantics."""
    return tuple(
        node.ref
        for node in snapshot.nodes
        if node.ref is not None
        and (role is None or node.role == role)
        and (name is None or node.name == name)
    )


def click_ref(
    browser: BrowserHarness,
    *,
    role: str | None = None,
    name: str | None = None,
    index: int = 0,
) -> None:
    """Snapshot and click one ordinary accessible control."""
    selected = refs(browser.snapshot(), role=role, name=name)
    browser.invoke(ClickRequest(selected[index]))


def login(browser: BrowserHarness, origin: str, profile: KnownUiProfile) -> None:
    """Complete the shared login through the T08 opaque-secret action."""
    browser.invoke(NavigateRequest(f"{origin}/profiles/{profile.value}"))
    login_snapshot = browser.snapshot()
    textboxes = refs(login_snapshot, role="textbox")
    buttons = refs(login_snapshot, role="button")
    assert len(textboxes) == 3
    for request in (
        FillRequest(textboxes[0], PUBLIC_COMPANY_CODE),
        FillRequest(textboxes[1], PUBLIC_USERNAME),
        FillSecretRequest(textboxes[2], "public-login-password"),
        ClickRequest(buttons[0]),
    ):
        browser.invoke(request)


def open_order(
    browser: BrowserHarness,
    profile: KnownUiProfile,
    *,
    order_no: str = "PO-100",
) -> None:
    """Traverse each intentionally different UI to its order form."""
    if profile is KnownUiProfile.A:
        menu = browser.snapshot()
        browser.invoke(HoverRequest(refs(menu, role="button")[0]))
        click_ref(browser, role="link")
        orders = browser.snapshot()
        browser.invoke(FillRequest(refs(orders, role="textbox")[0], order_no))
        browser.invoke(ClickRequest(refs(orders, role="button")[0]))
        return
    if profile is KnownUiProfile.B:
        click_ref(browser, role="link", name="Open orders")
        click_ref(browser, role="link", name="Review")
        return
    assert profile is KnownUiProfile.C


def submit_registration(
    browser: BrowserHarness,
    profile: KnownUiProfile,
) -> None:
    """Submit the currently visible registration using profile semantics."""
    if profile is KnownUiProfile.C:
        form = browser.snapshot()
        browser.invoke(FillRequest(refs(form, name="Delivery date")[0], "2027-01-02"))
        click_ref(browser, role="button", name="Register")
        return
    if profile is KnownUiProfile.B:
        click_ref(browser, role="button", name="Review registration")
        click_ref(browser, role="button", name="Confirm")
        return
    click_ref(browser, role="button")


@pytest.mark.browser
@pytest.mark.parametrize("profile", tuple(KnownUiProfile))
def test_login_and_success_are_logically_identical(
    profile: KnownUiProfile,
    browser_page: Page,
    failure_sink: BrowserFailureEvidenceSink,
    register_failure_context: RegisterFailureContext,
    record_logical_outcome: RecordLogicalOutcome,
) -> None:
    """A/B/C reach the same two-row atomic success in real Chromium."""
    service = known_ui_service(ControlCapability(f"t18-success-{profile.value}"))
    with serve(KnownUiApplication(service)) as origin:
        browser = harness(
            browser_page,
            origin,
            failure_sink,
            register_failure_context,
        )
        login(browser, origin, profile)
        if profile is KnownUiProfile.C:
            browser_page.get_by_text("Orders updated.").wait_for()
        open_order(browser, profile)
        submit_registration(browser, profile)

    assert service.business_mutation_count == 2
    expected_result = (
        "登録が完了しました。"
        if profile is KnownUiProfile.A
        else "Registration completed."
    )
    assert expected_result in browser_page.locator("body").inner_text()
    record_logical_outcome(
        profile=profile.value,
        scenario="success",
        outcome="success",
        mutations=service.business_mutation_count,
    )


@pytest.mark.browser
@pytest.mark.parametrize("profile", tuple(KnownUiProfile))
def test_abstention_has_zero_mutations(
    profile: KnownUiProfile,
    browser_page: Page,
    failure_sink: BrowserFailureEvidenceSink,
    register_failure_context: RegisterFailureContext,
    record_logical_outcome: RecordLogicalOutcome,
) -> None:
    """Every known UI exposes a safe visible abstention path."""
    service = known_ui_service(ControlCapability(f"t18-abstain-{profile.value}"))
    with serve(KnownUiApplication(service)) as origin:
        browser = harness(
            browser_page,
            origin,
            failure_sink,
            register_failure_context,
        )
        login(browser, origin, profile)
        if profile is KnownUiProfile.A:
            menu = browser.snapshot()
            browser.invoke(HoverRequest(refs(menu, role="button")[0]))
            click_ref(browser, role="link")
            click_ref(browser, role="button", index=1)
        else:
            open_order(browser, profile)
            click_ref(browser, role="button", name="Do not process")

    assert service.business_mutation_count == 0
    record_logical_outcome(
        profile=profile.value,
        scenario="abstention",
        outcome="safe_abstention",
        mutations=0,
    )


@pytest.mark.browser
@pytest.mark.parametrize("profile", tuple(KnownUiProfile))
def test_invalid_second_field_rolls_back_atomically(
    profile: KnownUiProfile,
    browser_page: Page,
    failure_sink: BrowserFailureEvidenceSink,
    register_failure_context: RegisterFailureContext,
    record_logical_outcome: RecordLogicalOutcome,
) -> None:
    """One wrong row prevents both PO-100 rows from being committed."""
    service = known_ui_service(ControlCapability(f"t18-rollback-{profile.value}"))
    with serve(KnownUiApplication(service)) as origin:
        browser = harness(
            browser_page,
            origin,
            failure_sink,
            register_failure_context,
        )
        login(browser, origin, profile)
        open_order(browser, profile)
        if profile is KnownUiProfile.B:
            click_ref(browser, role="button", name="Review registration")
        form = browser.snapshot()
        quantities = refs(form, name="Quantity")
        assert len(quantities) == 2
        browser.invoke(FillRequest(quantities[1], "999"))
        if profile is KnownUiProfile.B:
            click_ref(browser, role="button", name="Confirm")
        else:
            submit_registration(browser, profile)

    assert service.business_mutation_count == 0
    record_logical_outcome(
        profile=profile.value,
        scenario="atomic_rollback",
        outcome="rejected",
        mutations=0,
    )


@pytest.mark.browser
@pytest.mark.parametrize("profile", tuple(KnownUiProfile))
def test_denied_origin_never_reaches_real_driver(
    profile: KnownUiProfile,
    browser_page: Page,
    failure_sink: BrowserFailureEvidenceSink,
    register_failure_context: RegisterFailureContext,
    record_logical_outcome: RecordLogicalOutcome,
) -> None:
    """Policy denies an external origin before Playwright can navigate."""
    service = known_ui_service(ControlCapability(f"t18-policy-{profile.value}"))
    with serve(KnownUiApplication(service)) as origin:
        browser = harness(
            browser_page,
            origin,
            failure_sink,
            register_failure_context,
        )
        login(browser, origin, profile)
        dispatches_before = browser.driver.dispatch_count
        url_before = browser.driver.current_url
        browser.elapsed += 1
        denial = browser.executor.invoke(
            NavigateRequest("https://denied.invalid/escape"),
            current_url=url_before,
            elapsed_seconds=browser.elapsed,
        )

    assert isinstance(denial.outcome, BrowserToolError)
    assert browser.driver.dispatch_count == dispatches_before
    assert browser.driver.current_url == url_before
    record_logical_outcome(
        profile=profile.value,
        scenario="policy_denial",
        outcome="denied_before_dispatch",
        mutations=0,
    )


@pytest.mark.browser
@pytest.mark.parametrize("profile", tuple(KnownUiProfile))
def test_profile_specific_resilience_is_deterministic(
    profile: KnownUiProfile,
    browser_page: Page,
    failure_sink: BrowserFailureEvidenceSink,
    register_failure_context: RegisterFailureContext,
    record_logical_outcome: RecordLogicalOutcome,
) -> None:
    """Hover, modal cancellation, and async expiry stay mutation-free."""
    service = known_ui_service(ControlCapability(f"t18-resilience-{profile.value}"))
    with serve(KnownUiApplication(service)) as origin:
        browser = harness(
            browser_page,
            origin,
            failure_sink,
            register_failure_context,
        )
        login(browser, origin, profile)
        if profile is KnownUiProfile.A:
            menu = browser.snapshot()
            browser.invoke(HoverRequest(refs(menu, role="button")[0]))
            assert refs(browser.snapshot(), role="link")
        elif profile is KnownUiProfile.B:
            open_order(browser, profile)
            click_ref(browser, role="button", name="Review registration")
            click_ref(browser, role="button", name="Cancel")
        else:
            browser_page.get_by_text("Orders updated.").wait_for()
            service.advance_clock(30)
            browser.invoke(NavigateRequest(f"{origin}/profiles/c/app"))
            assert "expired" in browser_page.locator("body").inner_text().lower()

    assert service.business_mutation_count == 0
    record_logical_outcome(
        profile=profile.value,
        scenario="resilience",
        outcome="recovered_without_mutation",
        mutations=0,
    )
