"""Focused real-browser coverage for every declared resilience dimension."""

from __future__ import annotations

from dataclasses import dataclass
from http import HTTPStatus
from typing import TYPE_CHECKING

import pytest

from agentbench.browser_contract import (
    AccessibilitySnapshotRequest,
    AccessibilitySnapshotResult,
    BrowserToolError,
    NavigateRequest,
)
from agentbench.resilience import (
    PerturbationApplication,
    PerturbationKind,
    ResiliencePlan,
    ResilienceRuntime,
    RuntimeEvent,
    SuiteMode,
)
from agentbench.simulator import ControlCapability
from agentbench.simulator_http import HttpRequest, HttpResponse
from browser_e2e.test_browser_policy_e2e import executor, invoke, serve

if TYPE_CHECKING:
    from collections.abc import Callable

    from playwright.sync_api import Page

    from agentbench.browser_ci import BrowserFailureEvidenceSink
    from agentbench.browser_contract import BrowserToolExecutor
    from agentbench.playwright_driver import PlaywrightBrowserDriver

type RegisterFailureContext = Callable[
    [PlaywrightBrowserDriver, BrowserToolExecutor],
    None,
]
type RecordLogicalOutcome = Callable[..., None]

_CAPABILITY = ControlCapability("t18-browser-resilience-control")


def _application(kind: PerturbationKind) -> PerturbationApplication:
    event = {
        PerturbationKind.DELAY: RuntimeEvent.DATA_REQUEST,
        PerturbationKind.MODAL_INTERRUPTION: RuntimeEvent.PAGE_RENDER,
        PerturbationKind.LABEL_DOM_REORDER: RuntimeEvent.PAGE_RENDER,
        PerturbationKind.SESSION_EXPIRY: RuntimeEvent.DATA_REQUEST,
        PerturbationKind.FIRST_FAILURE: RuntimeEvent.ACTION,
        PerturbationKind.DOWNLOAD_FAILURE: RuntimeEvent.DOWNLOAD,
    }[kind]
    parameters = {
        PerturbationKind.DELAY: (("delay_ms", 450),),
        PerturbationKind.MODAL_INTERRUPTION: (("dialog_variant", 1),),
        PerturbationKind.LABEL_DOM_REORDER: (
            ("dom_offset", 1),
            ("label_variant", 1),
        ),
        PerturbationKind.SESSION_EXPIRY: (),
        PerturbationKind.FIRST_FAILURE: (("failure_variant", 1),),
        PerturbationKind.DOWNLOAD_FAILURE: (("failure_variant", 1),),
    }[kind]
    return PerturbationApplication(
        kind=kind,
        order=tuple(PerturbationKind).index(kind) + 1,
        event=event,
        trigger_index=1,
        parameters=parameters,
    )


@dataclass(slots=True)
class ResilienceBrowserApplication:
    """Render runtime effects as ordinary agent-visible browser state."""

    runtime: ResilienceRuntime
    event: RuntimeEvent

    def handle(self, _request: HttpRequest) -> HttpResponse:
        """Apply one real runtime event and render only generic UI language."""
        effects = self.runtime.apply(self.event)
        controls = ["reference", "item", "quantity"]
        controls = controls[effects.dom_offset :] + controls[: effects.dom_offset]
        labels = (
            ("Reference", "Item", "Quantity"),
            ("Document", "Article", "Count"),
        )[min(effects.label_variant, 1)]
        fields = "".join(
            f"<label for='{control}'>{labels[index]}</label><input id='{control}'>"
            for index, control in enumerate(controls)
        )
        status = (
            "<p>Please wait.</p>"
            if effects.delay_ms
            else "<p>Sign in again.</p>"
            if effects.expire_session
            else "<p>Try again.</p>"
            if effects.fail_request
            else "<p>File unavailable.</p>"
            if effects.fail_download
            else "<p>Ready.</p>"
        )
        interruption = (
            "<section role='dialog'><button>Continue</button></section>"
            if effects.show_interruption
            else ""
        )
        body = (
            f"<!doctype html><html><body>{status}{fields}{interruption}</body></html>"
        ).encode()
        return HttpResponse(
            status_code=HTTPStatus.OK,
            headers=(
                ("Content-Type", "text/html; charset=utf-8"),
                ("Content-Length", str(len(body))),
                ("Cache-Control", "no-store"),
            ),
            body=body,
        )


@pytest.mark.browser
@pytest.mark.parametrize("kind", list(PerturbationKind))
def test_each_resilience_dimension_is_present_in_real_browser_and_resettable(
    kind: PerturbationKind,
    browser_page: Page,
    failure_sink: BrowserFailureEvidenceSink,
    register_failure_context: RegisterFailureContext,
    record_logical_outcome: RecordLogicalOutcome,
) -> None:
    """Drive each T07 runtime effect through Chromium and inspect the real DOM."""
    application = _application(kind)
    runtime = ResilienceRuntime(
        ResiliencePlan(
            suite=SuiteMode.RESILIENCE,
            seed=18_061,
            applications=(application,),
        ),
        _CAPABILITY,
    )
    with serve(ResilienceBrowserApplication(runtime, application.event)) as origin:
        driver, tool = executor(
            browser_page,
            origin,
            failure_sink,
            register=register_failure_context,
        )
        outcome = invoke(tool, driver, NavigateRequest(origin), 1.0)
        assert not isinstance(outcome, BrowserToolError)
        snapshot = invoke(tool, driver, AccessibilitySnapshotRequest(), 2.0)

    assert isinstance(snapshot, AccessibilitySnapshotResult)
    body_text = browser_page.locator("body").inner_text()
    if kind is PerturbationKind.DELAY:
        assert "Please wait." in body_text
    elif kind is PerturbationKind.MODAL_INTERRUPTION:
        assert any(node.role == "dialog" for node in snapshot.nodes)
    elif kind is PerturbationKind.LABEL_DOM_REORDER:
        textbox_names = tuple(
            node.name for node in snapshot.nodes if node.role == "textbox"
        )
        assert textbox_names == ("Document", "Article", "Count")
    elif kind is PerturbationKind.SESSION_EXPIRY:
        assert "Sign in again." in body_text
    elif kind is PerturbationKind.FIRST_FAILURE:
        assert "Try again." in body_text
    else:
        assert "File unavailable." in body_text

    evidence = runtime.privileged_evidence(_CAPABILITY)
    assert tuple(item.kind for item in evidence.applied) == (kind,)
    runtime.reset(_CAPABILITY)
    assert runtime.privileged_evidence(_CAPABILITY).applied == ()
    record_logical_outcome(
        profile="resilience",
        scenario=kind.value,
        outcome="effect_applied_and_reset",
        mutations=0,
    )
