"""Strict runtime-boundary regressions for browser contract immutability."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import pytest

from agentbench.browser_adapters import (
    DeterministicFakeBrowserAdapter,
    FakeBrowserEffect,
    FakeBrowserStep,
)
from agentbench.browser_contract import (
    AccessibilityNode,
    AccessibilitySnapshotResult,
    ActionResult,
    BrowserAction,
    BrowserActionPolicy,
    BrowserAdapter,
    BrowserAdapterError,
    BrowserCallResult,
    BrowserContractError,
    BrowserEffectBoundary,
    BrowserEffectKind,
    BrowserErrorCode,
    BrowserEventKind,
    BrowserResult,
    BrowserToolError,
    BrowserToolEvent,
    BrowserToolExecutor,
    ClickRequest,
    StableElementRef,
    action_signature,
)
from agentbench.policy import (
    BudgetState,
    Environment,
    RuntimeConfiguration,
    resolve_runtime_policy,
)

if TYPE_CHECKING:
    from agentbench.browser_contract import BrowserRequest


ORIGIN = "http://edi.localhost"
REF = StableElementRef("page-1", "snapshot-1", "element-1")
CLICK_SIGNATURE = action_signature(ClickRequest(REF))


def _policy() -> BrowserActionPolicy:
    return BrowserActionPolicy(allowed_actions=frozenset(BrowserAction))


def _executor(adapter: BrowserAdapter) -> BrowserToolExecutor:
    return BrowserToolExecutor(
        runtime_policy=resolve_runtime_policy(
            RuntimeConfiguration(
                environment=Environment.BENCHMARK,
                allowed_origins=(ORIGIN,),
            )
        ),
        action_policy=_policy(),
        adapter=adapter,
    )


@pytest.mark.parametrize(
    "unsafe_signature",
    [
        "plaintext-secret",
        f"{BrowserAction.CLICK}:not-a-digest",
        f"{BrowserAction.FILL}:{'a' * 64}",
        f"{BrowserAction.CLICK}:{'A' * 64}",
    ],
)
def test_handmade_event_rejects_unsafe_or_action_mismatched_signature(
    unsafe_signature: str,
) -> None:
    """A manually constructed event cannot use its signature as a secret channel."""
    with pytest.raises(BrowserContractError):
        BrowserToolEvent(
            sequence=1,
            kind=BrowserEventKind.DISPATCH_STARTED,
            action=BrowserAction.CLICK,
            action_signature=unsafe_signature,
            detail_code="browser.dispatch_allowed",
        )


def test_valid_event_signature_matches_declared_action() -> None:
    """Executor-compatible signatures remain accepted."""
    event = BrowserToolEvent(
        sequence=1,
        kind=BrowserEventKind.DISPATCH_STARTED,
        action=BrowserAction.CLICK,
        action_signature=CLICK_SIGNATURE,
        detail_code="browser.dispatch_allowed",
    )

    assert event.action_signature == CLICK_SIGNATURE


def test_accessibility_nodes_reject_mutable_list_even_with_static_cast() -> None:
    """A frozen snapshot cannot retain a caller-owned mutable list."""
    nodes = [AccessibilityNode("button", "Submit", REF)]

    with pytest.raises(BrowserContractError):
        AccessibilitySnapshotResult(
            ORIGIN,
            REF.page_id,
            REF.snapshot_id,
            cast("tuple[AccessibilityNode, ...]", nodes),
        )

    nodes.clear()


def test_event_effects_reject_mutable_list_even_with_static_cast() -> None:
    """A frozen event cannot retain a caller-owned mutable effect list."""
    effects = [BrowserEffectKind.DIALOG]

    with pytest.raises(BrowserContractError):
        BrowserToolEvent(
            sequence=1,
            kind=BrowserEventKind.DISPATCH_SUCCEEDED,
            action=BrowserAction.CLICK,
            action_signature=CLICK_SIGNATURE,
            detail_code="action",
            effects=cast("tuple[BrowserEffectKind, ...]", effects),
        )

    effects.append(BrowserEffectKind.POPUP)


def test_call_events_reject_mutable_list_even_with_static_cast() -> None:
    """A frozen call result cannot retain mutable event evidence."""
    event = BrowserToolEvent(
        sequence=1,
        kind=BrowserEventKind.DISPATCH_SUCCEEDED,
        action=BrowserAction.CLICK,
        action_signature=CLICK_SIGNATURE,
        detail_code="action",
    )
    events = [event]

    with pytest.raises(BrowserContractError):
        BrowserCallResult(
            ActionResult(ORIGIN),
            cast("tuple[BrowserToolEvent, ...]", events),
            BudgetState(),
        )

    events.clear()


def test_fake_step_and_script_reject_mutable_lists_and_invalid_results() -> None:
    """The deterministic fake cannot retain or dispatch mutable scripted state."""
    effects = [FakeBrowserEffect(BrowserEffectKind.DIALOG)]
    step = FakeBrowserStep(BrowserAction.CLICK, result=ActionResult(ORIGIN))
    steps = [step]

    with pytest.raises(BrowserAdapterError) as effects_error:
        FakeBrowserStep(
            BrowserAction.CLICK,
            result=ActionResult(ORIGIN),
            effects=cast("tuple[FakeBrowserEffect, ...]", effects),
        )
    with pytest.raises(BrowserAdapterError) as steps_error:
        DeterministicFakeBrowserAdapter(cast("tuple[FakeBrowserStep, ...]", steps))
    with pytest.raises(BrowserAdapterError) as result_error:
        FakeBrowserStep(
            BrowserAction.CLICK,
            result=cast("BrowserResult", object()),
        )

    assert effects_error.value.reason_code is BrowserErrorCode.INVALID_ADAPTER_RESULT
    assert steps_error.value.reason_code is BrowserErrorCode.INVALID_ADAPTER_RESULT
    assert result_error.value.reason_code is BrowserErrorCode.INVALID_ADAPTER_RESULT
    effects.clear()
    steps.clear()


@pytest.mark.parametrize(
    "unsafe_url",
    [
        cast("str", 1),
        "",
        " http://edi.localhost",
        "http://edi.localhost\noutside",
    ],
)
def test_fake_url_effect_rejects_non_string_empty_whitespace_and_control_values(
    unsafe_url: str,
) -> None:
    """Fake effects fail with a stable adapter result code before policy parsing."""
    with pytest.raises(BrowserAdapterError) as captured:
        FakeBrowserEffect(BrowserEffectKind.REDIRECT, unsafe_url)

    assert captured.value.reason_code is BrowserErrorCode.INVALID_ADAPTER_RESULT


def test_browser_adapter_error_enum_impostor_normalizes_to_stable_failure() -> None:
    """A malformed provider error cannot trigger a raw attribute failure."""
    error = BrowserAdapterError(cast("BrowserErrorCode", "raw-provider-value"))

    assert error.reason_code is BrowserErrorCode.ADAPTER_FAILURE
    assert str(error) == BrowserErrorCode.ADAPTER_FAILURE
    assert "raw-provider-value" not in repr(error)


class NonResultAdapter:
    """Malicious provider that violates the annotated adapter result type."""

    def dispatch(
        self,
        browser_request: BrowserRequest,
        boundary: BrowserEffectBoundary,
    ) -> BrowserResult:
        """Return a runtime object outside the BrowserResult union."""
        del browser_request, boundary
        return cast("BrowserResult", object())


def test_non_browser_result_becomes_invalid_adapter_result_not_attribute_error() -> (
    None
):
    """Runtime result validation precedes access to the result discriminator."""
    executor = _executor(NonResultAdapter())

    call = executor.invoke(
        ClickRequest(REF),
        current_url=ORIGIN,
        elapsed_seconds=0,
    )

    assert isinstance(call.outcome, BrowserToolError)
    assert call.outcome.reason_code is BrowserErrorCode.INVALID_ADAPTER_RESULT
