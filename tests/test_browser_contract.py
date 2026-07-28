"""Pure and fake-adapter tests for the narrow browser tool contract."""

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
    AccessibilitySnapshotRequest,
    AccessibilitySnapshotResult,
    ActionResult,
    BrowserAction,
    BrowserActionPolicy,
    BrowserAdapterError,
    BrowserContractError,
    BrowserContractErrorCode,
    BrowserDispatchDenied,
    BrowserEffectKind,
    BrowserErrorCode,
    BrowserEventKind,
    BrowserResultKind,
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
    action_signature,
    browser_action,
    expected_result_kind,
    normalize_adapter_exception,
    preflight_browser_request,
    safe_request_payload,
)
from agentbench.policy import (
    BudgetLimits,
    EffectivePolicy,
    Environment,
    PolicyReasonCode,
    RuntimeConfiguration,
    resolve_runtime_policy,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from agentbench.browser_contract import BrowserRequest, BrowserResult


ORIGIN = "http://edi.localhost"
OTHER_ORIGIN = "http://other.localhost"
REF = StableElementRef("page-1", "snapshot-1", "element-1")
ALL_ACTIONS = frozenset(BrowserAction)


def _runtime_policy(*, budgets: BudgetLimits | None = None) -> EffectivePolicy:
    return resolve_runtime_policy(
        RuntimeConfiguration(
            environment=Environment.BENCHMARK,
            allowed_origins=(ORIGIN,),
            budgets=budgets or BudgetLimits(),
        )
    )


def _action_policy(
    *,
    allowed_actions: frozenset[BrowserAction] = ALL_ACTIONS,
    allow_downloads: bool = True,
    allow_dialogs: bool = True,
    allow_popups: bool = True,
) -> BrowserActionPolicy:
    return BrowserActionPolicy(
        allowed_actions=allowed_actions,
        allow_downloads=allow_downloads,
        allow_dialogs=allow_dialogs,
        allow_popups=allow_popups,
    )


def _snapshot_result(url: str = ORIGIN) -> AccessibilitySnapshotResult:
    return AccessibilitySnapshotResult(
        url=url,
        page_id=REF.page_id,
        snapshot_id=REF.snapshot_id,
        nodes=(AccessibilityNode("button", "Submit", REF),),
    )


REQUEST_RESULT_CASES: tuple[tuple[BrowserRequest, BrowserResult], ...] = (
    (AccessibilitySnapshotRequest(), _snapshot_result()),
    (
        ScreenshotRequest(full_page=True),
        ScreenshotResult(ORIGIN, "artifact-1", 1280, 720),
    ),
    (ClickRequest(REF, MouseButton.PRIMARY), ActionResult(ORIGIN)),
    (FillRequest(REF, "normal field value"), ActionResult(ORIGIN)),
    (HoverRequest(REF), ActionResult(ORIGIN)),
    (PressKeyRequest("Enter", REF), ActionResult(ORIGIN)),
    (ResizeRequest(1280, 720), ActionResult(ORIGIN)),
    (
        DownloadRequest(REF),
        DownloadResult(
            ORIGIN,
            "artifact-download",
            "orders.csv",
            "a" * 64,
            12,
        ),
    ),
    (
        HandleDialogRequest(DialogAction.ACCEPT),
        DialogResult(ORIGIN, DialogAction.ACCEPT),
    ),
    (NavigateRequest(f"{ORIGIN}/login"), NavigationResult(f"{ORIGIN}/login")),
    (FillSecretRequest(REF, "credential-handle"), ActionResult(ORIGIN)),
)


@pytest.mark.parametrize(("browser_request", "result"), REQUEST_RESULT_CASES)
def test_fake_adapter_shared_contract(
    browser_request: BrowserRequest,
    result: BrowserResult,
) -> None:
    """Every declared request dispatches to exactly its matching result kind."""
    adapter = DeterministicFakeBrowserAdapter(
        (FakeBrowserStep(browser_action(browser_request), result=result),)
    )
    executor = BrowserToolExecutor(
        runtime_policy=_runtime_policy(),
        action_policy=_action_policy(),
        adapter=adapter,
    )

    call = executor.invoke(
        browser_request,
        current_url=ORIGIN,
        elapsed_seconds=0,
    )

    assert call.succeeded
    assert call.outcome == result
    assert adapter.calls == (browser_action(browser_request),)
    assert [event.kind for event in call.events] == [
        BrowserEventKind.DISPATCH_STARTED,
        BrowserEventKind.DISPATCH_SUCCEEDED,
    ]
    assert call.budget_state.tool_calls == 1
    assert call.budget_state.consecutive_tool_errors == 0


def test_capability_surface_is_exact_and_contains_no_escape_hatches() -> None:
    """The public action enum cannot express arbitrary host access."""
    assert {action.value for action in BrowserAction} == {
        "accessibility_snapshot",
        "screenshot",
        "click",
        "fill",
        "hover",
        "press_key",
        "resize",
        "download",
        "handle_dialog",
        "navigate",
        "fill_secret",
    }
    forbidden_fragments = {"javascript", "network", "filesystem", "database", "oracle"}
    assert all(
        fragment not in action.value
        for action in BrowserAction
        for fragment in forbidden_fragments
    )


@pytest.mark.parametrize(
    ("build", "reason_code"),
    [
        (
            lambda: StableElementRef("", "snapshot", "element"),
            BrowserContractErrorCode.INVALID_STRING,
        ),
        (
            lambda: StableElementRef("page/1", "snapshot", "element"),
            BrowserContractErrorCode.INVALID_REFERENCE,
        ),
        (
            lambda: ScreenshotRequest(full_page=cast("bool", 1)),
            BrowserContractErrorCode.INVALID_BOOLEAN,
        ),
        (
            lambda: ResizeRequest(cast("int", True), 720),  # noqa: FBT003
            BrowserContractErrorCode.INVALID_INTEGER,
        ),
        (
            lambda: ResizeRequest(99, 720),
            BrowserContractErrorCode.INVALID_DIMENSIONS,
        ),
        (
            lambda: FillRequest(REF, "line\nbreak"),
            BrowserContractErrorCode.INVALID_STRING,
        ),
        (
            lambda: BrowserActionPolicy(
                cast("frozenset[BrowserAction]", {BrowserAction.CLICK})
            ),
            BrowserContractErrorCode.INVALID_ACTION_POLICY,
        ),
    ],
)
def test_contract_values_fail_closed(
    build: Callable[[], object],
    reason_code: BrowserContractErrorCode,
) -> None:
    """Runtime type impostors and ambiguous values are rejected deterministically."""
    with pytest.raises(BrowserContractError) as captured:
        build()
    assert captured.value.reason_code is reason_code
    assert str(captured.value) == reason_code.value


def test_secret_and_fill_values_are_suppressed_from_safe_payloads_and_events() -> None:
    """Plaintext fields and secret handles never enter signatures or trace events."""
    normal_value = "customer-visible-but-sensitive-value"
    secret_handle = "vault-production-password"  # noqa: S105
    fill = FillRequest(REF, normal_value)
    secret = FillSecretRequest(REF, secret_handle)

    fill_payload = safe_request_payload(fill)
    secret_payload = safe_request_payload(secret)
    fill_signature = action_signature(fill)
    secret_signature = action_signature(secret)
    executor = BrowserToolExecutor(
        runtime_policy=_runtime_policy(),
        action_policy=_action_policy(),
        adapter=DeterministicFakeBrowserAdapter(
            (
                FakeBrowserStep(BrowserAction.FILL, result=ActionResult(ORIGIN)),
                FakeBrowserStep(
                    BrowserAction.FILL_SECRET,
                    result=ActionResult(ORIGIN),
                ),
            )
        ),
    )
    first = executor.invoke(fill, current_url=ORIGIN, elapsed_seconds=0)
    second = executor.invoke(secret, current_url=ORIGIN, elapsed_seconds=1)
    serialized = repr(
        (
            fill_payload,
            secret_payload,
            fill_signature,
            secret_signature,
            first.events,
            second.events,
        )
    )

    assert fill_payload["value_sha256"] != normal_value
    assert secret_payload["secret_handle"] == "[opaque]"  # noqa: S105
    assert normal_value not in serialized
    assert secret_handle not in serialized


@pytest.mark.parametrize(
    ("browser_request", "current_url", "policy", "expected_code"),
    [
        (
            ClickRequest(REF),
            ORIGIN,
            _action_policy(allowed_actions=frozenset()),
            BrowserErrorCode.POLICY_DENIED,
        ),
        (
            NavigateRequest(f"{OTHER_ORIGIN}/outside"),
            ORIGIN,
            _action_policy(),
            BrowserErrorCode.POLICY_DENIED,
        ),
        (
            DownloadRequest(REF),
            ORIGIN,
            _action_policy(allow_downloads=False),
            BrowserErrorCode.DOWNLOAD_DENIED,
        ),
        (
            HandleDialogRequest(DialogAction.DISMISS),
            ORIGIN,
            _action_policy(allow_dialogs=False),
            BrowserErrorCode.DIALOG_DENIED,
        ),
    ],
)
def test_policy_denial_occurs_before_adapter_dispatch(
    browser_request: BrowserRequest,
    current_url: str,
    policy: BrowserActionPolicy,
    expected_code: BrowserErrorCode,
) -> None:
    """A denied request consumes no adapter step and causes no browser effect."""
    adapter = DeterministicFakeBrowserAdapter(
        (
            FakeBrowserStep(
                browser_action(browser_request),
                result=ActionResult(ORIGIN),
            ),
        )
    )
    executor = BrowserToolExecutor(
        runtime_policy=_runtime_policy(),
        action_policy=policy,
        adapter=adapter,
    )

    call = executor.invoke(browser_request, current_url=current_url, elapsed_seconds=0)

    assert isinstance(call.outcome, BrowserToolError)
    assert call.outcome.reason_code is expected_code
    assert adapter.calls == ()
    assert adapter.side_effects == ()
    assert call.events[0].kind is BrowserEventKind.POLICY_DENIED


@pytest.mark.parametrize(
    ("effect", "policy", "expected_code"),
    [
        (
            FakeBrowserEffect(BrowserEffectKind.REDIRECT, f"{OTHER_ORIGIN}/redirect"),
            _action_policy(),
            BrowserErrorCode.REDIRECT_DENIED,
        ),
        (
            FakeBrowserEffect(BrowserEffectKind.POPUP, f"{ORIGIN}/popup"),
            _action_policy(allow_popups=False),
            BrowserErrorCode.POPUP_DENIED,
        ),
        (
            FakeBrowserEffect(BrowserEffectKind.POPUP, f"{OTHER_ORIGIN}/popup"),
            _action_policy(),
            BrowserErrorCode.POPUP_DENIED,
        ),
        (
            FakeBrowserEffect(BrowserEffectKind.DIALOG),
            _action_policy(allow_dialogs=False),
            BrowserErrorCode.DIALOG_DENIED,
        ),
        (
            FakeBrowserEffect(BrowserEffectKind.DOWNLOAD),
            _action_policy(),
            BrowserErrorCode.DOWNLOAD_DENIED,
        ),
    ],
)
def test_denied_runtime_effect_is_not_recorded_as_a_side_effect(
    effect: FakeBrowserEffect,
    policy: BrowserActionPolicy,
    expected_code: BrowserErrorCode,
) -> None:
    """Redirect, popup, dialog, and download guards run before the effect."""
    adapter = DeterministicFakeBrowserAdapter(
        (
            FakeBrowserStep(
                BrowserAction.CLICK,
                result=ActionResult(ORIGIN),
                effects=(effect,),
            ),
        )
    )
    executor = BrowserToolExecutor(
        runtime_policy=_runtime_policy(),
        action_policy=policy,
        adapter=adapter,
    )

    call = executor.invoke(ClickRequest(REF), current_url=ORIGIN, elapsed_seconds=0)

    assert isinstance(call.outcome, BrowserToolError)
    assert call.outcome.reason_code is expected_code
    assert adapter.side_effects == ()


@pytest.mark.parametrize(
    ("browser_request", "effect"),
    [
        (
            ClickRequest(REF),
            FakeBrowserEffect(BrowserEffectKind.REDIRECT, f"{ORIGIN}/next"),
        ),
        (
            ClickRequest(REF),
            FakeBrowserEffect(BrowserEffectKind.POPUP, f"{ORIGIN}/popup"),
        ),
        (ClickRequest(REF), FakeBrowserEffect(BrowserEffectKind.DIALOG)),
        (DownloadRequest(REF), FakeBrowserEffect(BrowserEffectKind.DOWNLOAD)),
    ],
)
def test_authorized_runtime_effect_is_traced(
    browser_request: BrowserRequest,
    effect: FakeBrowserEffect,
) -> None:
    """Allowed effects appear in the success event after authorization."""
    result: BrowserResult
    if isinstance(browser_request, DownloadRequest):
        result = DownloadResult(ORIGIN, "download-1", "file.csv", "b" * 64, 1)
    else:
        result = ActionResult(ORIGIN)
    adapter = DeterministicFakeBrowserAdapter(
        (
            FakeBrowserStep(
                browser_action(browser_request),
                result=result,
                effects=(effect,),
            ),
        )
    )
    executor = BrowserToolExecutor(
        runtime_policy=_runtime_policy(),
        action_policy=_action_policy(),
        adapter=adapter,
    )

    call = executor.invoke(browser_request, current_url=ORIGIN, elapsed_seconds=0)

    assert call.succeeded
    assert adapter.side_effects == (effect,)
    assert call.events[-1].effects == (effect.kind,)


def test_stale_reference_is_normalized_retryable_and_budgeted() -> None:
    """Provider stale-reference failures use a stable code and never expose text."""
    adapter = DeterministicFakeBrowserAdapter(
        (
            FakeBrowserStep(
                BrowserAction.CLICK,
                error=BrowserErrorCode.STALE_REFERENCE,
            ),
        )
    )
    executor = BrowserToolExecutor(
        runtime_policy=_runtime_policy(),
        action_policy=_action_policy(),
        adapter=adapter,
    )

    call = executor.invoke(ClickRequest(REF), current_url=ORIGIN, elapsed_seconds=0)

    assert isinstance(call.outcome, BrowserToolError)
    assert call.outcome.reason_code is BrowserErrorCode.STALE_REFERENCE
    assert call.outcome.retryable
    assert call.budget_state.tool_calls == 1
    assert call.budget_state.consecutive_tool_errors == 1
    signature = action_signature(ClickRequest(REF))
    assert call.budget_state.failed_action_counts == ((signature, 1),)


def test_adapter_exception_text_is_never_reflected() -> None:
    """Unknown provider exceptions collapse to one stable adapter failure."""
    message = "provider leaked password=do-not-reflect"
    error = normalize_adapter_exception(RuntimeError(message))

    assert error.reason_code is BrowserErrorCode.ADAPTER_FAILURE
    assert error.detail_code == BrowserErrorCode.ADAPTER_FAILURE.value
    assert message not in repr(error)


def test_budget_stops_the_next_call_without_consuming_an_adapter_step() -> None:
    """Exactly max_tool_calls calls may complete; the next is denied."""
    limits = BudgetLimits(
        max_tool_calls=1,
        max_elapsed_seconds=30,
        max_consecutive_tool_errors=3,
        max_failed_action_repeats=3,
    )
    adapter = DeterministicFakeBrowserAdapter(
        (
            FakeBrowserStep(
                BrowserAction.ACCESSIBILITY_SNAPSHOT,
                result=_snapshot_result(),
            ),
            FakeBrowserStep(
                BrowserAction.ACCESSIBILITY_SNAPSHOT,
                result=_snapshot_result(),
            ),
        )
    )
    executor = BrowserToolExecutor(
        runtime_policy=_runtime_policy(budgets=limits),
        action_policy=_action_policy(),
        adapter=adapter,
    )

    first = executor.invoke(
        AccessibilitySnapshotRequest(),
        current_url=ORIGIN,
        elapsed_seconds=0,
    )
    denied = executor.invoke(
        AccessibilitySnapshotRequest(),
        current_url=ORIGIN,
        elapsed_seconds=1,
    )

    assert first.succeeded
    assert isinstance(denied.outcome, BrowserToolError)
    assert denied.outcome.reason_code is BrowserErrorCode.BUDGET_EXHAUSTED
    assert denied.outcome.detail_code == PolicyReasonCode.TOOL_CALL_BUDGET_EXHAUSTED
    assert adapter.calls == (BrowserAction.ACCESSIBILITY_SNAPSHOT,)
    assert denied.budget_state.tool_calls == 1


def test_wrong_result_kind_is_rejected_as_invalid_adapter_result() -> None:
    """An adapter cannot return a valid result belonging to another request."""
    adapter = DeterministicFakeBrowserAdapter(
        (
            FakeBrowserStep(
                BrowserAction.CLICK,
                result=NavigationResult(ORIGIN),
            ),
        )
    )
    executor = BrowserToolExecutor(
        runtime_policy=_runtime_policy(),
        action_policy=_action_policy(),
        adapter=adapter,
    )

    call = executor.invoke(ClickRequest(REF), current_url=ORIGIN, elapsed_seconds=0)

    assert isinstance(call.outcome, BrowserToolError)
    assert call.outcome.reason_code is BrowserErrorCode.INVALID_ADAPTER_RESULT
    assert call.events[-1].kind is BrowserEventKind.DISPATCH_FAILED


def test_preflight_requires_a_current_url_for_non_navigation() -> None:
    """Non-navigation actions fail closed when the page origin is unknown."""
    decision = preflight_browser_request(
        runtime_policy=_runtime_policy(),
        action_policy=_action_policy(),
        request=ClickRequest(REF),
        current_url=None,
    )

    assert isinstance(decision, BrowserDispatchDenied)
    assert decision.error.detail_code == PolicyReasonCode.INVALID_TARGET_URL


@pytest.mark.parametrize(("browser_request", "result"), REQUEST_RESULT_CASES)
def test_action_and_result_discriminators_are_total(
    browser_request: BrowserRequest,
    result: BrowserResult,
) -> None:
    """Every supported request has one deterministic action and result kind."""
    assert isinstance(browser_action(browser_request), BrowserAction)
    assert expected_result_kind(browser_request) is result.kind
    assert isinstance(result.kind, BrowserResultKind)


def test_explicit_browser_adapter_error_preserves_only_stable_code() -> None:
    """Known adapter failures retain their code but never arbitrary text."""
    normalized = normalize_adapter_exception(
        BrowserAdapterError(BrowserErrorCode.POPUP_DENIED)
    )

    assert normalized.reason_code is BrowserErrorCode.POPUP_DENIED
    assert normalized.detail_code == "browser.popup_denied"
