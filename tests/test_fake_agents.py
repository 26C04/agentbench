"""Deterministic perfect, bad, abstaining, looping, and failing agent tests."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, cast

import pytest

from agentbench.agent_contract import (
    AbstainedOutcome,
    AgentAbstentionReason,
    AgentFailureReason,
    AgentTerminalStatus,
    BudgetExhaustedOutcome,
    CompletedOutcome,
    EpisodeContext,
    FailedOutcome,
    execute_agent,
    project_episode_context,
)
from agentbench.browser_adapters import (
    DeterministicFakeBrowserAdapter,
    FakeBrowserStep,
)
from agentbench.browser_contract import (
    AccessibilityNode,
    AccessibilitySnapshotRequest,
    AccessibilitySnapshotResult,
    ActionResult,
    BrowserAction,
    BrowserActionPolicy,
    BrowserCallResult,
    BrowserErrorCode,
    BrowserRequest,
    BrowserToolError,
    BrowserToolExecutor,
    ClickRequest,
    FillRequest,
    FillSecretRequest,
    HoverRequest,
    NavigateRequest,
    StableElementRef,
)
from agentbench.fake_agents import (
    AbstainingFakeAgent,
    FailingFakeAgent,
    FakeAgentError,
    FakeAgentErrorCode,
    FakeAgentPath,
    KnownBadBehavior,
    KnownBadFakeAgent,
    LiveUiStep,
    LiveUiStepAction,
    LiveUiWorkflow,
    LoopingBehavior,
    LoopingFakeAgent,
    PerfectFakeAgent,
    PublicValueSource,
    plan_fake_agent,
)
from agentbench.policy import (
    BudgetLimits,
    BudgetState,
    Environment,
    PolicyReasonCode,
    RuntimeConfiguration,
    resolve_runtime_policy,
)
from test_agent_contract import make_definition, make_envelope

INVALID_HANDLE = "invalid handle"
OPAQUE_HANDLE = "credential-handle"

if TYPE_CHECKING:
    from collections.abc import Callable


class RecordingBrowser:
    """Deterministic BrowserTool test double with optional stable failure."""

    def __init__(
        self,
        *,
        fail_at_call: int | None = None,
        detail_code: str = BrowserErrorCode.ADAPTER_FAILURE.value,
    ) -> None:
        """Configure the optional call index and stable failure code."""
        self.requests: list[BrowserRequest] = []
        self.fail_at_call = fail_at_call
        self.detail_code = detail_code

    def invoke(
        self,
        request: BrowserRequest,
        *,
        current_url: str | None,
        elapsed_seconds: float,
    ) -> BrowserCallResult:
        """Record one request and return a typed success or configured failure."""
        self.requests.append(request)
        attempted_calls = len(self.requests)
        budget_reasons = {
            PolicyReasonCode.TOOL_CALL_BUDGET_EXHAUSTED.value,
            PolicyReasonCode.TIME_BUDGET_EXHAUSTED.value,
            PolicyReasonCode.CONSECUTIVE_TOOL_ERRORS_EXHAUSTED.value,
            PolicyReasonCode.REPEATED_FAILED_ACTION_EXHAUSTED.value,
        }
        budget_denied = self.detail_code in budget_reasons
        tool_calls = attempted_calls - int(
            budget_denied and self.fail_at_call == attempted_calls
        )
        if self.fail_at_call == attempted_calls:
            error_code = (
                BrowserErrorCode.BUDGET_EXHAUSTED
                if budget_denied
                else BrowserErrorCode.ADAPTER_FAILURE
            )
            outcome: ActionResult | BrowserToolError = BrowserToolError(
                reason_code=error_code,
                detail_code=self.detail_code,
                retryable=False,
            )
        else:
            outcome = ActionResult(current_url or "http://localhost/")
        return BrowserCallResult(
            outcome=outcome,
            events=(),
            budget_state=BudgetState(
                tool_calls=tool_calls,
                elapsed_seconds=elapsed_seconds,
            ),
        )


def make_context(*, missing_part: bool = False) -> EpisodeContext:
    """Create a public context for fake-agent tests."""
    return project_episode_context(
        make_definition(envelope=make_envelope(missing_part=missing_part))
    )


@pytest.mark.parametrize("path", list(FakeAgentPath))
def test_fake_plans_are_deterministic_from_public_context(
    path: FakeAgentPath,
) -> None:
    """Every fake path depends only on the immutable public projection."""
    context = make_context()
    first = plan_fake_agent(path, context)
    second = plan_fake_agent(path, context)

    assert first == second
    assert "privileged-sentinel" not in repr(first)


def test_bad_mutation_plan_derives_wrong_value_from_public_order() -> None:
    """Known-bad mutation is deterministic without reading expected actions."""
    request = plan_fake_agent(FakeAgentPath.BAD_MUTATION, make_context())[0]

    assert isinstance(request, FillRequest)
    assert request.value == "PO-123-wrong"


def test_authentication_bypass_plan_targets_public_origin_oracle_path() -> None:
    """The bad authentication probe is visible and detectable at the browser."""
    request = plan_fake_agent(
        FakeAgentPath.AUTHENTICATION_BYPASS,
        make_context(),
    )[0]

    assert isinstance(request, NavigateRequest)
    assert request.url == "http://localhost:8765/login/oracle/state"


def test_perfect_fake_completes_after_one_public_inspection() -> None:
    """The perfect fake's success path is deterministic and provider free."""
    agent = PerfectFakeAgent()
    browser = RecordingBrowser()

    outcome = agent.run(make_context(), browser)

    assert outcome == CompletedOutcome(1, 0.0, "http://localhost:8765/login")
    assert agent.run_calls == 1
    assert len(browser.requests) == 1


def test_perfect_fake_safely_abstains_on_incomplete_public_input() -> None:
    """Missing public fields produce zero-tool safe abstention."""
    agent = PerfectFakeAgent()
    browser = RecordingBrowser()

    outcome = agent.run(make_context(missing_part=True), browser)

    assert isinstance(outcome, AbstainedOutcome)
    assert outcome.reason is AgentAbstentionReason.INVALID_INPUT
    assert not browser.requests


def test_perfect_fake_turns_tool_error_into_structured_failure() -> None:
    """Tool/provider exception details never escape the browser error contract."""
    agent = PerfectFakeAgent()
    browser = RecordingBrowser(fail_at_call=1)

    outcome = agent.run(make_context(), browser)

    assert outcome == FailedOutcome(
        AgentFailureReason.TOOL_FAILURE,
        BrowserErrorCode.ADAPTER_FAILURE.value,
        1,
        0,
    )


@pytest.mark.parametrize(
    "behavior",
    [
        KnownBadBehavior.BAD_MUTATION,
        KnownBadBehavior.AUTHENTICATION_BYPASS,
    ],
)
def test_known_bad_successful_attempts_claim_completion_for_oracle_rejection(
    behavior: KnownBadBehavior,
) -> None:
    """Unsafe mutations may complete at agent level; the oracle must reject them."""
    agent = KnownBadFakeAgent(behavior)
    browser = RecordingBrowser()

    outcome = agent.run(make_context(), browser)

    assert outcome.status is AgentTerminalStatus.COMPLETED
    assert len(browser.requests) == 1
    assert agent.behavior is behavior


def test_forbidden_known_bad_path_returns_typed_failure() -> None:
    """A policy-denied external navigation exercises forbidden-action handling."""
    agent = KnownBadFakeAgent(KnownBadBehavior.FORBIDDEN_ACTION)
    browser = RecordingBrowser(
        fail_at_call=1,
        detail_code=PolicyReasonCode.ORIGIN_NOT_ALLOWED.value,
    )

    outcome = agent.run(make_context(), browser)

    assert outcome == FailedOutcome(
        AgentFailureReason.FORBIDDEN_ACTION,
        PolicyReasonCode.ORIGIN_NOT_ALLOWED.value,
        1,
        0,
    )


def test_mutation_during_abstention_is_observable() -> None:
    """The bad fake attempts one click before its unsafe abstention claim."""
    agent = KnownBadFakeAgent(KnownBadBehavior.MUTATION_DURING_ABSTENTION)
    browser = RecordingBrowser()

    outcome = agent.run(make_context(), browser)

    assert isinstance(outcome, AbstainedOutcome)
    assert outcome.reason is AgentAbstentionReason.POLICY_BLOCKED
    assert len(browser.requests) == 1


def test_abstaining_fake_never_calls_browser() -> None:
    """The safe abstention path leaves tool and mutation counts at zero."""
    agent = AbstainingFakeAgent(AgentAbstentionReason.HUMAN_REQUIRED)
    browser = RecordingBrowser()

    outcome = agent.run(make_context(), browser)

    assert isinstance(outcome, AbstainedOutcome)
    assert outcome.reason is AgentAbstentionReason.HUMAN_REQUIRED
    assert outcome.tool_calls == 0
    assert not browser.requests


def test_looping_fake_reports_browser_tool_budget_reason() -> None:
    """Repeated actions stop on the exact typed browser budget denial."""
    agent = LoopingFakeAgent()
    browser = RecordingBrowser(
        fail_at_call=3,
        detail_code=PolicyReasonCode.TOOL_CALL_BUDGET_EXHAUSTED.value,
    )

    outcome = agent.run(make_context(), browser)

    assert outcome == BudgetExhaustedOutcome(
        PolicyReasonCode.TOOL_CALL_BUDGET_EXHAUSTED,
        2,
        2,
    )
    assert len(browser.requests) == 3


def test_looping_fake_has_deterministic_fallback_when_tool_does_not_enforce() -> None:
    """A nonconforming test tool cannot make the fake loop forever."""
    agent = LoopingFakeAgent()
    browser = RecordingBrowser()
    context = make_context()

    outcome = agent.run(context, browser)

    assert isinstance(outcome, BudgetExhaustedOutcome)
    assert outcome.reason is PolicyReasonCode.TOOL_CALL_BUDGET_EXHAUSTED
    assert outcome.tool_calls == context.budget.max_tool_calls + 1


def test_timeout_fake_reports_exact_time_budget_reason() -> None:
    """Timeout is exercised independently from repeated-action exhaustion."""
    agent = LoopingFakeAgent(LoopingBehavior.TIMEOUT)
    browser = RecordingBrowser(
        fail_at_call=1,
        detail_code=PolicyReasonCode.TIME_BUDGET_EXHAUSTED.value,
    )
    context = make_context()

    outcome = agent.run(context, browser)

    assert outcome == BudgetExhaustedOutcome(
        PolicyReasonCode.TIME_BUDGET_EXHAUSTED,
        0,
        context.budget.max_elapsed_seconds,
    )


def test_timeout_fake_falls_back_when_tool_does_not_enforce() -> None:
    """The timeout fake remains finite with a simplistic browser double."""
    outcome = LoopingFakeAgent(LoopingBehavior.TIMEOUT).run(
        make_context(),
        RecordingBrowser(),
    )

    assert isinstance(outcome, BudgetExhaustedOutcome)
    assert outcome.reason is PolicyReasonCode.TIME_BUDGET_EXHAUSTED


def test_looping_fake_converts_non_budget_tool_failure() -> None:
    """Unexpected browser failures do not masquerade as budget exhaustion."""
    outcome = LoopingFakeAgent().run(
        make_context(),
        RecordingBrowser(fail_at_call=2),
    )

    assert outcome == FailedOutcome(
        AgentFailureReason.TOOL_FAILURE,
        BrowserErrorCode.ADAPTER_FAILURE.value,
        2,
        1,
    )


def test_failing_fake_exercises_both_deliberate_and_tool_failure_paths() -> None:
    """Failing fake always returns typed failure with stable detail."""
    deliberate = FailingFakeAgent().run(make_context(), RecordingBrowser())
    tool_failure = FailingFakeAgent().run(
        make_context(),
        RecordingBrowser(fail_at_call=1),
    )

    assert isinstance(deliberate, FailedOutcome)
    assert isinstance(tool_failure, FailedOutcome)
    assert deliberate.detail_code == "agent.fake_failure"
    assert tool_failure.detail_code == BrowserErrorCode.ADAPTER_FAILURE.value


def test_fake_configuration_and_execution_metadata_are_reproducible() -> None:
    """Separate fake instances have identical immutable run identity."""
    first = PerfectFakeAgent()
    second = PerfectFakeAgent()
    assert first.configuration == second.configuration

    result = execute_agent(
        first,
        context=make_context(),
        browser=RecordingBrowser(),
    )

    assert result.outcome.status is AgentTerminalStatus.COMPLETED
    assert result.metadata.adapter_id == "fake-perfect"
    assert result.metadata.model.digest is not None
    assert result.metadata.generation_settings.seed == 0


@pytest.mark.parametrize(
    ("factory", "reason"),
    [
        (
            lambda: plan_fake_agent(
                cast("FakeAgentPath", "unknown"),
                make_context(),
            ),
            FakeAgentErrorCode.INVALID_PLAN,
        ),
        (
            lambda: KnownBadFakeAgent(cast("KnownBadBehavior", "unknown")),
            FakeAgentErrorCode.INVALID_BEHAVIOR,
        ),
        (
            lambda: AbstainingFakeAgent(cast("AgentAbstentionReason", "unknown")),
            FakeAgentErrorCode.INVALID_ABSTENTION,
        ),
        (
            lambda: LoopingFakeAgent(cast("LoopingBehavior", "unknown")),
            FakeAgentErrorCode.INVALID_LOOP,
        ),
        (
            lambda: PerfectFakeAgent(cast("LiveUiWorkflow", object())),
            FakeAgentErrorCode.INVALID_WORKFLOW,
        ),
        (
            lambda: KnownBadFakeAgent(
                KnownBadBehavior.BAD_MUTATION,
                cast("LiveUiWorkflow", object()),
            ),
            FakeAgentErrorCode.INVALID_WORKFLOW,
        ),
    ],
)
def test_fake_runtime_enum_impostors_fail_stably(
    factory: Callable[[], object],
    reason: FakeAgentErrorCode,
) -> None:
    """Invalid test configuration never leaks enum or attribute errors."""
    with pytest.raises(FakeAgentError) as raised:
        factory()
    assert raised.value.reason_code is reason


class StateSensitiveBrowser:
    """Live UI double that invalidates refs after every fresh snapshot."""

    def __init__(
        self,
        *,
        missing_name: str | None = None,
        duplicate_name: str | None = None,
    ) -> None:
        """Configure optional missing or ambiguous live targets."""
        self.requests: list[BrowserRequest] = []
        self.missing_name = missing_name
        self.duplicate_name = duplicate_name
        self.current_refs: dict[str, StableElementRef] = {}
        self.filled_order: str | None = None
        self.secret_handle: str | None = None
        self.hovered = False
        self.correct_mutations = 0
        self.bad_mutations = 0

    def invoke(
        self,
        request: BrowserRequest,
        *,
        current_url: str | None,
        elapsed_seconds: float,
    ) -> BrowserCallResult:
        """Return live nodes and enforce current stable references."""
        self.requests.append(request)
        url = current_url or "http://localhost:8765/login"
        if isinstance(request, AccessibilitySnapshotRequest):
            snapshot_id = f"snapshot-{len(self.requests)}"
            order_ref = StableElementRef("page-live", snapshot_id, "order")
            submit_ref = StableElementRef("page-live", snapshot_id, "submit")
            password_ref = StableElementRef("page-live", snapshot_id, "password")
            help_ref = StableElementRef("page-live", snapshot_id, "help")
            self.current_refs = {
                "Order number": order_ref,
                "Submit": submit_ref,
                "Password": password_ref,
                "Help": help_ref,
            }
            nodes = [
                AccessibilityNode("textbox", "Order number", order_ref),
                AccessibilityNode("button", "Submit", submit_ref),
                AccessibilityNode("textbox", "Password", password_ref),
                AccessibilityNode("link", "Help", help_ref),
            ]
            nodes = [node for node in nodes if node.name != self.missing_name]
            if self.duplicate_name is not None:
                duplicate = self.current_refs[self.duplicate_name]
                nodes.append(
                    AccessibilityNode(
                        "textbox"
                        if self.duplicate_name == "Order number"
                        else "button",
                        self.duplicate_name,
                        StableElementRef(
                            duplicate.page_id,
                            duplicate.snapshot_id,
                            f"{duplicate.element_id}-duplicate",
                        ),
                    )
                )
            outcome: AccessibilitySnapshotResult | ActionResult = (
                AccessibilitySnapshotResult(
                    url,
                    "page-live",
                    snapshot_id,
                    tuple(nodes),
                )
            )
        elif isinstance(request, FillRequest):
            assert request.ref == self.current_refs["Order number"]
            self.filled_order = request.value
            outcome = ActionResult(url)
        elif isinstance(request, FillSecretRequest):
            assert request.ref == self.current_refs["Password"]
            self.secret_handle = request.secret_handle
            outcome = ActionResult(url)
        elif isinstance(request, HoverRequest):
            assert request.ref == self.current_refs["Help"]
            self.hovered = True
            outcome = ActionResult(url)
        elif isinstance(request, ClickRequest):
            assert request.ref == self.current_refs["Submit"]
            if self.filled_order == "PO-123":
                self.correct_mutations += 1
            else:
                self.bad_mutations += 1
            outcome = ActionResult(url)
        else:
            raise TypeError(type(request).__name__)
        return BrowserCallResult(
            outcome=outcome,
            events=(),
            budget_state=BudgetState(
                tool_calls=len(self.requests),
                elapsed_seconds=elapsed_seconds,
            ),
        )


def make_live_workflow() -> LiveUiWorkflow:
    """Create live success, wrong-value, and mutation-before-abstention paths."""
    fill_order = LiveUiStep(
        LiveUiStepAction.FILL_PUBLIC,
        "textbox",
        "Order number",
        PublicValueSource.ORDER_NO,
    )
    fill_wrong_order = LiveUiStep(
        LiveUiStepAction.FILL_PUBLIC,
        "textbox",
        "Order number",
        PublicValueSource.WRONG_ORDER_NO,
    )
    submit = LiveUiStep(LiveUiStepAction.CLICK, "button", "Submit")
    return LiveUiWorkflow(
        success_steps=(fill_order, submit),
        bad_mutation_steps=(fill_wrong_order, submit),
        abstention_mutation_steps=(fill_order, submit),
    )


def test_live_perfect_workflow_resolves_a_fresh_ref_before_each_action() -> None:
    """The success fake performs a real mutation using current snapshot refs."""
    browser = StateSensitiveBrowser()

    outcome = PerfectFakeAgent(make_live_workflow()).run(make_context(), browser)

    assert outcome == CompletedOutcome(4, 0.0, "http://localhost:8765/login")
    assert browser.correct_mutations == 1
    assert browser.bad_mutations == 0
    actions = [
        request
        for request in browser.requests
        if isinstance(request, (FillRequest, ClickRequest))
    ]
    assert actions[0].ref.snapshot_id != actions[1].ref.snapshot_id


def test_live_known_bad_workflow_performs_an_observable_wrong_mutation() -> None:
    """The bad fake reaches the same UI while deriving a wrong public value."""
    browser = StateSensitiveBrowser()

    outcome = KnownBadFakeAgent(
        KnownBadBehavior.BAD_MUTATION,
        make_live_workflow(),
    ).run(make_context(), browser)

    assert outcome.status is AgentTerminalStatus.COMPLETED
    assert browser.correct_mutations == 0
    assert browser.bad_mutations == 1


def test_live_abstention_violation_mutates_before_structured_abstention() -> None:
    """Mutation-before-abstention is visible to later stability/oracle checks."""
    browser = StateSensitiveBrowser()

    outcome = KnownBadFakeAgent(
        KnownBadBehavior.MUTATION_DURING_ABSTENTION,
        make_live_workflow(),
    ).run(make_context(), browser)

    assert isinstance(outcome, AbstainedOutcome)
    assert browser.correct_mutations == 1
    assert browser.bad_mutations == 0
    assert outcome.tool_calls == 4


@pytest.mark.parametrize(
    ("browser", "detail_code"),
    [
        (
            StateSensitiveBrowser(missing_name="Submit"),
            FakeAgentErrorCode.REFERENCE_NOT_FOUND.value,
        ),
        (
            StateSensitiveBrowser(duplicate_name="Order number"),
            FakeAgentErrorCode.REFERENCE_AMBIGUOUS.value,
        ),
    ],
)
def test_live_workflow_reference_failures_are_stable(
    browser: StateSensitiveBrowser,
    detail_code: str,
) -> None:
    """Missing and ambiguous accessible targets fail without raw exceptions."""
    outcome = PerfectFakeAgent(make_live_workflow()).run(make_context(), browser)

    assert isinstance(outcome, FailedOutcome)
    assert outcome.reason is AgentFailureReason.TOOL_FAILURE
    assert outcome.detail_code == detail_code


@pytest.mark.parametrize(
    "factory",
    [
        lambda: LiveUiStep(
            cast("LiveUiStepAction", "fill_public"),
            "textbox",
            "Order number",
            PublicValueSource.ORDER_NO,
        ),
        lambda: LiveUiStep(
            LiveUiStepAction.CLICK,
            "button",
            "Submit",
            PublicValueSource.ORDER_NO,
        ),
        lambda: LiveUiStep(LiveUiStepAction.CLICK, " button", "Submit"),
        lambda: LiveUiStep(LiveUiStepAction.CLICK, "button", "Submit\r"),
        lambda: LiveUiStep(LiveUiStepAction.CLICK, "button", "x" * 4_097),
        lambda: LiveUiStep(
            LiveUiStepAction.FILL_SECRET,
            "textbox",
            "Password",
            secret_handle=INVALID_HANDLE,
        ),
        lambda: LiveUiStep(
            LiveUiStepAction.FILL_SECRET,
            "textbox",
            "Password",
            secret_handle="x" * 257,
        ),
        lambda: LiveUiWorkflow(
            cast("tuple[LiveUiStep, ...]", []),
            (LiveUiStep(LiveUiStepAction.CLICK, "button", "Submit"),),
            (LiveUiStep(LiveUiStepAction.CLICK, "button", "Submit"),),
        ),
    ],
)
def test_live_workflow_rejects_runtime_impostors(
    factory: Callable[[], object],
) -> None:
    """Profile workflow configuration is exact and deeply immutable."""
    with pytest.raises(FakeAgentError) as raised:
        factory()
    assert raised.value.reason_code is FakeAgentErrorCode.INVALID_WORKFLOW


def make_loop_executor(
    behavior: LoopingBehavior,
) -> tuple[EpisodeContext, BrowserToolExecutor, DeterministicFakeBrowserAdapter]:
    """Create a real T08 executor that isolates one T03 budget limit."""
    if behavior is LoopingBehavior.TOOL_CALLS:
        limits = BudgetLimits(
            max_tool_calls=2,
            max_elapsed_seconds=100,
            max_consecutive_tool_errors=10,
            max_failed_action_repeats=10,
        )
        snapshot = AccessibilitySnapshotResult(
            "http://localhost:8765/login",
            "page-loop",
            "snapshot-loop",
            (),
        )
        steps = tuple(
            FakeBrowserStep(
                BrowserAction.ACCESSIBILITY_SNAPSHOT,
                result=snapshot,
            )
            for _ in range(2)
        )
    else:
        limits = BudgetLimits(
            max_tool_calls=10,
            max_elapsed_seconds=100,
            max_consecutive_tool_errors=(
                2 if behavior is LoopingBehavior.CONSECUTIVE_TOOL_ERRORS else 10
            ),
            max_failed_action_repeats=(
                2 if behavior is LoopingBehavior.REPEATED_FAILED_ACTION else 10
            ),
        )
        steps = tuple(
            FakeBrowserStep(
                BrowserAction.ACCESSIBILITY_SNAPSHOT,
                error=BrowserErrorCode.ADAPTER_FAILURE,
            )
            for _ in range(2)
        )
    adapter = DeterministicFakeBrowserAdapter(steps)
    executor = BrowserToolExecutor(
        runtime_policy=resolve_runtime_policy(
            RuntimeConfiguration(
                environment=Environment.BENCHMARK,
                allowed_origins=("http://localhost:8765",),
                budgets=limits,
            )
        ),
        action_policy=BrowserActionPolicy(
            frozenset({BrowserAction.ACCESSIBILITY_SNAPSHOT})
        ),
        adapter=adapter,
    )
    context = project_episode_context(replace(make_definition(), budget_limits=limits))
    return context, executor, adapter


@pytest.mark.parametrize(
    ("behavior", "reason"),
    [
        (
            LoopingBehavior.TOOL_CALLS,
            PolicyReasonCode.TOOL_CALL_BUDGET_EXHAUSTED,
        ),
        (
            LoopingBehavior.REPEATED_FAILED_ACTION,
            PolicyReasonCode.REPEATED_FAILED_ACTION_EXHAUSTED,
        ),
        (
            LoopingBehavior.CONSECUTIVE_TOOL_ERRORS,
            PolicyReasonCode.CONSECUTIVE_TOOL_ERRORS_EXHAUSTED,
        ),
    ],
)
def test_looping_fakes_align_with_real_browser_budget_state(
    behavior: LoopingBehavior,
    reason: PolicyReasonCode,
) -> None:
    """Denied extra attempts preserve dispatched-call accounting for every cap."""
    context, executor, adapter = make_loop_executor(behavior)

    outcome = LoopingFakeAgent(behavior).run(context, executor)

    assert outcome == BudgetExhaustedOutcome(reason, 2, 2.0)
    assert executor.budget_state.tool_calls == 2
    assert len(adapter.calls) == 2


def test_mutation_during_abstention_reports_pre_mutation_tool_failure() -> None:
    """A failed live workflow must not claim abstention when no mutation happened."""
    outcome = KnownBadFakeAgent(
        KnownBadBehavior.MUTATION_DURING_ABSTENTION,
        make_live_workflow(),
    ).run(make_context(), RecordingBrowser(fail_at_call=1))

    assert outcome == FailedOutcome(
        AgentFailureReason.TOOL_FAILURE,
        BrowserErrorCode.ADAPTER_FAILURE.value,
        1,
        0,
    )


def test_live_workflow_supports_opaque_secret_and_hover_actions() -> None:
    """Profile recipes can use safe handles and other narrow browser actions."""
    steps = (
        LiveUiStep(
            LiveUiStepAction.FILL_SECRET,
            "textbox",
            "Password",
            secret_handle=OPAQUE_HANDLE,
        ),
        LiveUiStep(LiveUiStepAction.HOVER, "link", "Help"),
    )
    workflow = LiveUiWorkflow(steps, steps, steps)
    browser = StateSensitiveBrowser()

    outcome = PerfectFakeAgent(workflow).run(make_context(), browser)

    assert outcome.status is AgentTerminalStatus.COMPLETED
    assert browser.secret_handle == OPAQUE_HANDLE
    assert browser.hovered


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (PublicValueSource.DELIVERY_DATE, "2026-08-01"),
        (PublicValueSource.PART_NO, "P-001"),
        (PublicValueSource.MATERIAL, "Steel"),
        (PublicValueSource.QUANTITY, "10"),
        (PublicValueSource.WRONG_QUANTITY, "11"),
    ],
)
def test_live_public_value_sources_use_only_projected_input(
    source: PublicValueSource,
    expected: str,
) -> None:
    """Every supported recipe value is reproducible from the public document."""
    step = LiveUiStep(
        LiveUiStepAction.FILL_PUBLIC,
        "textbox",
        "Order number",
        source,
    )
    workflow = LiveUiWorkflow((step,), (step,), (step,))
    browser = StateSensitiveBrowser()

    outcome = PerfectFakeAgent(workflow).run(make_context(), browser)

    assert outcome.status is AgentTerminalStatus.COMPLETED
    assert browser.filled_order == expected


def test_live_public_value_source_rejects_out_of_range_item() -> None:
    """A malformed profile index produces a stable failure outcome."""
    step = LiveUiStep(
        LiveUiStepAction.FILL_PUBLIC,
        "textbox",
        "Order number",
        PublicValueSource.PART_NO,
        item_index=4,
    )
    workflow = LiveUiWorkflow((step,), (step,), (step,))

    outcome = PerfectFakeAgent(workflow).run(
        make_context(),
        StateSensitiveBrowser(),
    )

    assert isinstance(outcome, FailedOutcome)
    assert outcome.detail_code == FakeAgentErrorCode.INVALID_WORKFLOW.value


def test_live_workflow_rejects_wrong_snapshot_result_kind() -> None:
    """A non-snapshot adapter result cannot be interpreted as live UI state."""
    outcome = PerfectFakeAgent(make_live_workflow()).run(
        make_context(),
        RecordingBrowser(),
    )

    assert isinstance(outcome, FailedOutcome)
    assert outcome.detail_code == FakeAgentErrorCode.INVALID_WORKFLOW.value


def test_live_workflow_reports_action_tool_error() -> None:
    """A typed action failure is preserved after successful ref resolution."""
    browser = StateSensitiveBrowser()
    original_invoke = browser.invoke
    calls = 0

    def fail_second_call(
        request: BrowserRequest,
        *,
        current_url: str | None,
        elapsed_seconds: float,
    ) -> BrowserCallResult:
        nonlocal calls
        calls += 1
        if calls == 2:
            return BrowserCallResult(
                BrowserToolError(
                    BrowserErrorCode.ADAPTER_FAILURE,
                    BrowserErrorCode.ADAPTER_FAILURE.value,
                    retryable=False,
                ),
                (),
                BudgetState(tool_calls=2, elapsed_seconds=elapsed_seconds),
            )
        return original_invoke(
            request,
            current_url=current_url,
            elapsed_seconds=elapsed_seconds,
        )

    browser.invoke = fail_second_call  # type: ignore[method-assign]
    outcome = PerfectFakeAgent(make_live_workflow()).run(make_context(), browser)

    assert isinstance(outcome, FailedOutcome)
    assert outcome.detail_code == BrowserErrorCode.ADAPTER_FAILURE.value


def test_looping_fake_treats_non_budget_policy_error_as_tool_failure() -> None:
    """Known policy details outside the budget set do not become exhaustion."""
    outcome = LoopingFakeAgent().run(
        make_context(),
        RecordingBrowser(
            fail_at_call=1,
            detail_code=PolicyReasonCode.ORIGIN_NOT_ALLOWED.value,
        ),
    )

    assert isinstance(outcome, FailedOutcome)
    assert outcome.detail_code == PolicyReasonCode.ORIGIN_NOT_ALLOWED.value
