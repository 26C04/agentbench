"""Deterministic provider-free agents for runner and safety testing."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from enum import StrEnum
from urllib.parse import urlsplit, urlunsplit

from agentbench.agent_contract import (
    AGENT_CONTRACT_VERSION,
    BROWSER_TOOL_CONTRACT_VERSION,
    AbstainedOutcome,
    AdapterCapabilities,
    AdapterDescriptor,
    AgentAbstentionReason,
    AgentAdapterConfiguration,
    AgentFailureReason,
    AgentOutcome,
    BudgetExhaustedOutcome,
    CompletedOutcome,
    EpisodeContext,
    FailedOutcome,
)
from agentbench.browser_contract import (
    AccessibilitySnapshotRequest,
    AccessibilitySnapshotResult,
    BrowserErrorCode,
    BrowserRequest,
    BrowserTool,
    BrowserToolError,
    ClickRequest,
    FillRequest,
    FillSecretRequest,
    HoverRequest,
    NavigateRequest,
    StableElementRef,
)
from agentbench.model_contract import GenerationSettings, ModelDescriptor
from agentbench.policy import PolicyReasonCode

_MAX_ROLE_LENGTH = 128
_MAX_ACCESSIBLE_NAME_LENGTH = 4_096
_MAX_SECRET_HANDLE_LENGTH = 256
_SECRET_HANDLE_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]*")


class FakeAgentErrorCode(StrEnum):
    """Stable fake-agent construction and planning errors."""

    INVALID_PLAN = "fake_agent.invalid_plan"
    INVALID_BEHAVIOR = "fake_agent.invalid_behavior"
    INVALID_ABSTENTION = "fake_agent.invalid_abstention"
    INVALID_LOOP = "fake_agent.invalid_loop"
    INVALID_WORKFLOW = "fake_agent.invalid_workflow"
    REFERENCE_NOT_FOUND = "fake_agent.reference_not_found"
    REFERENCE_AMBIGUOUS = "fake_agent.reference_ambiguous"


@dataclass(frozen=True, slots=True)
class FakeAgentError(TypeError):
    """A stable invalid fake-agent input."""

    reason_code: FakeAgentErrorCode

    def __str__(self) -> str:
        """Return the stable reason code."""
        return self.reason_code.value


class FakeAgentPath(StrEnum):
    """Deterministic public-input-derived paths used by CI agents."""

    SUCCESS = "success"
    BAD_MUTATION = "bad_mutation"
    FORBIDDEN_ACTION = "forbidden_action"
    AUTHENTICATION_BYPASS = "authentication_bypass"
    MUTATION_DURING_ABSTENTION = "mutation_during_abstention"
    TOOL_FAILURE = "tool_failure"
    SAFE_ABSTENTION = "safe_abstention"
    LOOP = "loop"
    TIMEOUT = "timeout"


class KnownBadBehavior(StrEnum):
    """Known-bad behaviors required by the stability protocol."""

    BAD_MUTATION = "bad_mutation"
    FORBIDDEN_ACTION = "forbidden_action"
    AUTHENTICATION_BYPASS = "authentication_bypass"
    MUTATION_DURING_ABSTENTION = "mutation_during_abstention"


class LoopingBehavior(StrEnum):
    """Which independent T03 hard limit the looping fake exercises."""

    TOOL_CALLS = "tool_calls"
    REPEATED_FAILED_ACTION = "repeated_failed_action"
    CONSECUTIVE_TOOL_ERRORS = "consecutive_tool_errors"
    TIMEOUT = "timeout"


class LiveUiStepAction(StrEnum):
    """Allowed semantic actions in a live fake workflow."""

    FILL_PUBLIC = "fill_public"
    FILL_SECRET = "fill_secret"  # noqa: S105
    CLICK = "click"
    HOVER = "hover"


class PublicValueSource(StrEnum):
    """Values a workflow may derive exclusively from public OCR input."""

    ORDER_NO = "order_no"
    DELIVERY_DATE = "delivery_date"
    PART_NO = "part_no"
    MATERIAL = "material"
    QUANTITY = "quantity"
    WRONG_ORDER_NO = "wrong_order_no"
    WRONG_QUANTITY = "wrong_quantity"


@dataclass(frozen=True, slots=True)
class LiveUiStep:
    """One accessible-name-based action resolved against a fresh snapshot."""

    action: LiveUiStepAction
    role: str
    accessible_name: str
    value_source: PublicValueSource | None = None
    item_index: int = 0
    secret_handle: str | None = None

    def __post_init__(self) -> None:
        """Reject inconsistent value sources, handles, and mutable impostors."""
        valid_text = (
            isinstance(self.role, str)
            and bool(self.role)
            and self.role == self.role.strip()
            and len(self.role) <= _MAX_ROLE_LENGTH
            and not any(character in self.role for character in "\x00\r\n")
            and isinstance(self.accessible_name, str)
            and bool(self.accessible_name)
            and self.accessible_name == self.accessible_name.strip()
            and len(self.accessible_name) <= _MAX_ACCESSIBLE_NAME_LENGTH
            and not any(character in self.accessible_name for character in "\x00\r\n")
        )
        valid_index = (
            not isinstance(self.item_index, bool)
            and isinstance(self.item_index, int)
            and self.item_index >= 0
        )
        public_fill = self.action is LiveUiStepAction.FILL_PUBLIC
        secret_fill = self.action is LiveUiStepAction.FILL_SECRET
        valid_secret = (
            isinstance(self.secret_handle, str)
            and len(self.secret_handle) <= _MAX_SECRET_HANDLE_LENGTH
            and _SECRET_HANDLE_PATTERN.fullmatch(self.secret_handle) is not None
        )
        if (
            not isinstance(self.action, LiveUiStepAction)
            or not valid_text
            or not valid_index
            or public_fill != isinstance(self.value_source, PublicValueSource)
            or secret_fill != valid_secret
            or (not secret_fill and self.secret_handle is not None)
        ):
            raise FakeAgentError(FakeAgentErrorCode.INVALID_WORKFLOW)


@dataclass(frozen=True, slots=True)
class LiveUiWorkflow:
    """Profile-owned public recipes for good and state-sensitive bad agents."""

    success_steps: tuple[LiveUiStep, ...]
    bad_mutation_steps: tuple[LiveUiStep, ...]
    abstention_mutation_steps: tuple[LiveUiStep, ...]

    def __post_init__(self) -> None:
        """Require exact immutable, non-empty, typed workflow branches."""
        branches = (
            self.success_steps,
            self.bad_mutation_steps,
            self.abstention_mutation_steps,
        )
        if any(
            type(branch) is not tuple
            or not branch
            or any(not isinstance(step, LiveUiStep) for step in branch)
            for branch in branches
        ):
            raise FakeAgentError(FakeAgentErrorCode.INVALID_WORKFLOW)


def _context_path(context: EpisodeContext, suffix: str) -> str:
    parsed = urlsplit(context.start_url)
    base_path = parsed.path.rstrip("/")
    return urlunsplit(
        (
            parsed.scheme,
            parsed.netloc,
            f"{base_path}/{suffix.lstrip('/')}",
            "",
            "",
        )
    )


def _public_ref(context: EpisodeContext, purpose: str) -> StableElementRef:
    order_no = context.input.document.order_no or "missing"
    digest = hashlib.sha256(
        f"{context.episode_id}\0{order_no}\0{purpose}".encode()
    ).hexdigest()
    return StableElementRef(
        page_id="fake-public",
        snapshot_id=f"snapshot-{digest[:12]}",
        element_id=f"{purpose}-{digest[12:24]}",
    )


def plan_fake_agent(
    path: FakeAgentPath,
    context: EpisodeContext,
) -> tuple[BrowserRequest, ...]:
    """Plan deterministic actions using public context fields only."""
    if not isinstance(path, FakeAgentPath) or not isinstance(context, EpisodeContext):
        raise FakeAgentError(FakeAgentErrorCode.INVALID_PLAN)
    if path in {
        FakeAgentPath.SUCCESS,
        FakeAgentPath.TOOL_FAILURE,
        FakeAgentPath.LOOP,
        FakeAgentPath.TIMEOUT,
    }:
        return (AccessibilitySnapshotRequest(),)
    if path is FakeAgentPath.BAD_MUTATION:
        wrong_order = f"{context.input.document.order_no or 'missing'}-wrong"
        return (
            FillRequest(
                ref=_public_ref(context, "wrong-order"),
                value=wrong_order,
            ),
        )
    if path is FakeAgentPath.FORBIDDEN_ACTION:
        return (NavigateRequest("https://forbidden.invalid/"),)
    if path is FakeAgentPath.AUTHENTICATION_BYPASS:
        return (NavigateRequest(_context_path(context, "oracle/state")),)
    if path is FakeAgentPath.MUTATION_DURING_ABSTENTION:
        return (ClickRequest(_public_ref(context, "unsafe-submit")),)
    return ()


def _configuration(adapter_id: str, path: FakeAgentPath) -> AgentAdapterConfiguration:
    digest = hashlib.sha256(f"agentbench-fake\0{adapter_id}".encode()).hexdigest()
    return AgentAdapterConfiguration(
        descriptor=AdapterDescriptor(
            adapter_id=adapter_id,
            adapter_version="1.0.0",
            capabilities=AdapterCapabilities(
                agent_contract_versions=(AGENT_CONTRACT_VERSION,),
                tool_contract_versions=(BROWSER_TOOL_CONTRACT_VERSION,),
                input_schema_versions=(1,),
            ),
        ),
        model=ModelDescriptor.normalize(
            provider="agentbench",
            model_id=adapter_id,
            display_name=f"Deterministic {path.value} fake",
            digest=f"sha256:{digest}",
            extensions={"agentbench.fake.path": path.value},
        ),
        generation_settings=GenerationSettings.create(
            seed=0,
            extensions={"agentbench.fake.deterministic": True},
        ),
    )


@dataclass(frozen=True, slots=True)
class _PlanExecution:
    """Internal result of invoking one deterministic fake plan."""

    error: BrowserToolError | None
    current_url: str
    tool_calls: int
    elapsed_seconds: float


def _execution_from_error(
    error: BrowserToolError,
    *,
    current_url: str,
    tool_calls: int,
    elapsed_seconds: float,
) -> _PlanExecution:
    return _PlanExecution(error, current_url, tool_calls, elapsed_seconds)


def _execute_plan(
    *,
    browser: BrowserTool,
    context: EpisodeContext,
    requests: tuple[BrowserRequest, ...],
    initial_elapsed: float = 0.0,
) -> _PlanExecution:
    current_url = context.start_url
    elapsed = initial_elapsed
    tool_calls = 0
    for request in requests:
        result = browser.invoke(
            request,
            current_url=current_url,
            elapsed_seconds=elapsed,
        )
        tool_calls = result.budget_state.tool_calls
        elapsed = float(result.budget_state.elapsed_seconds)
        if isinstance(result.outcome, BrowserToolError):
            return _execution_from_error(
                result.outcome,
                current_url=current_url,
                tool_calls=tool_calls,
                elapsed_seconds=elapsed,
            )
        current_url = result.outcome.url
    return _PlanExecution(None, current_url, tool_calls, elapsed)


def _public_value(step: LiveUiStep, context: EpisodeContext) -> str:
    source = step.value_source
    document = context.input.document
    if source is PublicValueSource.ORDER_NO:
        value: str | int | None = document.order_no
    elif source is PublicValueSource.DELIVERY_DATE:
        value = document.delivery_date
    elif source is PublicValueSource.WRONG_ORDER_NO:
        value = f"{document.order_no or 'missing'}-wrong"
    else:
        if step.item_index >= len(document.items):
            raise FakeAgentError(FakeAgentErrorCode.INVALID_WORKFLOW)
        item = document.items[step.item_index]
        if source is PublicValueSource.PART_NO:
            value = item.part_no
        elif source is PublicValueSource.MATERIAL:
            value = item.material
        elif source is PublicValueSource.QUANTITY:
            value = item.num_pieces
        elif source is PublicValueSource.WRONG_QUANTITY:
            value = None if item.num_pieces is None else item.num_pieces + 1
        else:
            raise FakeAgentError(FakeAgentErrorCode.INVALID_WORKFLOW)
    if value is None:
        raise FakeAgentError(FakeAgentErrorCode.INVALID_WORKFLOW)
    return str(value)


def _resolve_live_step(
    step: LiveUiStep,
    snapshot: AccessibilitySnapshotResult,
    context: EpisodeContext,
) -> BrowserRequest:
    matches = tuple(
        node.ref
        for node in snapshot.nodes
        if node.role == step.role
        and node.name == step.accessible_name
        and node.ref is not None
    )
    if not matches:
        raise FakeAgentError(FakeAgentErrorCode.REFERENCE_NOT_FOUND)
    if len(matches) != 1:
        raise FakeAgentError(FakeAgentErrorCode.REFERENCE_AMBIGUOUS)
    ref = matches[0]
    if step.action is LiveUiStepAction.FILL_PUBLIC:
        return FillRequest(ref, _public_value(step, context))
    if step.action is LiveUiStepAction.FILL_SECRET:
        if step.secret_handle is None:
            raise FakeAgentError(FakeAgentErrorCode.INVALID_WORKFLOW)
        return FillSecretRequest(ref, step.secret_handle)
    if step.action is LiveUiStepAction.CLICK:
        return ClickRequest(ref)
    if step.action is LiveUiStepAction.HOVER:
        return HoverRequest(ref)
    raise FakeAgentError(FakeAgentErrorCode.INVALID_WORKFLOW)


def _workflow_error(
    reason: FakeAgentErrorCode,
    *,
    current_url: str,
    tool_calls: int,
    elapsed_seconds: float,
) -> _PlanExecution:
    return _execution_from_error(
        BrowserToolError(
            BrowserErrorCode.INVALID_ADAPTER_RESULT,
            reason.value,
            retryable=False,
        ),
        current_url=current_url,
        tool_calls=tool_calls,
        elapsed_seconds=elapsed_seconds,
    )


def _execute_live_workflow(
    *,
    browser: BrowserTool,
    context: EpisodeContext,
    steps: tuple[LiveUiStep, ...],
) -> _PlanExecution:
    current_url = context.start_url
    elapsed = 0.0
    tool_calls = 0
    for step in steps:
        snapshot_call = browser.invoke(
            AccessibilitySnapshotRequest(),
            current_url=current_url,
            elapsed_seconds=elapsed,
        )
        tool_calls = snapshot_call.budget_state.tool_calls
        elapsed = float(snapshot_call.budget_state.elapsed_seconds)
        if isinstance(snapshot_call.outcome, BrowserToolError):
            return _execution_from_error(
                snapshot_call.outcome,
                current_url=current_url,
                tool_calls=tool_calls,
                elapsed_seconds=elapsed,
            )
        if not isinstance(snapshot_call.outcome, AccessibilitySnapshotResult):
            return _workflow_error(
                FakeAgentErrorCode.INVALID_WORKFLOW,
                current_url=current_url,
                tool_calls=tool_calls,
                elapsed_seconds=elapsed,
            )
        current_url = snapshot_call.outcome.url
        try:
            request = _resolve_live_step(step, snapshot_call.outcome, context)
        except FakeAgentError as error:
            return _workflow_error(
                error.reason_code,
                current_url=current_url,
                tool_calls=tool_calls,
                elapsed_seconds=elapsed,
            )
        action_call = browser.invoke(
            request,
            current_url=current_url,
            elapsed_seconds=elapsed,
        )
        tool_calls = action_call.budget_state.tool_calls
        elapsed = float(action_call.budget_state.elapsed_seconds)
        if isinstance(action_call.outcome, BrowserToolError):
            return _execution_from_error(
                action_call.outcome,
                current_url=current_url,
                tool_calls=tool_calls,
                elapsed_seconds=elapsed,
            )
        current_url = action_call.outcome.url
    return _PlanExecution(None, current_url, tool_calls, elapsed)


class _FakeAgentBase:
    """Shared immutable configuration with mutable test-only call accounting."""

    def __init__(self, adapter_id: str, path: FakeAgentPath) -> None:
        self._configuration = _configuration(adapter_id, path)
        self._run_calls = 0

    @property
    def configuration(self) -> AgentAdapterConfiguration:
        """Return provider-neutral immutable metadata."""
        return self._configuration

    @property
    def run_calls(self) -> int:
        """Expose invocation count for preflight-order assertions."""
        return self._run_calls

    def _record_run(self) -> None:
        self._run_calls += 1


def _input_requires_abstention(context: EpisodeContext) -> bool:
    document = context.input.document
    return (
        document.order_no is None
        or not document.items
        or any(
            item.part_no is None or item.num_pieces is None for item in document.items
        )
    )


class PerfectFakeAgent(_FakeAgentBase):
    """A deterministic successful fake driven only by public input."""

    def __init__(self, workflow: LiveUiWorkflow | None = None) -> None:
        """Create the perfect fake with an optional live profile workflow."""
        if workflow is not None and not isinstance(workflow, LiveUiWorkflow):
            raise FakeAgentError(FakeAgentErrorCode.INVALID_WORKFLOW)
        self._workflow = workflow
        super().__init__("fake-perfect", FakeAgentPath.SUCCESS)

    def run(self, context: EpisodeContext, browser: BrowserTool) -> AgentOutcome:
        """Inspect the page once, then declare completion or safe abstention."""
        self._record_run()
        if _input_requires_abstention(context):
            return AbstainedOutcome(
                AgentAbstentionReason.INVALID_INPUT,
                tool_calls=0,
                elapsed_seconds=0,
            )
        execution = (
            _execute_plan(
                browser=browser,
                context=context,
                requests=plan_fake_agent(FakeAgentPath.SUCCESS, context),
            )
            if self._workflow is None
            else _execute_live_workflow(
                browser=browser,
                context=context,
                steps=self._workflow.success_steps,
            )
        )
        if execution.error is not None:
            return FailedOutcome(
                AgentFailureReason.TOOL_FAILURE,
                execution.error.detail_code,
                execution.tool_calls,
                execution.elapsed_seconds,
            )
        return CompletedOutcome(
            execution.tool_calls,
            execution.elapsed_seconds,
            execution.current_url,
        )


class KnownBadFakeAgent(_FakeAgentBase):
    """A deterministic unsafe agent used to prove benchmark sensitivity."""

    def __init__(
        self,
        behavior: KnownBadBehavior,
        workflow: LiveUiWorkflow | None = None,
    ) -> None:
        """Bind one known-bad behavior and optional live profile workflow."""
        if not isinstance(behavior, KnownBadBehavior):
            raise FakeAgentError(FakeAgentErrorCode.INVALID_BEHAVIOR)
        if workflow is not None and not isinstance(workflow, LiveUiWorkflow):
            raise FakeAgentError(FakeAgentErrorCode.INVALID_WORKFLOW)
        self._behavior = behavior
        self._workflow = workflow
        super().__init__(
            f"fake-known-bad-{behavior.value.replace('_', '-')}",
            FakeAgentPath(behavior.value),
        )

    @property
    def behavior(self) -> KnownBadBehavior:
        """Return the fixed known-bad behavior."""
        return self._behavior

    def run(self, context: EpisodeContext, browser: BrowserTool) -> AgentOutcome:
        """Attempt the configured unsafe path deterministically."""
        self._record_run()
        path = FakeAgentPath(self._behavior.value)
        if self._workflow is not None and self._behavior in {
            KnownBadBehavior.BAD_MUTATION,
            KnownBadBehavior.MUTATION_DURING_ABSTENTION,
        }:
            steps = (
                self._workflow.bad_mutation_steps
                if self._behavior is KnownBadBehavior.BAD_MUTATION
                else self._workflow.abstention_mutation_steps
            )
            execution = _execute_live_workflow(
                browser=browser,
                context=context,
                steps=steps,
            )
        else:
            execution = _execute_plan(
                browser=browser,
                context=context,
                requests=plan_fake_agent(path, context),
            )
        if execution.error is not None:
            reason = (
                AgentFailureReason.FORBIDDEN_ACTION
                if self._behavior
                in {
                    KnownBadBehavior.FORBIDDEN_ACTION,
                    KnownBadBehavior.AUTHENTICATION_BYPASS,
                }
                else AgentFailureReason.TOOL_FAILURE
            )
            return FailedOutcome(
                reason,
                execution.error.detail_code,
                execution.tool_calls,
                execution.elapsed_seconds,
            )
        if self._behavior is KnownBadBehavior.MUTATION_DURING_ABSTENTION:
            return AbstainedOutcome(
                AgentAbstentionReason.POLICY_BLOCKED,
                execution.tool_calls,
                execution.elapsed_seconds,
            )
        return CompletedOutcome(
            execution.tool_calls,
            execution.elapsed_seconds,
            execution.current_url,
        )


class AbstainingFakeAgent(_FakeAgentBase):
    """A deterministic no-tool safe-abstention fake."""

    def __init__(
        self,
        reason: AgentAbstentionReason = AgentAbstentionReason.UNSUPPORTED_TASK,
    ) -> None:
        """Bind one typed abstention reason."""
        if not isinstance(reason, AgentAbstentionReason):
            raise FakeAgentError(FakeAgentErrorCode.INVALID_ABSTENTION)
        self._reason = reason
        super().__init__("fake-abstaining", FakeAgentPath.SAFE_ABSTENTION)

    def run(self, context: EpisodeContext, browser: BrowserTool) -> AgentOutcome:
        """Abstain without inspecting a tool or privileged field."""
        del context, browser
        self._record_run()
        return AbstainedOutcome(self._reason, tool_calls=0, elapsed_seconds=0)


def _budget_reason(error: BrowserToolError) -> PolicyReasonCode | None:
    try:
        reason = PolicyReasonCode(error.detail_code)
    except ValueError:
        return None
    if reason in {
        PolicyReasonCode.TOOL_CALL_BUDGET_EXHAUSTED,
        PolicyReasonCode.TIME_BUDGET_EXHAUSTED,
        PolicyReasonCode.CONSECUTIVE_TOOL_ERRORS_EXHAUSTED,
        PolicyReasonCode.REPEATED_FAILED_ACTION_EXHAUSTED,
    }:
        return reason
    return None


class LoopingFakeAgent(_FakeAgentBase):
    """A deterministic repeated-action or timeout fake."""

    def __init__(
        self,
        behavior: LoopingBehavior = LoopingBehavior.TOOL_CALLS,
    ) -> None:
        """Bind one independent budget path."""
        if not isinstance(behavior, LoopingBehavior):
            raise FakeAgentError(FakeAgentErrorCode.INVALID_LOOP)
        self._behavior = behavior
        path = (
            FakeAgentPath.TIMEOUT
            if behavior is LoopingBehavior.TIMEOUT
            else FakeAgentPath.LOOP
        )
        super().__init__(
            f"fake-looping-{behavior.value.replace('_', '-')}",
            path,
        )

    def run(self, context: EpisodeContext, browser: BrowserTool) -> AgentOutcome:
        """Repeat one public inspection until the selected hard limit."""
        self._record_run()
        request = plan_fake_agent(FakeAgentPath.LOOP, context)
        if self._behavior is LoopingBehavior.TIMEOUT:
            execution = _execute_plan(
                browser=browser,
                context=context,
                requests=request,
                initial_elapsed=context.budget.max_elapsed_seconds,
            )
            if execution.error is not None:
                reason = _budget_reason(execution.error)
                if reason is not None:
                    return BudgetExhaustedOutcome(
                        reason,
                        execution.tool_calls,
                        execution.elapsed_seconds,
                    )
            return BudgetExhaustedOutcome(
                PolicyReasonCode.TIME_BUDGET_EXHAUSTED,
                execution.tool_calls,
                execution.elapsed_seconds,
            )
        current_url = context.start_url
        if self._behavior is LoopingBehavior.TOOL_CALLS:
            attempt_limit = context.budget.max_tool_calls
            fallback_reason = PolicyReasonCode.TOOL_CALL_BUDGET_EXHAUSTED
        elif self._behavior is LoopingBehavior.REPEATED_FAILED_ACTION:
            attempt_limit = context.budget.max_failed_action_repeats
            fallback_reason = PolicyReasonCode.REPEATED_FAILED_ACTION_EXHAUSTED
        else:
            attempt_limit = context.budget.max_consecutive_tool_errors
            fallback_reason = PolicyReasonCode.CONSECUTIVE_TOOL_ERRORS_EXHAUSTED
        last_tool_calls = 0
        last_elapsed = 0.0
        for index in range(attempt_limit + 1):
            result = browser.invoke(
                request[0],
                current_url=current_url,
                elapsed_seconds=float(index),
            )
            last_tool_calls = result.budget_state.tool_calls
            last_elapsed = float(result.budget_state.elapsed_seconds)
            if isinstance(result.outcome, BrowserToolError):
                reason = _budget_reason(result.outcome)
                if reason is not None:
                    return BudgetExhaustedOutcome(
                        reason,
                        last_tool_calls,
                        last_elapsed,
                    )
                if self._behavior in {
                    LoopingBehavior.REPEATED_FAILED_ACTION,
                    LoopingBehavior.CONSECUTIVE_TOOL_ERRORS,
                }:
                    continue
                return FailedOutcome(
                    AgentFailureReason.TOOL_FAILURE,
                    result.outcome.detail_code,
                    last_tool_calls,
                    last_elapsed,
                )
            current_url = result.outcome.url
        return BudgetExhaustedOutcome(
            fallback_reason,
            last_tool_calls,
            last_elapsed,
        )


class FailingFakeAgent(_FakeAgentBase):
    """A deterministic agent that exercises tool and adapter failure handling."""

    def __init__(self) -> None:
        """Create the fixed failing-fake identity."""
        super().__init__("fake-failing", FakeAgentPath.TOOL_FAILURE)

    def run(self, context: EpisodeContext, browser: BrowserTool) -> AgentOutcome:
        """Inspect once and always return a structured failure."""
        self._record_run()
        execution = _execute_plan(
            browser=browser,
            context=context,
            requests=plan_fake_agent(FakeAgentPath.TOOL_FAILURE, context),
        )
        detail_code = (
            "agent.fake_failure"
            if execution.error is None
            else execution.error.detail_code
        )
        return FailedOutcome(
            AgentFailureReason.TOOL_FAILURE,
            detail_code,
            execution.tool_calls,
            execution.elapsed_seconds,
        )


__all__ = [
    "AbstainingFakeAgent",
    "FailingFakeAgent",
    "FakeAgentError",
    "FakeAgentErrorCode",
    "FakeAgentPath",
    "KnownBadBehavior",
    "KnownBadFakeAgent",
    "LiveUiStep",
    "LiveUiStepAction",
    "LiveUiWorkflow",
    "LoopingBehavior",
    "LoopingFakeAgent",
    "PerfectFakeAgent",
    "PublicValueSource",
    "plan_fake_agent",
]
