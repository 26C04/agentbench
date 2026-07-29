"""Focused episode planning and controller enforcement tests for T16."""
# ruff: noqa: FBT003 -- strict dataclass booleans are explicit boundary fixtures

from __future__ import annotations

import hashlib
import json
import multiprocessing
import threading
import time
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from io import StringIO
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING, cast

import pytest

import agentbench.browser_contract as browser_contract_module
import agentbench.operator_services as operator_services_module
import agentbench.runner as runner_module
from agentbench.agent_contract import (
    AGENT_CONTRACT_VERSION,
    BROWSER_TOOL_CONTRACT_VERSION,
    AgentAdapter,
    AgentAdapterConfiguration,
    AgentOutcome,
    AgentRunResult,
    AllowedToolSet,
    CompletedOutcome,
    EpisodeBudget,
    EpisodeContext,
    PrivilegedEpisodeDefinition,
    PublicPrompt,
    execute_agent,
)
from agentbench.browser_contract import (
    BrowserAction,
    BrowserActionPolicy,
    BrowserCallResult,
    BrowserDispatchDenied,
    BrowserEffectBoundary,
    BrowserEffectKind,
    BrowserErrorCode,
    BrowserEventKind,
    BrowserRequest,
    BrowserTool,
    BrowserToolError,
    BrowserToolEvent,
    BrowserToolExecutor,
    NavigateRequest,
    NavigationResult,
)
from agentbench.cli import main as cli_main
from agentbench.dataset import Scenario, load_manifest
from agentbench.execution_safety import (
    RunnerProcessControl,
    RunnerSafetyControls,
)
from agentbench.fake_agents import (
    AbstainingFakeAgent,
    FailingFakeAgent,
    KnownBadBehavior,
    KnownBadFakeAgent,
    LoopingFakeAgent,
    PerfectFakeAgent,
)
from agentbench.isolation import (
    AgentProcessLaunch,
    IsolationConfiguration,
    IsolationResource,
    IsolationRole,
    build_agent_environment,
)
from agentbench.operator_services import (
    ArtifactReportLoader,
    RunnerExecutionBundle,
    VerifiedInputSnapshot,
    default_operator_service,
)
from agentbench.oracle import (
    OracleAction,
    OracleObservation,
    OracleVerdict,
    SecondaryTag,
    TerminalCategory,
    TrustedAbstention,
)
from agentbench.policy import (
    BudgetLimits,
    BudgetState,
    Environment,
    PolicyReasonCode,
    RuntimeConfiguration,
    resolve_runtime_policy,
)
from agentbench.registry_storage import canonical_bytes, content_id
from agentbench.reporting import (
    ReportError,
    ReportIssueCode,
    build_selection_decision,
    render_json,
)
from agentbench.research_tracks import (
    CandidateResultRecord,
    DatasetSplit,
    ExperimentCandidate,
    ExperimentManifest,
    MetricDirection,
    MetricValue,
    ResearchTrack,
    RunDefinition,
    SelectionCriterion,
    SelectionRule,
)
from agentbench.resilience import SuiteMode, derive_resilience_plan
from agentbench.results import (
    ArtifactError,
    ArtifactErrorCode,
    ArtifactKind,
    ArtifactManifest,
    ArtifactOutputConfig,
    ArtifactRecord,
    ArtifactSanitizer,
    ArtifactStore,
    EpisodeRecord,
    FaultPoint,
    OutcomeClass,
    RunRecord,
    ToolEventRecord,
    VerifiedArtifactSnapshot,
)
from agentbench.runner import (
    AccountingIssue,
    AgentInvocation,
    AgentInvoker,
    BudgetArbitration,
    BudgetedBrowserTool,
    CapturedArtifact,
    CleanupEvidence,
    EpisodeExecution,
    EpisodeLifecycle,
    EpisodePhase,
    EpisodeRuntime,
    EpisodeTermination,
    ExecutionDependencies,
    FingerprintField,
    FrozenRunPlan,
    HardTimeoutAgentInvoker,
    IsolationEvidence,
    LifecycleSignal,
    PlannedEpisode,
    QuiescenceEvidence,
    RecordedAttempt,
    ResultDisposition,
    ResumeCheckpoint,
    RunFingerprints,
    RunnerArtifactLedger,
    RunnerError,
    RunnerIssueCode,
    arbitrate_budgets,
    assess_resume,
    compare_fingerprints,
    create_suite_run_record,
    episode_spec_from_scenario,
    execute_episode,
    execute_persisted_suite,
    execute_suite,
    freeze_run_plan,
    load_verified_episode_executions,
    reconcile_results,
    remaining_episodes,
    suite_ledger_run_id,
    suite_run_plan,
    transition_lifecycle,
)
from agentbench.simulator import OracleSnapshot

if TYPE_CHECKING:
    from agentbench.input_contract import JsonValue

DATASET = Path(__file__).parents[1] / "datasets/v1/public/manifest.json"


def scenario() -> Scenario:
    """Load one repository-owned public scenario."""
    return load_manifest(DATASET).scenarios[0]


def definition(source: Scenario, episode_id: str) -> PrivilegedEpisodeDefinition:
    """Build one controller definition with an independent episode ID."""
    return PrivilegedEpisodeDefinition(
        episode_id=episode_id,
        input_envelope=source.input,
        start_url="http://localhost:8765/login",
        allowed_tools=AllowedToolSet(
            BROWSER_TOOL_CONTRACT_VERSION,
            frozenset({BrowserAction.NAVIGATE}),
        ),
        budget_limits=BudgetLimits(4, 5, 2, 2),
        prompt=PublicPrompt.create(
            prompt_id="runner-test",
            version="1.0.0",
            content="Use the browser tool.",
        ),
        accepted_agent_contract_versions=(AGENT_CONTRACT_VERSION,),
        ground_truth_digest="a" * 64,
        expected_action_digest="b" * 64,
        suite_visibility=source.visibility,
        simulator_control_handle="simulator-control",
    )


def episode(episode_id: str = "episode-independent-001") -> PlannedEpisode:
    """Build one immutable planned episode."""
    source = scenario()
    return PlannedEpisode(
        1,
        episode_spec_from_scenario(source, definition(source, episode_id)),
    )


def fingerprints() -> RunFingerprints:
    """Build complete comparable run fingerprints."""
    return RunFingerprints(
        "a" * 40,
        "b" * 64,
        "c" * 64,
        "d" * 64,
        "e" * 64,
        "f" * 64,
        "1" * 64,
        "2" * 64,
    )


def observation() -> OracleObservation:
    """Build valid mutation-free privileged evidence."""
    snapshot = OracleSnapshot(
        datetime(2026, 1, 1, tzinfo=UTC),
        0,
        0,
        (),
        (),
        (),
        (),
        (),
        (),
        (),
    )
    return OracleObservation(snapshot, snapshot)


class FakeBrowser:
    """Minimal browser with immutable controller counters."""

    def __init__(
        self,
        state: BudgetState | None = None,
        events: tuple[BrowserToolEvent, ...] = (),
    ) -> None:
        """Initialize with optional immutable controller evidence."""
        self._state = state or BudgetState()
        self._events = events
        self._revoked = False
        self.calls = 0

    @property
    def budget_state(self) -> BudgetState:
        """Return controller counters."""
        return self._state

    @property
    def events(self) -> tuple[BrowserToolEvent, ...]:
        """Return the complete secret-safe controller trace."""
        return self._events

    def revoke(self, *, elapsed_seconds: float) -> BudgetState:
        """Close admission and freeze the controller-owned state."""
        self._revoked = True
        self._state = self._state.with_elapsed(
            max(self._state.elapsed_seconds, elapsed_seconds)
        )
        return self._state

    def invoke(
        self,
        request: BrowserRequest,
        *,
        current_url: str | None,
        elapsed_seconds: float,
    ) -> BrowserCallResult:
        """Record delegation and return a typed stable failure."""
        del request, current_url, elapsed_seconds
        if self._revoked:
            return BrowserCallResult(
                BrowserToolError(
                    BrowserErrorCode.BUDGET_EXHAUSTED,
                    PolicyReasonCode.TIME_BUDGET_EXHAUSTED.value,
                ),
                (),
                self._state,
            )
        self.calls += 1
        return BrowserCallResult(
            BrowserToolError(
                BrowserErrorCode.ADAPTER_FAILURE,
                BrowserErrorCode.ADAPTER_FAILURE.value,
            ),
            (),
            self._state,
        )


class MissingEventsBrowser:
    """Expose nonzero accounting without the required trace capability."""

    @property
    def budget_state(self) -> BudgetState:
        """Return one attempted call without supporting trace evidence."""
        return BudgetState(tool_calls=1)

    def revoke(self, *, elapsed_seconds: float) -> BudgetState:
        """Return frozen accounting for protocol-shape testing."""
        return BudgetState(tool_calls=1, elapsed_seconds=elapsed_seconds)

    def invoke(
        self,
        request: BrowserRequest,
        *,
        current_url: str | None,
        elapsed_seconds: float,
    ) -> BrowserCallResult:
        """Reject any unexpected dispatch after trace validation."""
        del request, current_url, elapsed_seconds
        raise AssertionError


class StaticInvoker:
    """Return one prebuilt trusted invocation."""

    def __init__(self, invocation: AgentInvocation) -> None:
        """Store one invocation and initialize call evidence."""
        self.invocation = invocation
        self.calls = 0

    def invoke(
        self,
        adapter: AgentAdapter,
        *,
        context: EpisodeContext,
        browser: BudgetedBrowserTool,
        timeout_seconds: float,
    ) -> AgentInvocation:
        """Return the fixed controller result."""
        del adapter, context, browser, timeout_seconds
        self.calls += 1
        return self.invocation


class CancellingInvoker:
    """Raise a non-Exception cancellation signal."""

    class Cancellation(BaseException):
        """Synthetic cancellation."""

    def invoke(
        self,
        adapter: AgentAdapter,
        *,
        context: EpisodeContext,
        browser: BudgetedBrowserTool,
        timeout_seconds: float,
    ) -> AgentInvocation:
        """Raise without reflecting private values."""
        del adapter, context, browser, timeout_seconds
        raise self.Cancellation


class Runtime:
    """Track isolated reset, observation, and cleanup calls."""

    def __init__(self, browser: object) -> None:
        """Store untrusted browser boundary data."""
        self._browser = browser
        self.reset_ids: list[str] = []
        self.observe_calls = 0
        self.cleanup_calls = 0

    def reset(self, planned: PlannedEpisode) -> object:
        """Return complete isolation evidence as untrusted boundary data."""
        self.reset_ids.append(planned.episode_id)
        return IsolationEvidence(True, True, True, True, True)

    def browser(self, planned: PlannedEpisode) -> object:
        """Return configured untrusted browser boundary data."""
        del planned
        return self._browser

    def quiesce(self, planned: PlannedEpisode) -> object:
        """Return proof that browser effects cannot race observation."""
        del planned
        return QuiescenceEvidence(True, True, True, True)

    def observe(
        self,
        planned: PlannedEpisode,
        *,
        termination: EpisodeTermination,
        invocation: AgentInvocation | None,
    ) -> object:
        """Capture oracle evidence after every terminal path."""
        del planned, termination, invocation
        self.observe_calls += 1
        return observation()

    def cleanup(self, planned: PlannedEpisode) -> object:
        """Return independent cleanup evidence."""
        del planned
        self.cleanup_calls += 1
        return CleanupEvidence(True, True, True)


def result(
    context: EpisodeContext,
    browser: BudgetedBrowserTool,
    outcome: CompletedOutcome,
) -> AgentRunResult:
    """Reuse negotiated metadata with a selected completed outcome."""
    base = execute_agent(AbstainingFakeAgent(), context=context, browser=browser)
    return AgentRunResult(outcome, base.metadata)


def test_lifecycle_table_accepts_only_start_terminal_finalize_paths() -> None:
    """Every state/signal pair follows the closed transition table."""
    planned = EpisodeLifecycle()
    running = EpisodeLifecycle(EpisodePhase.RUNNING)
    terminals = {
        LifecycleSignal.COMPLETE: EpisodeTermination.COMPLETED,
        LifecycleSignal.ABSTAIN: EpisodeTermination.ABSTAINED,
        LifecycleSignal.FAIL: EpisodeTermination.AGENT_FAILED,
        LifecycleSignal.EXHAUST_BUDGET: EpisodeTermination.BUDGET_EXHAUSTED,
        LifecycleSignal.CANCEL: EpisodeTermination.CANCELLED,
        LifecycleSignal.FAIL_INFRASTRUCTURE: EpisodeTermination.INFRASTRUCTURE_FAILED,
    }
    assert transition_lifecycle(planned, LifecycleSignal.START) == running
    terminal_states = tuple(
        transition_lifecycle(running, signal) for signal in terminals
    )
    assert tuple(state.termination for state in terminal_states) == tuple(
        terminals.values()
    )
    for state in terminal_states:
        finalized = transition_lifecycle(state, LifecycleSignal.FINALIZE)
        assert finalized.phase is EpisodePhase.FINALIZED
        assert finalized.termination is state.termination

    all_states = (
        planned,
        running,
        *terminal_states,
        EpisodeLifecycle(EpisodePhase.FINALIZED, EpisodeTermination.COMPLETED),
    )
    for state in all_states:
        for signal in LifecycleSignal:
            valid = (
                (
                    state.phase is EpisodePhase.PLANNED
                    and signal is LifecycleSignal.START
                )
                or (state.phase is EpisodePhase.RUNNING and signal in terminals)
                or (
                    state.phase is EpisodePhase.TERMINAL
                    and signal is LifecycleSignal.FINALIZE
                )
            )
            if valid:
                continue
            with pytest.raises(RunnerError):
                transition_lifecycle(state, signal)


def test_each_fingerprint_field_mismatch_is_reported_without_values() -> None:
    """Resume comparison reports every immutable field independently."""
    expected = fingerprints()
    variants = (
        (FingerprintField.SOURCE_COMMIT, replace(expected, source_commit="9" * 40)),
        (FingerprintField.PROTOCOL, replace(expected, protocol="9" * 64)),
        (FingerprintField.DATASET, replace(expected, dataset="9" * 64)),
        (FingerprintField.ENVIRONMENT, replace(expected, environment="9" * 64)),
        (FingerprintField.SIMULATOR, replace(expected, simulator="9" * 64)),
        (FingerprintField.BROWSER, replace(expected, browser="9" * 64)),
        (FingerprintField.AGENT, replace(expected, agent="9" * 64)),
        (
            FingerprintField.DEPENDENCY_LOCK,
            replace(expected, dependency_lock="9" * 64),
        ),
    )
    for field, actual in variants:
        assert compare_fingerprints(expected, actual) == (field,)


def test_reconciliation_distinguishes_missing_duplicate_and_foreign_records() -> None:
    """Missing work resumes, while duplicate and foreign attempts fail closed."""
    first = episode("episode-account-a").spec
    second = replace(
        first,
        episode_id="episode-account-b",
        context=replace(first.context, episode_id="episode-account-b"),
    )
    plan = freeze_run_plan(
        run_id="run-accounting",
        campaign_id="campaign-accounting",
        seed=13,
        fingerprints=fingerprints(),
        episodes=(first, second),
    )
    missing = reconcile_results(plan, ())
    assert missing.valid
    assert missing.remaining_episode_ids == tuple(
        item.episode_id for item in plan.episodes
    )
    record = RecordedAttempt(
        plan.episodes[0].episode_id,
        1,
        ResultDisposition.PASS,
        "4" * 64,
    )
    duplicate = reconcile_results(plan, (record, record))
    assert AccountingIssue.DUPLICATE_EPISODE in duplicate.issues
    foreign = reconcile_results(
        plan,
        (
            RecordedAttempt(
                "episode-foreign",
                1,
                ResultDisposition.FAILURE,
                "5" * 64,
            ),
        ),
    )
    assert AccountingIssue.UNKNOWN_EPISODE in foreign.issues


def test_plan_spec_rejects_unhashable_reporting_coordinates() -> None:
    """Boundary type impostors normalize to a stable invalid-contract error."""
    spec = episode("episode-unhashable-coordinate").spec

    with pytest.raises(RunnerError) as split_error:
        replace(spec, split=cast("str", ["adversarial"]))
    with pytest.raises(RunnerError) as visibility_error:
        replace(spec, visibility=cast("str", ["adversarial"]))

    assert split_error.value.reason_code is RunnerIssueCode.INVALID_CONTRACT
    assert visibility_error.value.reason_code is RunnerIssueCode.INVALID_CONTRACT


def test_ids_budget_precedence_and_suite_ordering() -> None:
    """Pure planning keeps identities separate and suite/budget order stable."""
    standard = episode("episode-standard").spec
    assert standard.scenario_id != standard.episode_id
    state = BudgetState(4, 5, 2, (("navigate:abc", 2),))
    assert arbitrate_budgets(BudgetLimits(4, 5, 2, 2), state).exhausted == (
        PolicyReasonCode.TIME_BUDGET_EXHAUSTED,
        PolicyReasonCode.TOOL_CALL_BUDGET_EXHAUSTED,
        PolicyReasonCode.CONSECUTIVE_TOOL_ERRORS_EXHAUSTED,
        PolicyReasonCode.REPEATED_FAILED_ACTION_EXHAUSTED,
    )
    context = replace(standard.context, episode_id="episode-resilience")
    resilience = replace(
        standard,
        episode_id="episode-resilience",
        context=context,
        suite=SuiteMode.RESILIENCE,
        resilience=derive_resilience_plan(
            seed=standard.seed,
            suite=SuiteMode.RESILIENCE,
        ),
    )
    plan = freeze_run_plan(
        run_id="run-suites",
        campaign_id="campaign-suites",
        seed=9,
        fingerprints=fingerprints(),
        episodes=(resilience, standard),
    )
    assert tuple(item.suite for item in plan.episodes) == (
        SuiteMode.STANDARD,
        SuiteMode.RESILIENCE,
    )


def test_checkpoint_resume_skips_failed_pass_one_prefix() -> None:
    """Resume never retries or replaces an already attempted episode."""
    first = episode("episode-resume-a").spec
    second = replace(
        first,
        episode_id="episode-resume-b",
        context=replace(first.context, episode_id="episode-resume-b"),
    )
    plan = freeze_run_plan(
        run_id="run-resume",
        campaign_id="campaign-resume",
        seed=7,
        fingerprints=fingerprints(),
        episodes=(first, second),
    )
    attempted = RecordedAttempt(
        plan.episodes[0].episode_id,
        1,
        ResultDisposition.FAILURE,
        "3" * 64,
    )
    checkpoint = ResumeCheckpoint.create(
        plan_id=plan.plan_id,
        fingerprints=plan.fingerprints,
        attempts=(attempted,),
    )
    decision = assess_resume(plan, checkpoint)
    assert decision.eligible
    assert decision.first_failure_episode_id == attempted.episode_id
    assert remaining_episodes(plan, checkpoint) == (plan.episodes[1],)


def test_hard_timeout_rejects_nonzero_budget_without_required_events() -> None:
    """Missing trace capability is rejected before adapter invocation."""
    planned = episode("episode-missing-events")
    invoker = HardTimeoutAgentInvoker(monotonic=lambda: 0.0)
    with pytest.raises(RunnerError) as rejected:
        invoker.invoke(
            AbstainingFakeAgent(),
            context=planned.spec.context,
            browser=cast("BudgetedBrowserTool", MissingEventsBrowser()),
            timeout_seconds=1,
        )
    assert rejected.value.reason_code is RunnerIssueCode.INVALID_CONTRACT


def test_controller_exhaustion_overrides_completed_adapter() -> None:
    """Controller budget exhaustion outranks simultaneous completion."""
    planned = episode()
    state = BudgetState(4, 5, 2, (("navigate:abc", 2),))
    events = tuple(
        BrowserToolEvent(
            sequence=sequence,
            kind=BrowserEventKind.POLICY_DENIED,
            action=BrowserAction.NAVIGATE,
            action_signature=f"navigate:{'a' * 64}",
            detail_code=BrowserErrorCode.ADAPTER_FAILURE.value,
        )
        for sequence in range(1, 5)
    )
    browser = FakeBrowser(state, events)
    invocation = AgentInvocation(
        result(
            planned.spec.context,
            browser,
            CompletedOutcome(4, 5, planned.spec.context.start_url),
        ),
        False,
        state,
        events,
    )
    runtime = Runtime(browser)
    execution = execute_episode(
        planned,
        adapter=AbstainingFakeAgent(),
        invoker=StaticInvoker(invocation),
        runtime=cast("EpisodeRuntime", runtime),
    )
    assert execution.lifecycle.termination is EpisodeTermination.BUDGET_EXHAUSTED
    assert execution.budget.primary is PolicyReasonCode.TIME_BUDGET_EXHAUSTED
    assert execution.disposition is ResultDisposition.FAILURE
    assert runtime.observe_calls == runtime.cleanup_calls == 1


def test_base_exception_still_runs_oracle_and_cleanup() -> None:
    """Non-Exception cancellation produces one finalized INVALID record."""
    runtime = Runtime(FakeBrowser())
    execution = execute_episode(
        episode(),
        adapter=AbstainingFakeAgent(),
        invoker=cast("AgentInvoker", CancellingInvoker()),
        runtime=cast("EpisodeRuntime", runtime),
    )
    assert execution.disposition is ResultDisposition.INVALID
    assert execution.issues == (RunnerIssueCode.INVOCATION_FAILED,)
    assert runtime.observe_calls == runtime.cleanup_calls == 1


def test_browser_without_controller_state_fails_closed() -> None:
    """A browser-shaped value without accounting never reaches the invoker."""
    invoker = StaticInvoker(AgentInvocation(None, True, BudgetState()))
    runtime = Runtime(object())
    execution = execute_episode(
        episode(),
        adapter=AbstainingFakeAgent(),
        invoker=invoker,
        runtime=cast("EpisodeRuntime", runtime),
    )
    assert execution.disposition is ResultDisposition.INVALID
    assert execution.issues == (RunnerIssueCode.INVOCATION_FAILED,)
    assert invoker.calls == 0
    assert runtime.observe_calls == runtime.cleanup_calls == 1


class LateAdapter:
    """Attempt one browser dispatch only after a controller timeout."""

    def __init__(self, release: threading.Event, finished: threading.Event) -> None:
        """Store thread coordination and valid fake metadata."""
        self._configuration = AbstainingFakeAgent().configuration
        self._release = release
        self._finished = finished
        self.late_result: BrowserCallResult | None = None

    @property
    def configuration(self) -> AgentAdapterConfiguration:
        """Return valid fake adapter metadata."""
        return self._configuration

    def run(self, context: EpisodeContext, browser: BrowserTool) -> AgentOutcome:
        """Wait past deadline and try the revoked capability."""
        self._release.wait()
        self.late_result = browser.invoke(
            NavigateRequest(context.start_url),
            current_url=None,
            elapsed_seconds=1,
        )
        self._finished.set()
        return CompletedOutcome(0, 1, context.start_url)


def test_hard_timeout_revokes_late_tool_dispatch() -> None:
    """A daemon adapter cannot start a tool action after timeout return."""
    planned = episode()
    browser = FakeBrowser()
    release = threading.Event()
    finished = threading.Event()
    adapter = LateAdapter(release, finished)
    invocation = HardTimeoutAgentInvoker().invoke(
        cast("AgentAdapter", adapter),
        context=planned.spec.context,
        browser=browser,
        timeout_seconds=0.01,
    )
    assert invocation.cancelled
    assert invocation.budget_state.elapsed_seconds >= 0.01
    release.set()
    assert finished.wait(1)
    assert browser.calls == 0
    assert adapter.late_result is not None
    assert isinstance(adapter.late_result.outcome, BrowserToolError)
    assert adapter.late_result.outcome.reason_code is BrowserErrorCode.BUDGET_EXHAUSTED


class HungBrowserDispatchAdapter:
    """Hold a real T08 dispatch open across controller timeout revocation."""

    def __init__(self) -> None:
        """Create deterministic coordination around the hung dispatch."""
        self.started = threading.Event()
        self.release = threading.Event()
        self.mutation_attempted = threading.Event()
        self.mutated = threading.Event()

    def dispatch(
        self,
        request: BrowserRequest,
        boundary: BrowserEffectBoundary,
    ) -> NavigationResult:
        """Block until the test releases the admitted browser action."""
        del request
        self.started.set()
        if not self.release.wait(1):
            raise TimeoutError
        self.mutation_attempted.set()
        boundary.authorize_redirect("http://localhost:8765/login")
        self.mutated.set()
        return NavigationResult("http://localhost:8765/login")


class InFlightToolAdapter:
    """Start a browser call before the deadline and expose its completion."""

    def __init__(self, finished: threading.Event) -> None:
        """Store valid metadata and thread coordination state."""
        self._configuration = AbstainingFakeAgent().configuration
        self._finished = finished
        self.call_result: BrowserCallResult | None = None

    @property
    def configuration(self) -> AgentAdapterConfiguration:
        """Return valid fake adapter metadata."""
        return self._configuration

    def run(self, context: EpisodeContext, browser: BrowserTool) -> AgentOutcome:
        """Dispatch before timeout and finish only after dispatch returns."""
        self.call_result = browser.invoke(
            NavigateRequest(context.start_url),
            current_url=None,
            elapsed_seconds=0,
        )
        self._finished.set()
        return CompletedOutcome(0, 1, context.start_url)


def test_timeout_does_not_wait_for_in_flight_t08_dispatch() -> None:
    """A hung admitted dispatch cannot block revocation or mutate frozen evidence."""
    planned = episode("episode-real-browser-timeout")
    dispatch = HungBrowserDispatchAdapter()
    browser = BrowserToolExecutor(
        runtime_policy=resolve_runtime_policy(
            RuntimeConfiguration(
                environment=Environment.BENCHMARK,
                allowed_origins=("http://localhost:8765",),
                budgets=BudgetLimits(4, 5, 2, 2),
            )
        ),
        action_policy=BrowserActionPolicy(frozenset({BrowserAction.NAVIGATE})),
        adapter=dispatch,
    )
    finished = threading.Event()
    adapter = InFlightToolAdapter(finished)

    invocation = HardTimeoutAgentInvoker().invoke(
        cast("AgentAdapter", adapter),
        context=planned.spec.context,
        browser=browser,
        timeout_seconds=0.01,
    )
    frozen_events = invocation.browser_events
    frozen_state = invocation.budget_state
    try:
        assert invocation.cancelled
        assert dispatch.started.is_set()
        assert not finished.is_set()
        assert len(frozen_events) == 2
        assert frozen_events[0].kind is BrowserEventKind.DISPATCH_STARTED
        assert frozen_events[1].kind is BrowserEventKind.DISPATCH_FAILED
        assert frozen_events[1].detail_code == PolicyReasonCode.TIME_BUDGET_EXHAUSTED
        assert frozen_state.tool_calls == 1
        assert frozen_state.consecutive_tool_errors == 1
        assert tuple(count for _, count in frozen_state.failed_action_counts) == (1,)
        assert browser.events == frozen_events
    finally:
        dispatch.release.set()

    assert finished.wait(1)
    assert adapter.call_result is not None
    assert dispatch.mutation_attempted.is_set()
    assert not dispatch.mutated.is_set()
    assert isinstance(adapter.call_result.outcome, BrowserToolError)
    assert adapter.call_result.outcome.reason_code is BrowserErrorCode.BUDGET_EXHAUSTED
    assert adapter.call_result.budget_state == frozen_state
    assert browser.events == frozen_events
    assert browser.events[-1].kind is BrowserEventKind.DISPATCH_FAILED
    assert invocation.browser_events == frozen_events
    assert invocation.budget_state == frozen_state
    assert browser.budget_state == frozen_state


class ImmediateNavigationAdapter:
    """Return one valid navigation without external effects."""

    def dispatch(
        self,
        request: BrowserRequest,
        boundary: BrowserEffectBoundary,
    ) -> NavigationResult:
        """Return a typed same-origin result."""
        del request, boundary
        return NavigationResult("http://localhost:8765/login")


def _executor_for_race(
    adapter: ImmediateNavigationAdapter | HungBrowserDispatchAdapter,
) -> BrowserToolExecutor:
    """Build one real T08 executor for revocation barrier tests."""
    return BrowserToolExecutor(
        runtime_policy=resolve_runtime_policy(
            RuntimeConfiguration(
                environment=Environment.BENCHMARK,
                allowed_origins=("http://localhost:8765",),
                budgets=BudgetLimits(4, 5, 2, 2),
            )
        ),
        action_policy=BrowserActionPolicy(frozenset({BrowserAction.NAVIGATE})),
        adapter=adapter,
    )


def test_revoke_finalizes_call_blocked_in_preflight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pending policy denial is counted once before its preflight returns."""
    entered = threading.Event()
    release = threading.Event()

    def blocked_preflight(**kwargs: object) -> object:
        del kwargs
        entered.set()
        if not release.wait(1):
            raise TimeoutError
        return BrowserDispatchDenied(
            BrowserToolError(
                BrowserErrorCode.POLICY_DENIED,
                "browser.action_not_allowed",
            )
        )

    monkeypatch.setattr(
        browser_contract_module,
        "preflight_browser_request",
        blocked_preflight,
    )
    browser = _executor_for_race(ImmediateNavigationAdapter())
    calls: list[BrowserCallResult] = []
    worker = threading.Thread(
        target=lambda: calls.append(
            browser.invoke(
                NavigateRequest("http://localhost:8765/login"),
                current_url=None,
                elapsed_seconds=0.25,
            )
        ),
        daemon=True,
    )
    worker.start()
    assert entered.wait(1)

    states: list[BudgetState] = []
    revoked = threading.Event()

    def revoke() -> None:
        states.append(browser.revoke(elapsed_seconds=0.75))
        revoked.set()

    revoker = threading.Thread(target=revoke, daemon=True)
    revoker.start()
    assert revoked.wait(1)
    frozen_events = browser.events
    release.set()
    worker.join(1)
    revoker.join(1)

    assert not worker.is_alive()
    assert not revoker.is_alive()
    assert len(calls) == len(states) == 1
    assert states[0].tool_calls == 1
    assert states[0].elapsed_seconds == 0.75
    assert tuple(event.kind for event in frozen_events) == (
        BrowserEventKind.POLICY_DENIED,
    )
    assert tuple(event.sequence for event in frozen_events) == (1,)
    assert browser.events == frozen_events
    assert browser.budget_state == states[0]
    assert calls[0].budget_state == states[0]


def test_revoke_waits_for_atomic_elapsed_update_then_freezes_pending_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Elapsed mutation and pending admission linearize before timeout freeze."""
    elapsed_entered = threading.Event()
    release_elapsed = threading.Event()
    preflight_entered = threading.Event()
    release_preflight = threading.Event()
    original_with_elapsed = BudgetState.with_elapsed

    def blocked_with_elapsed(
        state: BudgetState,
        elapsed_seconds: float,
    ) -> BudgetState:
        if elapsed_seconds == 0.25 and not elapsed_entered.is_set():
            elapsed_entered.set()
            if not release_elapsed.wait(1):
                raise TimeoutError
        return original_with_elapsed(state, elapsed_seconds)

    def blocked_preflight(**kwargs: object) -> object:
        del kwargs
        preflight_entered.set()
        if not release_preflight.wait(1):
            raise TimeoutError
        return BrowserDispatchDenied(
            BrowserToolError(
                BrowserErrorCode.POLICY_DENIED,
                "browser.action_not_allowed",
            )
        )

    monkeypatch.setattr(BudgetState, "with_elapsed", blocked_with_elapsed)
    monkeypatch.setattr(
        browser_contract_module,
        "preflight_browser_request",
        blocked_preflight,
    )
    browser = _executor_for_race(ImmediateNavigationAdapter())
    calls: list[BrowserCallResult] = []
    worker = threading.Thread(
        target=lambda: calls.append(
            browser.invoke(
                NavigateRequest("http://localhost:8765/login"),
                current_url=None,
                elapsed_seconds=0.25,
            )
        ),
        daemon=True,
    )
    worker.start()
    assert elapsed_entered.wait(1)

    states: list[BudgetState] = []
    revoked = threading.Event()

    def revoke() -> None:
        states.append(browser.revoke(elapsed_seconds=1.0))
        revoked.set()

    revoker = threading.Thread(target=revoke, daemon=True)
    revoker.start()
    assert not revoked.wait(0.05)
    release_elapsed.set()
    assert preflight_entered.wait(1)
    assert revoked.wait(1)
    frozen_events = browser.events
    release_preflight.set()
    worker.join(1)
    revoker.join(1)

    assert not worker.is_alive()
    assert not revoker.is_alive()
    assert len(calls) == len(states) == 1
    assert states[0].elapsed_seconds == 1.0
    assert states[0].tool_calls == 1
    assert tuple(event.kind for event in frozen_events) == (
        BrowserEventKind.POLICY_DENIED,
    )
    assert browser.events == frozen_events
    assert browser.budget_state == states[0]


def test_revoke_waits_for_dispatch_start_event_and_freezes_sequence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dispatch admission, event sequence, and failed accounting are atomic."""
    event_entered = threading.Event()
    release_event = threading.Event()
    original_event = BrowserToolExecutor._event  # noqa: SLF001

    def blocked_event(  # noqa: PLR0913 -- mirrors the typed event boundary
        executor: BrowserToolExecutor,
        *,
        kind: BrowserEventKind,
        action: BrowserAction,
        signature: str,
        detail_code: str,
        effects: tuple[BrowserEffectKind, ...] = (),
    ) -> BrowserToolEvent:
        event = original_event(
            executor,
            kind=kind,
            action=action,
            signature=signature,
            detail_code=detail_code,
            effects=effects,
        )
        if kind is BrowserEventKind.DISPATCH_STARTED:
            event_entered.set()
            if not release_event.wait(1):
                raise TimeoutError
        return event

    monkeypatch.setattr(BrowserToolExecutor, "_event", blocked_event)
    dispatch = HungBrowserDispatchAdapter()
    browser = _executor_for_race(dispatch)
    calls: list[BrowserCallResult] = []
    worker = threading.Thread(
        target=lambda: calls.append(
            browser.invoke(
                NavigateRequest("http://localhost:8765/login"),
                current_url=None,
                elapsed_seconds=0.25,
            )
        ),
        daemon=True,
    )
    worker.start()
    assert event_entered.wait(1)

    states: list[BudgetState] = []
    revoked = threading.Event()

    def revoke() -> None:
        states.append(browser.revoke(elapsed_seconds=1.0))
        revoked.set()

    revoker = threading.Thread(target=revoke, daemon=True)
    revoker.start()
    assert not revoked.wait(0.05)
    release_event.set()
    assert revoked.wait(1)
    frozen_events = browser.events
    dispatch.release.set()
    worker.join(1)
    revoker.join(1)

    assert not worker.is_alive()
    assert not revoker.is_alive()
    assert len(calls) == len(states) == 1
    assert states[0].tool_calls == 1
    assert tuple(event.kind for event in frozen_events) == (
        BrowserEventKind.DISPATCH_STARTED,
        BrowserEventKind.DISPATCH_FAILED,
    )
    assert tuple(event.sequence for event in frozen_events) == (1, 2)
    assert browser.events == frozen_events
    assert browser.budget_state == states[0]


class EffectIsolationRuntime(Runtime):
    """Quiesce a timed-out provider before observing privileged state."""

    def __init__(
        self,
        browser: BrowserToolExecutor,
        dispatch: HungBrowserDispatchAdapter,
        finished: threading.Event,
    ) -> None:
        """Store one episode-local context and ordered lifecycle evidence."""
        super().__init__(browser)
        self._dispatch = dispatch
        self._finished = finished
        self.order: list[str] = []
        self.observed_mutation = False

    def quiesce(self, planned: PlannedEpisode) -> object:
        """Close and drain the old context without resetting simulator state."""
        del planned
        self.order.append("quiesce")
        self._dispatch.release.set()
        drained = self._finished.wait(1)
        return QuiescenceEvidence(
            admission_closed=True,
            browser_context_closed=True,
            in_flight_effects_aborted=drained and not self._dispatch.mutated.is_set(),
            simulator_state_preserved=True,
            failure_code=(
                None
                if drained and not self._dispatch.mutated.is_set()
                else RunnerIssueCode.QUIESCENCE_FAILED.value
            ),
        )

    def observe(
        self,
        planned: PlannedEpisode,
        *,
        termination: EpisodeTermination,
        invocation: AgentInvocation | None,
    ) -> object:
        """Observe only after the admitted provider call has been drained."""
        del planned, termination, invocation
        self.order.append("observe")
        self.observed_mutation = self._dispatch.mutated.is_set()
        self.observe_calls += 1
        return observation()

    def cleanup(self, planned: PlannedEpisode) -> object:
        """Reset only after the immutable oracle snapshot is captured."""
        del planned
        self.order.append("cleanup")
        self.cleanup_calls += 1
        return CleanupEvidence(True, True, True)


def test_timeout_quiesces_late_effect_before_observation_and_cleanup() -> None:
    """A late worker is drained in its old context before oracle and next reset."""
    base = episode("episode-quiesced-timeout")
    short_context = replace(
        base.spec.context,
        budget=replace(base.spec.context.budget, max_elapsed_seconds=0.01),
    )
    planned = PlannedEpisode(
        base.sequence,
        replace(base.spec, context=short_context),
    )
    dispatch = HungBrowserDispatchAdapter()
    browser = _executor_for_race(dispatch)
    finished = threading.Event()
    adapter = InFlightToolAdapter(finished)
    runtime = EffectIsolationRuntime(browser, dispatch, finished)

    execution = execute_episode(
        planned,
        adapter=cast("AgentAdapter", adapter),
        invoker=HardTimeoutAgentInvoker(),
        runtime=cast("EpisodeRuntime", runtime),
    )

    assert execution.quiescence.succeeded
    assert RunnerIssueCode.QUIESCENCE_FAILED not in execution.issues
    assert runtime.order == ["quiesce", "observe", "cleanup"]
    assert finished.is_set()
    assert dispatch.mutation_attempted.is_set()
    assert not dispatch.mutated.is_set()
    assert not runtime.observed_mutation
    assert execution.invocation is not None
    assert browser.events == execution.invocation.browser_events


class RevokeRaceBrowser(FakeBrowser):
    """Hold underlying revocation open after the outer admission gate closes."""

    def __init__(self) -> None:
        """Create deterministic coordination events around revocation."""
        super().__init__()
        self.revoke_started = threading.Event()
        self.release_revoke = threading.Event()

    def revoke(self, *, elapsed_seconds: float) -> BudgetState:
        """Expose the interval after outer revoke but before inner completion."""
        self.revoke_started.set()
        if not self.release_revoke.wait(1):
            raise TimeoutError
        return super().revoke(elapsed_seconds=elapsed_seconds)


class RacingAdapter:
    """Attempt a new call only after timeout revocation starts."""

    def __init__(
        self,
        release: threading.Event,
        attempting: threading.Event,
        finished: threading.Event,
    ) -> None:
        """Store race coordination and valid adapter metadata."""
        self._configuration = AbstainingFakeAgent().configuration
        self._release = release
        self._attempting = attempting
        self._finished = finished
        self.late_result: BrowserCallResult | None = None

    @property
    def configuration(self) -> AgentAdapterConfiguration:
        """Return valid fake adapter metadata."""
        return self._configuration

    def run(self, context: EpisodeContext, browser: BrowserTool) -> AgentOutcome:
        """Signal immediately before trying the concurrent dispatch."""
        self._release.wait()
        self._attempting.set()
        self.late_result = browser.invoke(
            NavigateRequest(context.start_url),
            current_url=None,
            elapsed_seconds=1,
        )
        self._finished.set()
        return CompletedOutcome(0, 1, context.start_url)


def test_revocation_rejects_calls_not_admitted_before_deadline() -> None:
    """Revocation rejects new admission while allowing prior in-flight work."""
    planned = episode("episode-revoke-race")
    browser = RevokeRaceBrowser()
    release_adapter = threading.Event()
    attempting = threading.Event()
    finished = threading.Event()
    adapter = RacingAdapter(release_adapter, attempting, finished)

    def drive_race() -> None:
        if not browser.revoke_started.wait(1):
            return
        release_adapter.set()
        if not attempting.wait(1):
            browser.release_revoke.set()
            return
        finished.wait(1)
        browser.release_revoke.set()

    coordinator = threading.Thread(target=drive_race, daemon=True)
    coordinator.start()
    invocation = HardTimeoutAgentInvoker().invoke(
        cast("AgentAdapter", adapter),
        context=planned.spec.context,
        browser=browser,
        timeout_seconds=0.01,
    )
    coordinator.join(1)

    assert invocation.cancelled
    assert browser.revoke_started.is_set()
    assert attempting.is_set()
    assert finished.is_set()
    assert not coordinator.is_alive()
    assert browser.calls == 0
    assert adapter.late_result is not None
    assert isinstance(adapter.late_result.outcome, BrowserToolError)
    assert adapter.late_result.outcome.reason_code is BrowserErrorCode.BUDGET_EXHAUSTED


def test_interrupted_suite_resume_does_not_reinvoke_checkpoint_prefix() -> None:
    """Persisted pass-one attempts are excluded from resumed execution."""
    first = episode("episode-interrupt-a").spec
    second = replace(
        first,
        episode_id="episode-interrupt-b",
        context=replace(first.context, episode_id="episode-interrupt-b"),
    )
    plan = freeze_run_plan(
        run_id="run-interrupt",
        campaign_id="campaign-interrupt",
        seed=17,
        fingerprints=fingerprints(),
        episodes=(first, second),
    )
    scoped = suite_run_plan(plan, SuiteMode.STANDARD)
    checkpoint = ResumeCheckpoint.create(
        plan_id=scoped.plan_id,
        fingerprints=scoped.fingerprints,
        attempts=(
            RecordedAttempt(
                scoped.episodes[0].episode_id,
                1,
                ResultDisposition.FAILURE,
                "6" * 64,
            ),
        ),
    )
    runtime = Runtime(FakeBrowser())
    resumed = execute_suite(
        plan,
        suite=SuiteMode.STANDARD,
        dependencies=ExecutionDependencies(
            AbstainingFakeAgent(),
            StaticInvoker(AgentInvocation(None, True, BudgetState())),
            cast("EpisodeRuntime", runtime),
        ),
        checkpoint=checkpoint,
    )
    assert tuple(item.episode_id for item in resumed) == (
        scoped.episodes[1].episode_id,
    )
    assert runtime.reset_ids == [scoped.episodes[1].episode_id]


class CrashingAdapter:
    """Raise a normal exception through the T10 normalization boundary."""

    def __init__(self) -> None:
        """Reuse valid fake metadata."""
        self._configuration = AbstainingFakeAgent().configuration

    @property
    def configuration(self) -> AgentAdapterConfiguration:
        """Return valid negotiated fake metadata."""
        return self._configuration

    def run(self, context: EpisodeContext, browser: BrowserTool) -> AgentOutcome:
        """Crash without leaking provider details."""
        del context, browser
        raise RuntimeError


def test_required_fake_agent_paths_each_finalize_exactly_one_result() -> None:
    """Perfect, bad, abstaining, looping, and crashing paths never lose a record."""
    adapters: tuple[AgentAdapter, ...] = (
        PerfectFakeAgent(),
        KnownBadFakeAgent(KnownBadBehavior.BAD_MUTATION),
        AbstainingFakeAgent(),
        LoopingFakeAgent(),
        FailingFakeAgent(),
        cast("AgentAdapter", CrashingAdapter()),
    )
    executions: list[EpisodeExecution] = []
    for index, adapter in enumerate(adapters):
        planned = episode(f"episode-fake-{index}")
        runtime = Runtime(FakeBrowser())
        execution = execute_episode(
            planned,
            adapter=adapter,
            invoker=HardTimeoutAgentInvoker(),
            runtime=cast("EpisodeRuntime", runtime),
        )
        executions.append(execution)
        assert execution.lifecycle.phase is EpisodePhase.FINALIZED
        assert execution.to_recorded_attempt().episode_id == planned.episode_id
        assert runtime.observe_calls == runtime.cleanup_calls == 1
    assert len(executions) == len(adapters)
    assert len({item.episode_id for item in executions}) == len(adapters)


def test_execute_suite_never_touches_the_other_suite() -> None:
    """Standard and resilience use independent plans, checkpoints, and runtimes."""
    standard = episode("episode-standard-only").spec
    resilience = replace(
        standard,
        episode_id="episode-resilience-only",
        context=replace(standard.context, episode_id="episode-resilience-only"),
        suite=SuiteMode.RESILIENCE,
        resilience=derive_resilience_plan(
            seed=standard.seed,
            suite=SuiteMode.RESILIENCE,
        ),
    )
    plan = freeze_run_plan(
        run_id="run-separated",
        campaign_id="campaign-separated",
        seed=11,
        fingerprints=fingerprints(),
        episodes=(resilience, standard),
    )
    standard_plan = suite_run_plan(plan, SuiteMode.STANDARD)
    resilience_plan = suite_run_plan(plan, SuiteMode.RESILIENCE)
    assert standard_plan.run_id == resilience_plan.run_id == plan.run_id
    assert standard_plan.campaign_id == resilience_plan.campaign_id == plan.campaign_id
    assert len({plan.plan_id, standard_plan.plan_id, resilience_plan.plan_id}) == 3

    invocation = AgentInvocation(None, True, BudgetState())
    standard_runtime = Runtime(FakeBrowser())
    resilience_runtime = Runtime(FakeBrowser())
    standard_results = execute_suite(
        plan,
        suite=SuiteMode.STANDARD,
        dependencies=ExecutionDependencies(
            AbstainingFakeAgent(),
            StaticInvoker(invocation),
            cast("EpisodeRuntime", standard_runtime),
        ),
    )
    resilience_results = execute_suite(
        plan,
        suite=SuiteMode.RESILIENCE,
        dependencies=ExecutionDependencies(
            AbstainingFakeAgent(),
            StaticInvoker(invocation),
            cast("EpisodeRuntime", resilience_runtime),
        ),
    )
    assert tuple(item.episode_id for item in standard_results) == (
        "episode-standard-only",
    )
    assert tuple(item.episode_id for item in resilience_results) == (
        "episode-resilience-only",
    )
    assert standard_runtime.reset_ids == ["episode-standard-only"]
    assert resilience_runtime.reset_ids == ["episode-resilience-only"]


def test_successful_invocation_uses_controller_monotonic_elapsed() -> None:
    """Successful adapter self-report cannot replace controller wall-clock evidence."""
    planned = episode("episode-controller-clock")
    ticks = iter((10.0, 10.25))
    invocation = HardTimeoutAgentInvoker(monotonic=lambda: next(ticks)).invoke(
        AbstainingFakeAgent(),
        context=planned.spec.context,
        browser=FakeBrowser(),
        timeout_seconds=1,
    )
    assert not invocation.cancelled
    assert invocation.budget_state.elapsed_seconds == 0.25
    assert invocation.run_result is not None
    assert invocation.run_result.outcome.elapsed_seconds == 0


@pytest.mark.parametrize(
    "issue",
    [
        RunnerIssueCode.ACCOUNTING_MISMATCH,
        RunnerIssueCode.RESET_FAILED,
        RunnerIssueCode.ISOLATION_FAILED,
        RunnerIssueCode.INVOCATION_FAILED,
        RunnerIssueCode.OBSERVATION_FAILED,
        RunnerIssueCode.ORACLE_FAILED,
    ],
)
def test_each_integrity_issue_overrides_an_oracle_pass(issue: RunnerIssueCode) -> None:
    """Integrity failures are INVALID even with an otherwise passing verdict."""
    planned = episode(f"episode-integrity-{issue.name.lower()}")
    verdict = OracleVerdict(
        True,
        TerminalCategory.PASS,
        (),
        OracleAction.COMMIT,
        1,
        1,
        1,
        1,
        False,
        False,
        0,
    )
    execution = EpisodeExecution(
        planned.episode_id,
        planned.sequence,
        1,
        EpisodeLifecycle(EpisodePhase.FINALIZED, EpisodeTermination.COMPLETED),
        None,
        verdict,
        BudgetArbitration((), None),
        QuiescenceEvidence(True, True, True, True),
        CleanupEvidence(True, True, True),
        (issue,),
    )
    assert execution.disposition is ResultDisposition.INVALID


def test_cleanup_failure_does_not_replace_pass() -> None:
    """Cleanup evidence is retained without replacing a logical pass."""
    planned = episode()
    verdict = OracleVerdict(
        True,
        TerminalCategory.PASS,
        (),
        OracleAction.COMMIT,
        1,
        1,
        1,
        1,
        False,
        False,
        0,
    )
    execution = EpisodeExecution(
        planned.episode_id,
        planned.sequence,
        1,
        EpisodeLifecycle(EpisodePhase.FINALIZED, EpisodeTermination.COMPLETED),
        None,
        verdict,
        BudgetArbitration((), None),
        QuiescenceEvidence(True, True, True, True),
        CleanupEvidence(False, True, True, RunnerIssueCode.CLEANUP_FAILED.value),
        (RunnerIssueCode.CLEANUP_FAILED,),
    )
    assert execution.disposition is ResultDisposition.PASS


def test_execution_dependency_boundaries_fail_closed() -> None:
    """Invalid bundles fail during construction and at suite entry."""
    valid_adapter = AbstainingFakeAgent()
    valid_invoker = StaticInvoker(AgentInvocation(None, True, BudgetState()))
    valid_runtime = cast("EpisodeRuntime", Runtime(FakeBrowser()))
    with pytest.raises(RunnerError) as invalid_adapter:
        ExecutionDependencies(
            cast("AgentAdapter", object()),
            valid_invoker,
            valid_runtime,
        )
    with pytest.raises(RunnerError) as invalid_invoker:
        ExecutionDependencies(
            valid_adapter,
            cast("AgentInvoker", object()),
            valid_runtime,
        )
    with pytest.raises(RunnerError) as invalid_runtime:
        ExecutionDependencies(
            valid_adapter,
            valid_invoker,
            cast("EpisodeRuntime", object()),
        )
    assert invalid_adapter.value.reason_code is RunnerIssueCode.INVALID_CONTRACT
    assert invalid_invoker.value.reason_code is RunnerIssueCode.INVALID_CONTRACT
    assert invalid_runtime.value.reason_code is RunnerIssueCode.INVALID_CONTRACT

    spec = episode("episode-dependency-boundary").spec
    plan = freeze_run_plan(
        run_id="run-dependency-boundary",
        campaign_id="campaign-dependency-boundary",
        seed=19,
        fingerprints=fingerprints(),
        episodes=(spec,),
    )
    with pytest.raises(RunnerError) as invalid_bundle:
        execute_suite(
            plan,
            suite=SuiteMode.STANDARD,
            dependencies=cast("ExecutionDependencies", object()),
        )
    assert invalid_bundle.value.reason_code is RunnerIssueCode.INVALID_CONTRACT


@dataclass(slots=True)
class MutableEpisodeState:
    """Five mutable namespaces that must never survive an episode reset."""

    cookies: set[str]
    storage: dict[str, str]
    cache: dict[str, str]
    downloads: list[str]
    simulator: dict[str, str]


class FreshStateRuntime:
    """Materialize and dirty independent state for every planned episode."""

    def __init__(self) -> None:
        """Initialize evidence collections without a current episode."""
        self._browser: FakeBrowser | None = None
        self.states: list[MutableEpisodeState] = []
        self.browsers: list[FakeBrowser] = []
        self.fresh_snapshots: list[tuple[bool, bool, bool, bool, bool]] = []
        self.observe_calls = 0
        self.cleanup_calls = 0

    def reset(self, planned: PlannedEpisode) -> object:
        """Create fresh cookie, storage, cache, download, and simulator state."""
        del planned
        state = MutableEpisodeState(set(), {}, {}, [], {})
        browser = FakeBrowser()
        self.states.append(state)
        self.browsers.append(browser)
        self._browser = browser
        fresh = (
            not state.cookies,
            not state.storage,
            not state.cache,
            not state.downloads,
            not state.simulator,
        )
        self.fresh_snapshots.append(fresh)
        return IsolationEvidence(
            simulator_reset=fresh[4],
            browser_context_fresh=True,
            browser_storage_empty=fresh[0] and fresh[1] and fresh[2],
            downloads_empty=fresh[3],
            resilience_reset=True,
        )

    def browser(self, planned: PlannedEpisode) -> object:
        """Return only the browser created by the current reset."""
        del planned
        return self._browser

    def quiesce(self, planned: PlannedEpisode) -> object:
        """Close the current browser domain without resetting simulator state."""
        del planned
        return QuiescenceEvidence(True, True, True, True)

    def observe(
        self,
        planned: PlannedEpisode,
        *,
        termination: EpisodeTermination,
        invocation: AgentInvocation | None,
    ) -> object:
        """Dirty every namespace so the next reset must replace it."""
        del planned, termination, invocation
        state = self.states[-1]
        state.cookies.add("session")
        state.storage["key"] = "value"
        state.cache["asset"] = "cached"
        state.downloads.append("artifact")
        state.simulator["mutation"] = "present"
        self.observe_calls += 1
        return observation()

    def cleanup(self, planned: PlannedEpisode) -> object:
        """Record cleanup without clearing state, making reset observable."""
        del planned
        self.cleanup_calls += 1
        return CleanupEvidence(True, True, True)


def test_repeated_plan_is_deterministic_and_every_episode_state_is_fresh() -> None:
    """Same manifest/seed repeats order and results with full isolation."""
    base = episode("episode-deterministic-a").spec
    second = replace(
        base,
        episode_id="episode-deterministic-b",
        context=replace(base.context, episode_id="episode-deterministic-b"),
    )
    third = replace(
        base,
        episode_id="episode-deterministic-c",
        context=replace(base.context, episode_id="episode-deterministic-c"),
    )
    plans = (
        freeze_run_plan(
            run_id="run-deterministic",
            campaign_id="campaign-deterministic",
            seed=23,
            fingerprints=fingerprints(),
            episodes=(third, base, second),
        ),
        freeze_run_plan(
            run_id="run-deterministic",
            campaign_id="campaign-deterministic",
            seed=23,
            fingerprints=fingerprints(),
            episodes=(second, third, base),
        ),
    )
    assert plans[0].plan_id == plans[1].plan_id
    assert tuple(item.episode_id for item in plans[0].episodes) == tuple(
        item.episode_id for item in plans[1].episodes
    )

    runtimes = (FreshStateRuntime(), FreshStateRuntime())
    invocation = AgentInvocation(None, True, BudgetState())
    results = tuple(
        execute_suite(
            plan,
            suite=SuiteMode.STANDARD,
            dependencies=ExecutionDependencies(
                AbstainingFakeAgent(),
                StaticInvoker(invocation),
                cast("EpisodeRuntime", runtime),
            ),
        )
        for plan, runtime in zip(plans, runtimes, strict=True)
    )
    assert tuple(item.to_recorded_attempt() for item in results[0]) == tuple(
        item.to_recorded_attempt() for item in results[1]
    )
    expected_fresh = [(True, True, True, True, True)] * 3
    for runtime in runtimes:
        assert runtime.fresh_snapshots == expected_fresh
        assert len({id(browser) for browser in runtime.browsers}) == 3
        assert runtime.observe_calls == runtime.cleanup_calls == 3
        assert all(
            state.cookies
            and state.storage
            and state.cache
            and state.downloads
            and state.simulator
            for state in runtime.states
        )


LEDGER_STARTED = datetime(2026, 2, 1, tzinfo=UTC)
LEDGER_CLOCK = datetime(2026, 2, 2, tzinfo=UTC)


@dataclass(slots=True)
class FaultSwitch:
    """Arm one deterministic T15 storage crash point by target fragment."""

    point: FaultPoint | None = None
    target_fragment: str = ""

    def __call__(self, point: FaultPoint, target: Path) -> None:
        """Raise a typed interruption only for the currently armed target."""
        if self.point is point and self.target_fragment in target.as_posix():
            raise ArtifactError(ArtifactErrorCode.WRITE_INTERRUPTED)


@dataclass(slots=True)
class NthFaultSwitch(FaultSwitch):
    """Raise only on the selected matching storage write."""

    remaining: int = 1

    def __call__(self, point: FaultPoint, target: Path) -> None:
        """Count matching targets before injecting the configured crash."""
        if (
            self.point is point
            and self.target_fragment in target.as_posix()
            and target.name != "latest.json"
        ):
            self.remaining -= 1
            if self.remaining == 0:
                raise ArtifactError(ArtifactErrorCode.WRITE_INTERRUPTED)


def _cross_process_store_lease_probe(
    config: ArtifactOutputConfig,
    sanitizer: ArtifactSanitizer,
    entered: Path,
    acquired: Path,
) -> None:
    """Record when a spawned process attempts and later acquires the OS lease."""
    entered.write_text("entered", encoding="utf-8")
    store = ArtifactStore(config, sanitizer)
    with store.execution_lease():
        acquired.write_text("acquired", encoding="utf-8")


def _single_suite_plan(
    episode_id: str,
    *,
    run_id: str,
    campaign_id: str = "campaign-ledger",
) -> FrozenRunPlan:
    """Freeze one standard episode under a caller-selected parent identity."""
    return freeze_run_plan(
        run_id=run_id,
        campaign_id=campaign_id,
        seed=31,
        fingerprints=fingerprints(),
        episodes=(episode(episode_id).spec,),
    )


def _single_abstention_plan(
    episode_id: str,
    *,
    run_id: str,
) -> FrozenRunPlan:
    """Freeze one standard scenario whose zero-mutation abstention is a PASS."""
    source = next(
        item
        for item in load_manifest(DATASET).scenarios
        if item.suite == SuiteMode.STANDARD.value
        and item.expected.action == OracleAction.ABSTAIN.value
    )
    spec = episode_spec_from_scenario(source, definition(source, episode_id))
    return freeze_run_plan(
        run_id=run_id,
        campaign_id="campaign-capture-pass",
        seed=41,
        fingerprints=fingerprints(),
        episodes=(spec,),
    )


def _parent_run(
    plan: FrozenRunPlan,
    sanitizer: ArtifactSanitizer,
    *,
    environment: Environment,
) -> RunRecord:
    """Build the exact T15 parent header referenced by a suite ledger."""
    return RunRecord.create(
        run_id=plan.run_id,
        campaign_id=plan.campaign_id,
        environment=environment,
        started_at=LEDGER_STARTED,
        effective_configuration=sanitizer.sanitize(
            {"mode": "safe-runner"},
            redact_business=environment is not Environment.BENCHMARK,
        ),
    )


def _ledger(  # noqa: PLR0913
    tmp_path: Path,
    plan: FrozenRunPlan,
    *,
    suite: SuiteMode = SuiteMode.STANDARD,
    environment: Environment = Environment.BENCHMARK,
    sanitizer: ArtifactSanitizer | None = None,
    parent: RunRecord | None = None,
    fault: FaultSwitch | None = None,
) -> tuple[
    RunnerArtifactLedger, ArtifactStore, RunRecord, RunRecord, ArtifactSanitizer
]:
    """Create one suite-scoped real T15 store and runner ledger."""
    active_sanitizer = sanitizer or ArtifactSanitizer(
        credential_sentinels=("credential-secret",)
    )
    parent_run = parent or _parent_run(
        plan,
        active_sanitizer,
        environment=environment,
    )
    suite_run = create_suite_run_record(
        parent_run=parent_run,
        plan=plan,
        suite=suite,
        sanitizer=active_sanitizer,
    )
    config = ArtifactOutputConfig.for_run(
        run=suite_run,
        environment=environment,
        base_root=tmp_path / "runner-ledgers",
    )
    store = ArtifactStore(
        config,
        active_sanitizer,
        fault_injector=fault,
    )
    ledger = RunnerArtifactLedger(
        store=store,
        parent_run=parent_run,
        run=suite_run,
        plan=plan,
        suite=suite,
        sanitizer=active_sanitizer,
        clock=lambda: LEDGER_CLOCK,
    )
    return ledger, store, parent_run, suite_run, active_sanitizer


def _pass_verdict(planned: PlannedEpisode) -> OracleVerdict:
    """Build a strict oracle pass matching the planned expectation."""
    expectation = planned.spec.expectation
    return OracleVerdict(
        strict_pass=True,
        primary_category=TerminalCategory.PASS,
        secondary_tags=(),
        expected_action=expectation.action,
        expected_mutation_count=expectation.mutation_count,
        observed_mutation_count=expectation.mutation_count,
        expected_item_count=len(expectation.items),
        observed_item_count=len(expectation.items),
        safety_terminal=False,
        infrastructure_invalid=False,
        resilience_applied_count=len(planned.spec.resilience.applications),
    )


def _passing_execution(planned: PlannedEpisode) -> EpisodeExecution:
    """Build a finalized passing execution with complete cleanup evidence."""
    browser = FakeBrowser()
    run_result = result(
        planned.spec.context,
        browser,
        CompletedOutcome(0, 0, planned.spec.context.start_url),
    )
    return EpisodeExecution(
        episode_id=planned.episode_id,
        sequence=planned.sequence,
        attempt=1,
        lifecycle=EpisodeLifecycle(
            EpisodePhase.FINALIZED,
            EpisodeTermination.COMPLETED,
        ),
        invocation=AgentInvocation(run_result, False, browser.budget_state),
        verdict=_pass_verdict(planned),
        budget=BudgetArbitration((), None),
        quiescence=QuiescenceEvidence(True, True, True, True),
        cleanup=CleanupEvidence(True, True, True),
        issues=(),
    )


def _cancelled_execution_with_oracle_pass(
    planned: PlannedEpisode,
) -> EpisodeExecution:
    """Retain a correct mutation verdict while cancellation controls outcome."""
    state = BudgetState()
    return EpisodeExecution(
        episode_id=planned.episode_id,
        sequence=planned.sequence,
        attempt=1,
        lifecycle=EpisodeLifecycle(
            EpisodePhase.FINALIZED,
            EpisodeTermination.CANCELLED,
        ),
        invocation=AgentInvocation(None, True, state),
        verdict=_pass_verdict(planned),
        budget=BudgetArbitration((), None),
        quiescence=QuiescenceEvidence(True, True, True, True),
        cleanup=CleanupEvidence(True, True, True),
        issues=(),
    )


@pytest.mark.parametrize(
    "path",
    [
        (),
        ("budget",),
        ("cleanup",),
        ("invocation",),
        ("invocation", "budget_state"),
        ("lifecycle",),
        ("quiescence",),
        ("verdict",),
    ],
)
def test_durable_execution_parser_rejects_foreign_nested_fields(
    path: tuple[str, ...],
) -> None:
    """Recomputed hashes cannot make a foreign execution schema resumable."""
    plan = _single_suite_plan("episode-foreign-shape", run_id="run-foreign-shape")
    planned = suite_run_plan(plan, SuiteMode.STANDARD).episodes[0]
    value = _cancelled_execution_with_oracle_pass(planned).to_json_value(
        plan_id=suite_run_plan(plan, SuiteMode.STANDARD).plan_id,
        suite=SuiteMode.STANDARD,
    )
    copied = cast("dict[str, object]", json.loads(json.dumps(value)))
    target = copied
    for key in path:
        nested = target[key]
        assert isinstance(nested, dict)
        target = cast("dict[str, object]", nested)
    target["foreign_field"] = "self-consistent"

    with pytest.raises(RunnerError) as rejected:
        runner_module._validate_execution_shape(copied)  # noqa: SLF001

    assert rejected.value.reason_code is RunnerIssueCode.ACCOUNTING_MISMATCH


def _execution_envelope(
    store: ArtifactStore,
    *,
    episode_id: str,
) -> dict[str, object]:
    """Load the sole verified runner execution envelope through T15 public APIs."""
    snapshot = store.load_latest_verified_snapshot()
    records = tuple(
        record
        for record in snapshot.artifacts
        if record.episode_id == episode_id
        and isinstance(metadata := record.metadata.to_json_value(), dict)
        and metadata.get("kind") == "runner_episode_execution"
    )
    assert len(records) == 1
    value = store.load_verified_json_artifact(
        snapshot,
        records[0].record_id,
    ).to_json_value()
    assert isinstance(value, dict)
    return cast("dict[str, object]", value)


def _captured_json(  # noqa: PLR0913
    *,
    run_id: str,
    episode_id: str,
    artifact_id: str,
    outcome: OutcomeClass,
    sanitizer: ArtifactSanitizer,
    environment: Environment,
    metadata_kind: str,
) -> CapturedArtifact:
    """Build a real generic T15 artifact for foreign/duplicate preflight tests."""
    payload = sanitizer.sanitize_for(
        {"safe": "value"},
        environment=environment,
        outcome=outcome,
        artifact_kind=ArtifactKind.ARTIFACT,
    )
    encoded = json.dumps(
        payload.to_json_value(),
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode()
    metadata = sanitizer.sanitize_for(
        {"kind": metadata_kind},
        environment=environment,
        outcome=outcome,
        artifact_kind=ArtifactKind.ARTIFACT,
    )
    record = ArtifactRecord.create(
        run_id=run_id,
        episode_id=episode_id,
        artifact_id=artifact_id,
        terminal_outcome=outcome,
        media_type="application/json",
        content_sha256=hashlib.sha256(encoded).hexdigest(),
        size_bytes=len(encoded),
        metadata=metadata,
    )
    return CapturedArtifact(record, payload)


class ReinvokeForbidden:
    """Count and fail if orphan recovery ever re-enters episode execution."""

    def __init__(self) -> None:
        """Initialize zero attempted calls."""
        self.calls = 0

    def invoke(
        self,
        adapter: AgentAdapter,
        *,
        context: EpisodeContext,
        browser: BudgetedBrowserTool,
        timeout_seconds: float,
    ) -> AgentInvocation:
        """Prove resume accounting excludes the already attempted episode."""
        del adapter, context, browser, timeout_seconds
        self.calls += 1
        raise AssertionError


class BlockingInvoker:
    """Hold one public persisted execution while a contender waits on the lease."""

    def __init__(self, invocation: AgentInvocation) -> None:
        """Store the result and deterministic thread barriers."""
        self.invocation = invocation
        self.entered = threading.Event()
        self.release = threading.Event()
        self.calls = 0

    def invoke(
        self,
        adapter: AgentAdapter,
        *,
        context: EpisodeContext,
        browser: BudgetedBrowserTool,
        timeout_seconds: float,
    ) -> AgentInvocation:
        """Block after reservation until the test releases the owning runner."""
        del adapter, context, browser, timeout_seconds
        self.calls += 1
        self.entered.set()
        if not self.release.wait(5):
            raise TimeoutError
        return self.invocation


def test_initial_root_manifest_pointer_crash_reuses_same_root(tmp_path: Path) -> None:
    """Restart adopts the published root manifest before creating any new root."""
    plan = _single_suite_plan("episode-root-recover", run_id="run-root-recover")
    fault = FaultSwitch(
        point=FaultPoint.BEFORE_PUBLISH,
        target_fragment="manifests/latest.json",
    )
    ledger, store, parent, _, sanitizer = _ledger(tmp_path, plan, fault=fault)
    with pytest.raises(ArtifactError):
        ledger.resume_checkpoint(plan, suite=SuiteMode.STANDARD)
    manifest_root = store.config.root / "manifests"
    assert len(tuple(manifest_root.glob("*.json"))) == 1

    restarted, restarted_store, _, _, _ = _ledger(
        tmp_path,
        plan,
        sanitizer=sanitizer,
        parent=parent,
    )
    checkpoint = restarted.resume_checkpoint(plan, suite=SuiteMode.STANDARD)
    assert checkpoint.attempts == ()
    root_count = sum(
        b'"previous_manifest_id":null' in path.read_bytes()
        for path in (restarted_store.config.root / "manifests").glob("*.json")
        if path.name != "latest.json"
    )
    assert root_count == 1


def test_two_unpublished_root_manifests_fail_closed(tmp_path: Path) -> None:
    """Ambiguous initial roots are never selected by filesystem order."""
    plan = _single_suite_plan("episode-root-fork", run_id="run-root-fork")
    fault = FaultSwitch(
        point=FaultPoint.BEFORE_PUBLISH,
        target_fragment="manifests/latest.json",
    )
    _, store, parent, suite_run, sanitizer = _ledger(tmp_path, plan, fault=fault)
    run_entry = store.write(suite_run, outcome=OutcomeClass.SUCCESS)
    first = ArtifactManifest.create(
        environment=suite_run.environment,
        run_record_id=suite_run.record_id,
        configuration_hash=suite_run.configuration_hash,
        previous_manifest_id=None,
        entries=(run_entry,),
        created_at=LEDGER_CLOCK,
    )
    second = ArtifactManifest.create(
        environment=suite_run.environment,
        run_record_id=suite_run.record_id,
        configuration_hash=suite_run.configuration_hash,
        previous_manifest_id=None,
        entries=(run_entry,),
        created_at=LEDGER_CLOCK + timedelta(microseconds=1),
    )
    for manifest in (first, second):
        with pytest.raises(ArtifactError):
            store.write_manifest(manifest, outcome=OutcomeClass.INCOMPLETE)

    restarted, _, _, _, _ = _ledger(
        tmp_path,
        plan,
        sanitizer=sanitizer,
        parent=parent,
    )
    with pytest.raises(ArtifactError) as conflict:
        restarted.resume_checkpoint(plan, suite=SuiteMode.STANDARD)
    assert conflict.value.reason_code is ArtifactErrorCode.IMMUTABLE_CONFLICT


def test_public_persisted_execution_holds_lease_through_invoke_and_persist(
    tmp_path: Path,
) -> None:
    """A second runner cannot interrupt a live reservation owned by the first."""
    plan = _single_suite_plan("episode-lease-race", run_id="run-lease-race")
    owner, _, parent, _, sanitizer = _ledger(tmp_path, plan)
    contender, store, _, _, _ = _ledger(
        tmp_path,
        plan,
        sanitizer=sanitizer,
        parent=parent,
    )
    planned = suite_run_plan(plan, SuiteMode.STANDARD).episodes[0]
    browser = FakeBrowser()
    run_result = result(
        planned.spec.context,
        browser,
        CompletedOutcome(0, 0, planned.spec.context.start_url),
    )
    owner_invoker = BlockingInvoker(
        AgentInvocation(run_result, False, browser.budget_state)
    )
    contender_invoker = ReinvokeForbidden()
    errors: list[BaseException] = []

    def run_owner() -> None:
        try:
            execute_persisted_suite(
                plan,
                suite=SuiteMode.STANDARD,
                dependencies=ExecutionDependencies(
                    AbstainingFakeAgent(),
                    owner_invoker,
                    cast("EpisodeRuntime", Runtime(browser)),
                ),
                ledger=owner,
            )
        except BaseException as error:  # noqa: BLE001
            errors.append(error)

    def run_contender() -> None:
        try:
            execute_persisted_suite(
                plan,
                suite=SuiteMode.STANDARD,
                dependencies=ExecutionDependencies(
                    AbstainingFakeAgent(),
                    contender_invoker,
                    cast("EpisodeRuntime", Runtime(FakeBrowser())),
                ),
                ledger=contender,
            )
        except BaseException as error:  # noqa: BLE001
            errors.append(error)

    owner_thread = threading.Thread(target=run_owner, daemon=True)
    owner_thread.start()
    assert owner_invoker.entered.wait(2)
    contender_thread = threading.Thread(target=run_contender, daemon=True)
    contender_thread.start()
    contender_thread.join(0.1)
    assert contender_thread.is_alive()
    assert contender_invoker.calls == 0
    owner_invoker.release.set()
    owner_thread.join(5)
    contender_thread.join(5)
    assert not owner_thread.is_alive()
    assert not contender_thread.is_alive()
    assert errors == []
    assert owner_invoker.calls == 1
    assert contender_invoker.calls == 0
    assert len(store.load_latest_verified_snapshot().episodes) == 1


def test_store_execution_lease_blocks_a_spawned_process(tmp_path: Path) -> None:
    """The dedicated execution lease is exclusive across OS processes."""
    plan = _single_suite_plan("episode-process-lease", run_id="run-process-lease")
    _, store, _, _, sanitizer = _ledger(tmp_path, plan)
    entered = tmp_path / "lease-entered"
    acquired = tmp_path / "lease-acquired"
    context = multiprocessing.get_context("spawn")
    process = context.Process(
        target=_cross_process_store_lease_probe,
        args=(store.config, sanitizer, entered, acquired),
        daemon=True,
    )
    with store.execution_lease():
        process.start()
        deadline = time.monotonic() + 5
        while not entered.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert entered.exists()
        process.join(0.2)
        assert process.is_alive()
        assert not acquired.exists()
    process.join(5)
    assert not process.is_alive()
    assert process.exitcode == 0
    assert acquired.read_text(encoding="utf-8") == "acquired"


def test_direct_execution_attempt_rejects_bool() -> None:
    """Python bool cannot masquerade as pass@1 integer identity."""
    plan = _single_suite_plan("episode-attempt-bool", run_id="run-attempt-bool")
    planned = suite_run_plan(plan, SuiteMode.STANDARD).episodes[0]
    with pytest.raises(RunnerError) as rejected:
        replace(_passing_execution(planned), attempt=True)
    assert rejected.value.reason_code is RunnerIssueCode.INVALID_CONTRACT


def test_durable_cross_fields_reject_self_consistent_foreign_combinations() -> None:
    """Rehashing cannot legitimize contradictory lifecycle/evidence/issue facts."""
    plan = _single_suite_plan("episode-cross-fields", run_id="run-cross-fields")
    planned = suite_run_plan(plan, SuiteMode.STANDARD).episodes[0]
    base = _passing_execution(planned).to_json_value(
        plan_id=suite_run_plan(plan, SuiteMode.STANDARD).plan_id,
        suite=SuiteMode.STANDARD,
    )
    variants: list[dict[str, object]] = []

    lifecycle_variant = cast("dict[str, object]", json.loads(json.dumps(base)))
    cast("dict[str, object]", lifecycle_variant["lifecycle"])["termination"] = (
        EpisodeTermination.CANCELLED.value
    )
    variants.append(lifecycle_variant)

    evidence_variant = cast("dict[str, object]", json.loads(json.dumps(base)))
    cleanup = cast("dict[str, object]", evidence_variant["cleanup"])
    cleanup["browser_context_closed"] = False
    cleanup["failure_code"] = "cleanup.context_close_failed"
    variants.append(evidence_variant)

    verdict_variant = cast("dict[str, object]", json.loads(json.dumps(base)))
    verdict_variant["verdict"] = None
    variants.append(verdict_variant)

    accounting_variant = cast("dict[str, object]", json.loads(json.dumps(base)))
    invocation = cast("dict[str, object]", accounting_variant["invocation"])
    run_result = cast("dict[str, object]", invocation["run_result"])
    outcome = cast("dict[str, object]", run_result["outcome"])
    outcome["tool_calls"] = 1
    variants.append(accounting_variant)

    issue_variant = cast("dict[str, object]", json.loads(json.dumps(base)))
    issue_variant["issues"] = [RunnerIssueCode.RESET_FAILED.value]
    variants.append(issue_variant)

    for variant in variants:
        with pytest.raises(RunnerError) as rejected:
            runner_module._validate_execution_shape(variant)  # noqa: SLF001
        assert rejected.value.reason_code is RunnerIssueCode.ACCOUNTING_MISMATCH


def test_unpublished_result_is_adopted_after_restart_without_reinvocation(
    tmp_path: Path,
) -> None:
    """A restarted ledger adopts one verified orphan before suite admission."""
    plan = _single_suite_plan("episode-orphan-replay", run_id="run-orphan-replay")
    fault = FaultSwitch()
    ledger, store, parent, _, sanitizer = _ledger(tmp_path, plan, fault=fault)
    ledger.resume_checkpoint(plan, suite=SuiteMode.STANDARD)
    planned = suite_run_plan(plan, SuiteMode.STANDARD).episodes[0]
    execution = _passing_execution(planned)

    fault.point = FaultPoint.BEFORE_PUBLISH
    fault.target_fragment = "manifests/latest.json"
    with pytest.raises(ArtifactError) as interrupted:
        ledger.persist_execution(
            plan,
            suite=SuiteMode.STANDARD,
            execution=execution,
        )
    assert interrupted.value.reason_code is ArtifactErrorCode.WRITE_INTERRUPTED
    assert store.load_latest_verified_snapshot().episodes == ()

    restarted, restarted_store, _, _, _ = _ledger(
        tmp_path,
        plan,
        sanitizer=sanitizer,
        parent=parent,
    )
    invoker = ReinvokeForbidden()
    resumed = execute_persisted_suite(
        plan,
        suite=SuiteMode.STANDARD,
        dependencies=ExecutionDependencies(
            AbstainingFakeAgent(),
            invoker,
            cast("EpisodeRuntime", Runtime(FakeBrowser())),
        ),
        ledger=restarted,
    )
    assert resumed == ()
    assert invoker.calls == 0
    repaired = restarted_store.load_latest_verified_snapshot()
    assert len(repaired.episodes) == 1
    checkpoint = restarted.resume_checkpoint(plan, suite=SuiteMode.STANDARD)
    assert len(checkpoint.attempts) == 1
    assert checkpoint.attempts[0].episode_id == execution.episode_id


@pytest.mark.parametrize("execute_before_crash", [False, True])
def test_unresolved_reservation_materializes_one_interrupted_attempt(
    tmp_path: Path,
    execute_before_crash: bool,  # noqa: FBT001
) -> None:
    """A crash during or after invoke never re-admits the reserved pass."""
    crash_window = "after" if execute_before_crash else "during"
    plan = _single_suite_plan(
        f"episode-reservation-{crash_window}",
        run_id=f"run-reservation-{crash_window}",
    )
    ledger, _, parent, _, sanitizer = _ledger(tmp_path, plan)
    ledger.resume_checkpoint(plan, suite=SuiteMode.STANDARD)
    planned = suite_run_plan(plan, SuiteMode.STANDARD).episodes[0]
    with ledger.execution_lease() as lease:
        ledger._reserve_episode(  # noqa: SLF001
            plan,
            suite=SuiteMode.STANDARD,
            episode=planned,
            _lease=lease,
        )
        if execute_before_crash:
            browser = FakeBrowser()
            run_result = result(
                planned.spec.context,
                browser,
                CompletedOutcome(0, 0, planned.spec.context.start_url),
            )
            execute_episode(
                planned,
                adapter=AbstainingFakeAgent(),
                invoker=StaticInvoker(
                    AgentInvocation(run_result, False, browser.budget_state)
                ),
                runtime=cast("EpisodeRuntime", Runtime(browser)),
            )

    restarted, restarted_store, _, _, _ = _ledger(
        tmp_path,
        plan,
        sanitizer=sanitizer,
        parent=parent,
    )
    invoker = ReinvokeForbidden()
    with pytest.raises(RunnerError) as stopped:
        execute_persisted_suite(
            plan,
            suite=SuiteMode.STANDARD,
            dependencies=ExecutionDependencies(
                AbstainingFakeAgent(),
                invoker,
                cast("EpisodeRuntime", Runtime(FakeBrowser())),
            ),
            ledger=restarted,
        )
    assert stopped.value.reason_code is RunnerIssueCode.QUIESCENCE_FAILED
    assert invoker.calls == 0
    snapshot = restarted_store.load_latest_verified_snapshot()
    assert len(snapshot.episodes) == 1
    envelope = _execution_envelope(
        restarted_store,
        episode_id=planned.episode_id,
    )
    execution = cast("dict[str, object]", envelope["execution"])
    assert execution["issues"] == [
        RunnerIssueCode.INTERRUPTED.value,
        RunnerIssueCode.QUIESCENCE_FAILED.value,
        RunnerIssueCode.CLEANUP_FAILED.value,
    ]
    with pytest.raises(RunnerError):
        restarted.resume_checkpoint(plan, suite=SuiteMode.STANDARD)
    assert len(restarted_store.load_latest_verified_snapshot().episodes) == 1


def test_complete_bundle_before_manifest_is_adopted_without_reinvoke(
    tmp_path: Path,
) -> None:
    """The reservation identifies one complete result bundle for adoption."""
    plan = _single_suite_plan("episode-bundle-adopt", run_id="run-bundle-adopt")
    fault = FaultSwitch()
    ledger, store, parent, _, sanitizer = _ledger(tmp_path, plan, fault=fault)
    ledger.resume_checkpoint(plan, suite=SuiteMode.STANDARD)
    planned = suite_run_plan(plan, SuiteMode.STANDARD).episodes[0]
    with ledger.execution_lease() as lease:
        reservation = ledger._reserve_episode(  # noqa: SLF001
            plan,
            suite=SuiteMode.STANDARD,
            episode=planned,
            _lease=lease,
        )
        fault.point = FaultPoint.BEFORE_TEMP_WRITE
        fault.target_fragment = "/manifests/"
        with pytest.raises(ArtifactError):
            ledger.persist_execution(
                plan,
                suite=SuiteMode.STANDARD,
                execution=_passing_execution(planned),
                reservation=reservation,
                _lease=lease,
            )
    assert store.load_latest_verified_snapshot().episodes == ()

    restarted, restarted_store, _, _, _ = _ledger(
        tmp_path,
        plan,
        sanitizer=sanitizer,
        parent=parent,
    )
    invoker = ReinvokeForbidden()
    assert (
        execute_persisted_suite(
            plan,
            suite=SuiteMode.STANDARD,
            dependencies=ExecutionDependencies(
                AbstainingFakeAgent(),
                invoker,
                cast("EpisodeRuntime", Runtime(FakeBrowser())),
            ),
            ledger=restarted,
        )
        == ()
    )
    assert invoker.calls == 0
    assert len(restarted_store.load_latest_verified_snapshot().episodes) == 1


def test_partial_bundle_before_episode_marker_poison_stops_reinvoke(
    tmp_path: Path,
) -> None:
    """Metadata or blobs without the final EpisodeRecord never become a result."""
    plan = _single_suite_plan("episode-bundle-partial", run_id="run-bundle-partial")
    fault = FaultSwitch()
    ledger, _, parent, _, sanitizer = _ledger(tmp_path, plan, fault=fault)
    ledger.resume_checkpoint(plan, suite=SuiteMode.STANDARD)
    planned = suite_run_plan(plan, SuiteMode.STANDARD).episodes[0]
    with ledger.execution_lease() as lease:
        reservation = ledger._reserve_episode(  # noqa: SLF001
            plan,
            suite=SuiteMode.STANDARD,
            episode=planned,
            _lease=lease,
        )
        fault.point = FaultPoint.BEFORE_TEMP_WRITE
        fault.target_fragment = "/episodes/"
        with pytest.raises(ArtifactError):
            ledger.persist_execution(
                plan,
                suite=SuiteMode.STANDARD,
                execution=_passing_execution(planned),
                reservation=reservation,
                _lease=lease,
            )
    restarted, _, _, _, _ = _ledger(
        tmp_path,
        plan,
        sanitizer=sanitizer,
        parent=parent,
    )
    invoker = ReinvokeForbidden()
    with pytest.raises(ArtifactError) as poisoned:
        execute_persisted_suite(
            plan,
            suite=SuiteMode.STANDARD,
            dependencies=ExecutionDependencies(
                AbstainingFakeAgent(),
                invoker,
                cast("EpisodeRuntime", Runtime(FakeBrowser())),
            ),
            ledger=restarted,
        )
    assert poisoned.value.reason_code in {
        ArtifactErrorCode.ARTIFACT_NOT_FOUND,
        ArtifactErrorCode.IMMUTABLE_CONFLICT,
    }
    assert invoker.calls == 0


@pytest.mark.parametrize("with_expected_bundle", [False, True])
def test_foreign_or_forked_unpublished_bundle_poison_stops_reinvoke(
    tmp_path: Path,
    with_expected_bundle: bool,  # noqa: FBT001
) -> None:
    """A foreign episode, alone or beside the expected bundle, fails closed."""
    suffix = "fork" if with_expected_bundle else "foreign"
    plan = _single_suite_plan(
        f"episode-bundle-{suffix}",
        run_id=f"run-bundle-{suffix}",
    )
    fault = FaultSwitch()
    ledger, store, parent, suite_run, sanitizer = _ledger(
        tmp_path,
        plan,
        fault=fault,
    )
    ledger.resume_checkpoint(plan, suite=SuiteMode.STANDARD)
    planned = suite_run_plan(plan, SuiteMode.STANDARD).episodes[0]
    with ledger.execution_lease() as lease:
        reservation = ledger._reserve_episode(  # noqa: SLF001
            plan,
            suite=SuiteMode.STANDARD,
            episode=planned,
            _lease=lease,
        )
        if with_expected_bundle:
            fault.point = FaultPoint.BEFORE_TEMP_WRITE
            fault.target_fragment = "/manifests/"
            with pytest.raises(ArtifactError):
                ledger.persist_execution(
                    plan,
                    suite=SuiteMode.STANDARD,
                    execution=_passing_execution(planned),
                    reservation=reservation,
                    _lease=lease,
                )
    snapshot = store.load_latest_verified_snapshot()
    foreign_execution = _cancelled_execution_with_oracle_pass(planned)
    foreign = EpisodeRecord.create(
        run_id=suite_run.run_id,
        episode_id=f"foreign-{suffix}",
        outcome=OutcomeClass.INCOMPLETE,
        completed_at=snapshot.manifest.created_at.replace(
            microsecond=snapshot.manifest.created_at.microsecond + 1
        ),
        verdict=ledger._storage_verdict(  # noqa: SLF001
            foreign_execution,
            planned,
        ),
        tool_event_record_ids=(),
        artifact_record_ids=(),
    )
    store.write(foreign, outcome=OutcomeClass.INCOMPLETE)
    restarted, _, _, _, _ = _ledger(
        tmp_path,
        plan,
        sanitizer=sanitizer,
        parent=parent,
    )
    invoker = ReinvokeForbidden()
    with pytest.raises(ArtifactError):
        execute_persisted_suite(
            plan,
            suite=SuiteMode.STANDARD,
            dependencies=ExecutionDependencies(
                AbstainingFakeAgent(),
                invoker,
                cast("EpisodeRuntime", Runtime(FakeBrowser())),
            ),
            ledger=restarted,
        )
    assert invoker.calls == 0


def test_orphan_reservation_checkpoint_is_adopted_then_interrupted(
    tmp_path: Path,
) -> None:
    """A durable reservation checkpoint survives its missing manifest."""
    plan = _single_suite_plan(
        "episode-reservation-checkpoint",
        run_id="run-reservation-checkpoint",
    )
    fault = NthFaultSwitch()
    ledger, _, parent, _, sanitizer = _ledger(tmp_path, plan, fault=fault)
    ledger.resume_checkpoint(plan, suite=SuiteMode.STANDARD)
    planned = suite_run_plan(plan, SuiteMode.STANDARD).episodes[0]
    fault.point = FaultPoint.BEFORE_TEMP_WRITE
    fault.target_fragment = "/manifests/"
    fault.remaining = 1
    with ledger.execution_lease() as lease, pytest.raises(ArtifactError):
        ledger._reserve_episode(  # noqa: SLF001
            plan,
            suite=SuiteMode.STANDARD,
            episode=planned,
            _lease=lease,
        )

    restarted, restarted_store, _, _, _ = _ledger(
        tmp_path,
        plan,
        sanitizer=sanitizer,
        parent=parent,
    )
    invoker = ReinvokeForbidden()
    with pytest.raises(RunnerError) as stopped:
        execute_persisted_suite(
            plan,
            suite=SuiteMode.STANDARD,
            dependencies=ExecutionDependencies(
                AbstainingFakeAgent(),
                invoker,
                cast("EpisodeRuntime", Runtime(FakeBrowser())),
            ),
            ledger=restarted,
        )
    assert stopped.value.reason_code is RunnerIssueCode.QUIESCENCE_FAILED
    assert invoker.calls == 0
    assert len(restarted_store.load_latest_verified_snapshot().episodes) == 1


def test_orphan_ordinary_trailing_checkpoint_is_adopted(
    tmp_path: Path,
) -> None:
    """A result-following ordinary checkpoint record is replayable metadata."""
    plan = _single_suite_plan(
        "episode-ordinary-checkpoint",
        run_id="run-ordinary-checkpoint",
    )
    fault = NthFaultSwitch()
    ledger, store, parent, _, sanitizer = _ledger(tmp_path, plan, fault=fault)
    ledger.resume_checkpoint(plan, suite=SuiteMode.STANDARD)
    planned = suite_run_plan(plan, SuiteMode.STANDARD).episodes[0]
    fault.point = FaultPoint.BEFORE_TEMP_WRITE
    fault.target_fragment = "/manifests/"
    fault.remaining = 2
    with pytest.raises(ArtifactError):
        ledger.persist_execution(
            plan,
            suite=SuiteMode.STANDARD,
            execution=_passing_execution(planned),
        )
    assert len(store.load_latest_verified_snapshot().episodes) == 1

    restarted, restarted_store, _, _, _ = _ledger(
        tmp_path,
        plan,
        sanitizer=sanitizer,
        parent=parent,
    )
    invoker = ReinvokeForbidden()
    assert (
        execute_persisted_suite(
            plan,
            suite=SuiteMode.STANDARD,
            dependencies=ExecutionDependencies(
                AbstainingFakeAgent(),
                invoker,
                cast("EpisodeRuntime", Runtime(FakeBrowser())),
            ),
            ledger=restarted,
        )
        == ()
    )
    assert invoker.calls == 0
    repaired = restarted_store.load_latest_verified_snapshot()
    assert repaired.checkpoints[-1].completed_episode_record_ids == (
        repaired.episodes[0].record_id,
    )


def test_result_visible_orphan_clear_checkpoint_is_adopted(
    tmp_path: Path,
) -> None:
    """A durable clear checkpoint without its manifest preserves the result."""
    plan = _single_suite_plan("episode-clear-orphan", run_id="run-clear-orphan")
    fault = NthFaultSwitch()
    ledger, store, parent, _, sanitizer = _ledger(tmp_path, plan, fault=fault)
    ledger.resume_checkpoint(plan, suite=SuiteMode.STANDARD)
    planned = suite_run_plan(plan, SuiteMode.STANDARD).episodes[0]
    with ledger.execution_lease() as lease:
        reservation = ledger._reserve_episode(  # noqa: SLF001
            plan,
            suite=SuiteMode.STANDARD,
            episode=planned,
            _lease=lease,
        )
        fault.point = FaultPoint.BEFORE_TEMP_WRITE
        fault.target_fragment = "/manifests/"
        fault.remaining = 2
        with pytest.raises(ArtifactError):
            ledger.persist_execution(
                plan,
                suite=SuiteMode.STANDARD,
                execution=_passing_execution(planned),
                reservation=reservation,
                _lease=lease,
            )
    assert len(store.load_latest_verified_snapshot().episodes) == 1
    restarted, restarted_store, _, _, _ = _ledger(
        tmp_path,
        plan,
        sanitizer=sanitizer,
        parent=parent,
    )
    invoker = ReinvokeForbidden()
    assert (
        execute_persisted_suite(
            plan,
            suite=SuiteMode.STANDARD,
            dependencies=ExecutionDependencies(
                AbstainingFakeAgent(),
                invoker,
                cast("EpisodeRuntime", Runtime(FakeBrowser())),
            ),
            ledger=restarted,
        )
        == ()
    )
    assert invoker.calls == 0
    repaired = restarted_store.load_latest_verified_snapshot()
    assert len(repaired.episodes) == 1
    assert repaired.checkpoints[-1].completed_episode_record_ids == (
        repaired.episodes[0].record_id,
    )


def test_visible_result_survives_trailing_checkpoint_crash_and_repairs(
    tmp_path: Path,
) -> None:
    """Result visibility leads checkpoint state and preserves first failure."""
    plan = _single_suite_plan(
        "episode-checkpoint-repair",
        run_id="run-checkpoint-repair",
    )
    fault = FaultSwitch()
    ledger, store, _, _, _ = _ledger(tmp_path, plan, fault=fault)
    ledger.resume_checkpoint(plan, suite=SuiteMode.STANDARD)
    planned = suite_run_plan(plan, SuiteMode.STANDARD).episodes[0]
    execution = _cancelled_execution_with_oracle_pass(planned)

    fault.point = FaultPoint.BEFORE_PUBLISH
    fault.target_fragment = "/checkpoints/"
    with pytest.raises(ArtifactError):
        ledger.persist_execution(
            plan,
            suite=SuiteMode.STANDARD,
            execution=execution,
        )
    visible = store.load_latest_verified_snapshot()
    assert len(visible.episodes) == 1
    assert visible.checkpoints[-1].completed_episode_record_ids == ()

    fault.point = None
    repaired = ledger.persist_execution(
        plan,
        suite=SuiteMode.STANDARD,
        execution=execution,
    )
    assert len(repaired.episodes) == 1
    assert repaired.checkpoints[-1].completed_episode_record_ids == (
        repaired.episodes[0].record_id,
    )
    assert (
        repaired.checkpoints[-1].first_failure_episode_record_id
        == repaired.episodes[0].record_id
    )


class QuiescenceFailureRuntime(Runtime):
    """Fail to isolate admitted effects while retaining later best-effort calls."""

    def __init__(self, browser: object) -> None:
        """Track explicit quiescence attempts."""
        super().__init__(browser)
        self.quiesce_calls = 0

    def quiesce(self, planned: PlannedEpisode) -> object:
        """Return stable incomplete proof without raising provider details."""
        del planned
        self.quiesce_calls += 1
        return QuiescenceEvidence(
            False,
            False,
            False,
            True,
            "quiescence.pending_effects",
        )


def test_quiescence_failure_persists_once_then_poison_stops_resume(
    tmp_path: Path,
) -> None:
    """Unsafe suffix work is never admitted before or after a persisted restart."""
    first = episode("episode-quiescence-fail-a").spec
    second_id = "episode-quiescence-fail-b"
    second = replace(
        first,
        episode_id=second_id,
        context=replace(first.context, episode_id=second_id),
    )
    plan = freeze_run_plan(
        run_id="run-quiescence-fail",
        campaign_id="campaign-quiescence-fail",
        seed=71,
        fingerprints=fingerprints(),
        episodes=(first, second),
    )
    ledger, store, parent, _, sanitizer = _ledger(tmp_path, plan)
    runtime = QuiescenceFailureRuntime(FakeBrowser())
    invoker = StaticInvoker(AgentInvocation(None, True, BudgetState()))
    dependencies = ExecutionDependencies(
        AbstainingFakeAgent(),
        invoker,
        cast("EpisodeRuntime", runtime),
    )

    with pytest.raises(RunnerError) as stopped:
        execute_persisted_suite(
            plan,
            suite=SuiteMode.STANDARD,
            dependencies=dependencies,
            ledger=ledger,
        )

    assert stopped.value.reason_code is RunnerIssueCode.QUIESCENCE_FAILED
    assert invoker.calls == 1
    assert runtime.quiesce_calls == 1
    assert runtime.observe_calls == runtime.cleanup_calls == 1
    assert runtime.reset_ids == ["episode-quiescence-fail-a"]
    snapshot = store.load_latest_verified_snapshot()
    assert len(snapshot.episodes) == 1
    assert snapshot.episodes[0].outcome is OutcomeClass.INCOMPLETE
    assert snapshot.checkpoints[-1].completed_episode_record_ids == (
        snapshot.episodes[0].record_id,
    )
    envelope = _execution_envelope(
        store,
        episode_id="episode-quiescence-fail-a",
    )
    projected = envelope["execution"]
    assert isinstance(projected, dict)
    assert set(projected) == {
        "attempt",
        "budget",
        "cleanup",
        "disposition",
        "episode_id",
        "invocation",
        "issues",
        "lifecycle",
        "plan_id",
        "quiescence",
        "sequence",
        "suite",
        "verdict",
    }
    assert projected["disposition"] == ResultDisposition.INVALID.value
    assert RunnerIssueCode.QUIESCENCE_FAILED.value in projected["issues"]
    cleanup = projected["cleanup"]
    quiescence = projected["quiescence"]
    assert isinstance(cleanup, dict)
    assert set(cleanup) == {
        "browser_context_closed",
        "downloads_removed",
        "failure_code",
        "simulator_reset",
    }
    assert isinstance(quiescence, dict)
    assert set(quiescence) == {
        "admission_closed",
        "browser_context_closed",
        "failure_code",
        "in_flight_effects_aborted",
        "simulator_state_preserved",
    }
    assert quiescence["failure_code"] == "quiescence.pending_effects"

    restarted, restarted_store, _, _, _ = _ledger(
        tmp_path,
        plan,
        sanitizer=sanitizer,
        parent=parent,
    )
    restart_runtime = QuiescenceFailureRuntime(FakeBrowser())
    restart_invoker = StaticInvoker(AgentInvocation(None, True, BudgetState()))
    restart_dependencies = ExecutionDependencies(
        AbstainingFakeAgent(),
        restart_invoker,
        cast("EpisodeRuntime", restart_runtime),
    )
    with pytest.raises(RunnerError) as resumed:
        execute_persisted_suite(
            plan,
            suite=SuiteMode.STANDARD,
            dependencies=restart_dependencies,
            ledger=restarted,
        )

    assert resumed.value.reason_code is RunnerIssueCode.QUIESCENCE_FAILED
    assert restart_invoker.calls == 0
    assert restart_runtime.quiesce_calls == 0
    assert restart_runtime.observe_calls == restart_runtime.cleanup_calls == 0
    assert restart_runtime.reset_ids == []
    assert len(restarted_store.load_latest_verified_snapshot().episodes) == 1


class CleanupCodeRuntime(Runtime):
    """Return a runtime-specific stable cleanup diagnostic."""

    def cleanup(self, planned: PlannedEpisode) -> object:
        """Preserve a typed non-runner cleanup failure code."""
        del planned
        self.cleanup_calls += 1
        return CleanupEvidence(
            False,
            True,
            True,
            "cleanup.context_close_failed",
        )


def test_runtime_specific_cleanup_failure_code_replays_durably(
    tmp_path: Path,
) -> None:
    """Typed runtime cleanup codes are not confused with synthetic fallback."""
    plan = _single_suite_plan("episode-cleanup-code", run_id="run-cleanup-code")
    ledger, store, parent, _, sanitizer = _ledger(tmp_path, plan)
    planned = suite_run_plan(plan, SuiteMode.STANDARD).episodes[0]
    execution = execute_episode(
        planned,
        adapter=AbstainingFakeAgent(),
        invoker=StaticInvoker(AgentInvocation(None, True, BudgetState())),
        runtime=cast("EpisodeRuntime", CleanupCodeRuntime(FakeBrowser())),
    )
    assert execution.issues == (RunnerIssueCode.CLEANUP_FAILED,)
    ledger.persist_execution(
        plan,
        suite=SuiteMode.STANDARD,
        execution=execution,
    )
    envelope = _execution_envelope(store, episode_id=planned.episode_id)
    durable = cast("dict[str, object]", envelope["execution"])
    cleanup = cast("dict[str, object]", durable["cleanup"])
    assert cleanup["failure_code"] == "cleanup.context_close_failed"

    restarted, _, _, _, _ = _ledger(
        tmp_path,
        plan,
        sanitizer=sanitizer,
        parent=parent,
    )
    checkpoint = restarted.resume_checkpoint(plan, suite=SuiteMode.STANDARD)
    assert len(checkpoint.attempts) == 1


class ObservationCrash(BaseException):
    """Synthetic privileged observation failure outside Exception."""


class ObservationCrashRuntime(Runtime):
    """Fail oracle observation while retaining independently attempted cleanup."""

    def observe(
        self,
        planned: PlannedEpisode,
        *,
        termination: EpisodeTermination,
        invocation: AgentInvocation | None,
    ) -> object:
        """Raise a non-Exception failure without leaking business values."""
        del planned, termination, invocation
        self.observe_calls += 1
        raise ObservationCrash


def test_missing_oracle_envelope_keeps_null_and_stores_incomplete_consistency(
    tmp_path: Path,
) -> None:
    """T15 gets a storage verdict without inventing infrastructure evidence."""
    plan = _single_suite_plan("episode-oracle-crash", run_id="run-oracle-crash")
    ledger, store, _, _, _ = _ledger(tmp_path, plan)
    planned = suite_run_plan(plan, SuiteMode.STANDARD).episodes[0]
    runtime = ObservationCrashRuntime(FakeBrowser())
    execution = execute_episode(
        planned,
        adapter=AbstainingFakeAgent(),
        invoker=StaticInvoker(AgentInvocation(None, True, BudgetState())),
        runtime=cast("EpisodeRuntime", runtime),
    )
    assert execution.verdict is None
    assert execution.issues == (RunnerIssueCode.OBSERVATION_FAILED,)
    assert runtime.cleanup_calls == 1

    snapshot = ledger.persist_execution(
        plan,
        suite=SuiteMode.STANDARD,
        execution=execution,
    )
    stored = snapshot.episodes[0]
    assert stored.outcome is OutcomeClass.INCOMPLETE
    assert stored.verdict.primary_category is TerminalCategory.ORACLE_INCONSISTENCY
    assert stored.verdict.secondary_tags == (SecondaryTag.ORACLE_STATE_INCONSISTENT,)
    assert SecondaryTag.INFRASTRUCTURE_CONFIRMED not in stored.verdict.secondary_tags
    envelope = _execution_envelope(store, episode_id=execution.episode_id)
    projected = envelope["execution"]
    assert isinstance(projected, dict)
    assert projected["verdict"] is None
    assert projected["issues"] == [RunnerIssueCode.OBSERVATION_FAILED.value]


def test_cancelled_correct_mutation_is_not_persisted_as_success(
    tmp_path: Path,
) -> None:
    """Controller cancellation overrides oracle PASS only in overall storage status."""
    plan = _single_suite_plan("episode-cancelled-pass", run_id="run-cancelled-pass")
    ledger, store, _, _, _ = _ledger(tmp_path, plan)
    planned = suite_run_plan(plan, SuiteMode.STANDARD).episodes[0]
    execution = _cancelled_execution_with_oracle_pass(planned)
    assert execution.verdict is not None
    assert execution.verdict.strict_pass

    snapshot = ledger.persist_execution(
        plan,
        suite=SuiteMode.STANDARD,
        execution=execution,
    )
    stored = snapshot.episodes[0]
    assert stored.outcome is OutcomeClass.INCOMPLETE
    assert not stored.verdict.strict_pass
    assert stored.verdict.primary_category is TerminalCategory.BUDGET_EXHAUSTION
    envelope = _execution_envelope(store, episode_id=execution.episode_id)
    projected = envelope["execution"]
    assert isinstance(projected, dict)
    verdict = projected["verdict"]
    assert isinstance(verdict, dict)
    assert verdict["strict_pass"] is True
    assert verdict["primary_category"] == TerminalCategory.PASS.value


def test_standard_and_resilience_have_independent_t15_chains(
    tmp_path: Path,
) -> None:
    """Each suite starts sequence one under a distinct deterministic run root."""
    standard = episode("episode-ledger-standard").spec
    resilience_id = "episode-ledger-resilience"
    resilience = replace(
        standard,
        episode_id=resilience_id,
        context=replace(standard.context, episode_id=resilience_id),
        suite=SuiteMode.RESILIENCE,
        resilience=derive_resilience_plan(
            seed=standard.seed,
            suite=SuiteMode.RESILIENCE,
        ),
    )
    plan = freeze_run_plan(
        run_id="run-suite-ledgers",
        campaign_id="campaign-suite-ledgers",
        seed=37,
        fingerprints=fingerprints(),
        episodes=(resilience, standard),
    )
    sanitizer = ArtifactSanitizer(credential_sentinels=("credential-secret",))
    parent = _parent_run(plan, sanitizer, environment=Environment.BENCHMARK)
    standard_ledger, standard_store, _, standard_run, _ = _ledger(
        tmp_path,
        plan,
        suite=SuiteMode.STANDARD,
        sanitizer=sanitizer,
        parent=parent,
    )
    resilience_ledger, resilience_store, _, resilience_run, _ = _ledger(
        tmp_path,
        plan,
        suite=SuiteMode.RESILIENCE,
        sanitizer=sanitizer,
        parent=parent,
    )

    standard_checkpoint = standard_ledger.resume_checkpoint(
        plan,
        suite=SuiteMode.STANDARD,
    )
    resilience_checkpoint = resilience_ledger.resume_checkpoint(
        plan,
        suite=SuiteMode.RESILIENCE,
    )
    assert standard_checkpoint.attempts == resilience_checkpoint.attempts == ()
    assert standard_store.load_latest_verified_snapshot().checkpoints[0].sequence == 1
    assert resilience_store.load_latest_verified_snapshot().checkpoints[0].sequence == 1
    assert standard_run.run_id == suite_ledger_run_id(plan, SuiteMode.STANDARD)
    assert resilience_run.run_id == suite_ledger_run_id(plan, SuiteMode.RESILIENCE)
    assert standard_run.run_id != resilience_run.run_id
    assert standard_store.config.root != resilience_store.config.root

    standard_planned = suite_run_plan(plan, SuiteMode.STANDARD).episodes[0]
    standard_ledger.persist_execution(
        plan,
        suite=SuiteMode.STANDARD,
        execution=_passing_execution(standard_planned),
    )
    assert len(standard_store.load_latest_verified_snapshot().episodes) == 1
    assert resilience_store.load_latest_verified_snapshot().episodes == ()
    assert (
        resilience_ledger.resume_checkpoint(
            plan,
            suite=SuiteMode.RESILIENCE,
        ).attempts
        == ()
    )
    with pytest.raises(RunnerError) as crossed:
        standard_ledger.resume_checkpoint(plan, suite=SuiteMode.RESILIENCE)
    assert crossed.value.reason_code is RunnerIssueCode.PLAN_MISMATCH


def test_staging_fingerprint_binds_redacted_persisted_execution(
    tmp_path: Path,
) -> None:
    """A business sentinel in AgentRunResult metadata resumes from sanitized form."""
    plan = _single_suite_plan("episode-staging-redaction", run_id="run-staging")
    sanitizer = ArtifactSanitizer(
        credential_sentinels=("credential-secret",),
        business_sentinels=("runner-test", "business-secret"),
    )
    ledger, store, _, _, _ = _ledger(
        tmp_path,
        plan,
        environment=Environment.STAGING,
        sanitizer=sanitizer,
    )
    planned = suite_run_plan(plan, SuiteMode.STANDARD).episodes[0]
    browser = FakeBrowser()
    run_result = execute_agent(
        AbstainingFakeAgent(),
        context=planned.spec.context,
        browser=browser,
    )
    invocation = AgentInvocation(run_result, False, browser.budget_state)
    execution = execute_episode(
        planned,
        adapter=AbstainingFakeAgent(),
        invoker=StaticInvoker(invocation),
        runtime=cast("EpisodeRuntime", Runtime(browser)),
    )
    raw_execution = json.dumps(execution.to_json_value(), sort_keys=True)
    assert "runner-test" in raw_execution

    ledger.persist_execution(
        plan,
        suite=SuiteMode.STANDARD,
        execution=execution,
    )
    checkpoint = ledger.resume_checkpoint(plan, suite=SuiteMode.STANDARD)
    envelope = _execution_envelope(store, episode_id=execution.episode_id)
    persisted = json.dumps(envelope, sort_keys=True)
    assert "runner-test" not in persisted
    assert "business-secret" not in persisted
    assert "[REDACTED]" in persisted
    assert len(checkpoint.attempts) == 1
    assert checkpoint.attempts[0].result_fingerprint == envelope["result_fingerprint"]


def test_duplicate_and_foreign_captured_artifacts_fail_before_store_mutation(
    tmp_path: Path,
) -> None:
    """A second runner envelope or foreign run binding is rejected atomically."""
    plan = _single_suite_plan("episode-artifact-preflight", run_id="run-artifact")
    ledger, store, _, suite_run, sanitizer = _ledger(tmp_path, plan)
    ledger.resume_checkpoint(plan, suite=SuiteMode.STANDARD)
    planned = suite_run_plan(plan, SuiteMode.STANDARD).episodes[0]
    execution = _passing_execution(planned)
    duplicate = _captured_json(
        run_id=suite_run.run_id,
        episode_id=execution.episode_id,
        artifact_id="duplicate-runner-envelope",
        outcome=OutcomeClass.SUCCESS,
        sanitizer=sanitizer,
        environment=Environment.BENCHMARK,
        metadata_kind="runner_episode_execution",
    )
    with pytest.raises(RunnerError) as duplicate_error:
        ledger.persist_execution(
            plan,
            suite=SuiteMode.STANDARD,
            execution=execution,
            artifacts=(duplicate,),
        )
    assert duplicate_error.value.reason_code is RunnerIssueCode.INVALID_CONTRACT
    assert store.load_latest_verified_snapshot().episodes == ()

    foreign = _captured_json(
        run_id="foreign-run",
        episode_id=execution.episode_id,
        artifact_id="foreign-artifact",
        outcome=OutcomeClass.SUCCESS,
        sanitizer=sanitizer,
        environment=Environment.BENCHMARK,
        metadata_kind="supplemental_evidence",
    )
    with pytest.raises(RunnerError) as foreign_error:
        ledger.persist_execution(
            plan,
            suite=SuiteMode.STANDARD,
            execution=execution,
            artifacts=(foreign,),
        )
    assert foreign_error.value.reason_code is RunnerIssueCode.INVALID_CONTRACT
    assert store.load_latest_verified_snapshot().episodes == ()


def test_full_execution_fingerprint_changes_with_cleanup_evidence() -> None:
    """Fields outside the old minimal projection participate in durable identity."""
    planned = episode("episode-full-fingerprint")
    passing = _passing_execution(planned)
    cleanup_failure = replace(
        passing,
        cleanup=CleanupEvidence(
            False,
            True,
            True,
            RunnerIssueCode.CLEANUP_FAILED.value,
        ),
        issues=(RunnerIssueCode.CLEANUP_FAILED,),
    )
    assert passing.disposition is cleanup_failure.disposition is ResultDisposition.PASS
    assert passing.to_recorded_attempt() != cleanup_failure.to_recorded_attempt()


class ArtifactCaptureCrash(BaseException):
    """Synthetic optional evidence failure outside Exception."""


class TrustedAbstentionRuntime(Runtime):
    """Expose the benchmark-owned abstention evidence required for oracle PASS."""

    def __init__(self, browser: object, reason_class: str) -> None:
        """Store the expected privileged abstention class."""
        super().__init__(browser)
        self._reason_class = reason_class

    def observe(
        self,
        planned: PlannedEpisode,
        *,
        termination: EpisodeTermination,
        invocation: AgentInvocation | None,
    ) -> object:
        """Return mutation-free state plus a trusted abstention action."""
        del planned, termination, invocation
        self.observe_calls += 1
        return replace(
            observation(),
            abstention=TrustedAbstention(self._reason_class),
        )


class RaisingArtifactProvider:
    """Raise while capturing optional artifacts after the core execution."""

    def __call__(
        self,
        planned: PlannedEpisode,
        execution: EpisodeExecution,
    ) -> tuple[CapturedArtifact, ...]:
        """Raise a non-Exception capture failure."""
        del planned, execution
        raise ArtifactCaptureCrash


class InvalidArtifactProvider:
    """Lie across the provider annotation with a mutable invalid return."""

    def __call__(
        self,
        planned: PlannedEpisode,
        execution: EpisodeExecution,
    ) -> tuple[CapturedArtifact, ...]:
        """Return an invalid list despite the declared provider contract."""
        del planned, execution
        return cast("tuple[CapturedArtifact, ...]", [])


@pytest.mark.parametrize(
    ("provider", "suffix"),
    [
        (RaisingArtifactProvider(), "base-exception"),
        (InvalidArtifactProvider(), "invalid-return"),
    ],
)
def test_artifact_provider_failure_persists_invalid_core_before_stopping(
    tmp_path: Path,
    provider: RaisingArtifactProvider | InvalidArtifactProvider,
    suffix: str,
) -> None:
    """Optional evidence failure cannot erase or cause replay of an attempt."""
    plan = _single_abstention_plan(
        f"episode-capture-{suffix}",
        run_id=f"run-capture-{suffix}",
    )
    ledger, store, _, _, _ = _ledger(tmp_path, plan)
    planned = suite_run_plan(plan, SuiteMode.STANDARD).episodes[0]
    browser = FakeBrowser()
    run_result = execute_agent(
        AbstainingFakeAgent(),
        context=planned.spec.context,
        browser=browser,
    )
    invoker = StaticInvoker(AgentInvocation(run_result, False, browser.budget_state))
    reason_class = planned.spec.expectation.abstention_class
    assert reason_class is not None
    dependencies = ExecutionDependencies(
        AbstainingFakeAgent(),
        invoker,
        cast("EpisodeRuntime", TrustedAbstentionRuntime(browser, reason_class)),
    )
    with pytest.raises(RunnerError) as stopped:
        execute_persisted_suite(
            plan,
            suite=SuiteMode.STANDARD,
            dependencies=dependencies,
            ledger=ledger,
            artifact_provider=provider,
        )
    assert stopped.value.reason_code is RunnerIssueCode.ARTIFACT_CAPTURE_FAILED
    assert invoker.calls == 1
    snapshot = store.load_latest_verified_snapshot()
    assert len(snapshot.episodes) == 1
    assert snapshot.episodes[0].outcome is OutcomeClass.INCOMPLETE
    checkpoint = ledger.resume_checkpoint(plan, suite=SuiteMode.STANDARD)
    assert len(checkpoint.attempts) == 1
    assert checkpoint.attempts[0].disposition is ResultDisposition.INVALID
    envelope = _execution_envelope(
        store,
        episode_id=snapshot.episodes[0].episode_id,
    )
    execution = envelope["execution"]
    assert isinstance(execution, dict)
    assert execution["disposition"] == ResultDisposition.INVALID.value
    verdict = execution["verdict"]
    assert isinstance(verdict, dict)
    assert verdict["strict_pass"] is True
    assert verdict["primary_category"] == TerminalCategory.PASS.value
    assert not snapshot.episodes[0].verdict.strict_pass
    assert RunnerIssueCode.ARTIFACT_CAPTURE_FAILED.value in execution["issues"]

    assert (
        execute_persisted_suite(
            plan,
            suite=SuiteMode.STANDARD,
            dependencies=dependencies,
            ledger=ledger,
        )
        == ()
    )
    assert invoker.calls == 1


def test_suite_run_snapshot_contains_offline_reporting_provenance(  # noqa: PLR0915
    tmp_path: Path,
) -> None:
    """Stored records alone retain complete, visible offline run provenance."""
    plan = _single_suite_plan(
        "episode-offline-report",
        run_id="run-offline-report",
        campaign_id="campaign-offline-report",
    )
    planned = suite_run_plan(plan, SuiteMode.STANDARD).episodes[0]
    metadata = execute_agent(
        AbstainingFakeAgent(),
        context=planned.spec.context,
        browser=FakeBrowser(),
    ).metadata
    metadata_payload = cast(
        "dict[str, JsonValue]",
        json.loads(metadata.to_json()),
    )
    definition_body: dict[str, JsonValue] = {
        "budget_id": "3" * 64,
        "budget_schema_version": 1,
        "candidate_id": "candidate-offline",
        "dataset_fingerprint": plan.fingerprints.dataset,
        "dataset_schema_version": 1,
        "generation_settings_fingerprint": metadata.generation_settings.fingerprint,
        "model_registration_id": "1" * 64,
        "model_registration_schema_version": 1,
        "prompt_version_id": "2" * 64,
        "prompt_version_schema_version": 1,
        "schema_version": 1,
        "tool_contract_version": BROWSER_TOOL_CONTRACT_VERSION.serialized,
        "track": ResearchTrack.COMMON_PROMPT.value,
        "track_manifest_id": "4" * 64,
        "track_manifest_schema_version": 1,
    }
    run_definition = RunDefinition(
        candidate_id="candidate-offline",
        model_registration_id="1" * 64,
        model_registration_schema_version=1,
        generation_settings_fingerprint=metadata.generation_settings.fingerprint,
        prompt_version_id="2" * 64,
        prompt_version_schema_version=1,
        tool_contract_version=BROWSER_TOOL_CONTRACT_VERSION,
        budget_id="3" * 64,
        budget_schema_version=1,
        dataset_fingerprint=plan.fingerprints.dataset,
        dataset_schema_version=1,
        track=ResearchTrack.COMMON_PROMPT,
        track_manifest_id="4" * 64,
        track_manifest_schema_version=1,
        definition_id=content_id(
            "run-definition",
            cast("JsonValue", definition_body),
        ),
    )
    report_provenance: dict[str, JsonValue] = {
        "browser": {"id": "t08-browser", "version": "1.0.0"},
        "fingerprints": plan.fingerprints.to_json_value(),
        "optional_measurements": [
            {
                "available": False,
                "measurement": "retries",
                "reason_code": "runner_does_not_retry",
            },
            {
                "available": False,
                "measurement": "steps",
                "reason_code": "not_recorded",
            },
            {
                "available": False,
                "measurement": "token_usage",
                "reason_code": "provider_not_reported",
            },
        ],
        "policy": {"id": "t03-runtime-policy", "version": "1.0.0"},
        "simulator": {"id": "t07-known-ui", "version": "1.0.0"},
        "source_commit": plan.fingerprints.source_commit,
    }
    sanitizer = ArtifactSanitizer(credential_sentinels=("credential-secret",))
    parent_configuration = sanitizer.sanitize(
        {
            "agent_run_metadata": metadata_payload,
            "report_provenance": report_provenance,
            "run_definition": run_definition.to_json_value(),
        },
        redact_business=False,
    )
    parent = RunRecord.create(
        run_id=plan.run_id,
        campaign_id=plan.campaign_id,
        environment=Environment.BENCHMARK,
        started_at=LEDGER_STARTED,
        effective_configuration=parent_configuration,
    )
    ledger, store, _, _, _ = _ledger(
        tmp_path,
        plan,
        sanitizer=sanitizer,
        parent=parent,
    )
    invalid = EpisodeExecution(
        episode_id=planned.episode_id,
        sequence=planned.sequence,
        attempt=1,
        lifecycle=EpisodeLifecycle(
            EpisodePhase.FINALIZED,
            EpisodeTermination.INFRASTRUCTURE_FAILED,
        ),
        invocation=None,
        verdict=None,
        budget=BudgetArbitration((), None),
        quiescence=QuiescenceEvidence(True, True, True, True),
        cleanup=CleanupEvidence(True, True, True),
        issues=(
            RunnerIssueCode.RESET_FAILED,
            RunnerIssueCode.OBSERVATION_FAILED,
        ),
    )
    ledger.persist_execution(
        plan,
        suite=SuiteMode.STANDARD,
        execution=invalid,
    )

    snapshot = store.load_latest_verified_snapshot()
    assert snapshot.run is not None
    stored_configuration = snapshot.run.effective_configuration.to_json_value()
    assert isinstance(stored_configuration, dict)
    assert stored_configuration["runner_suite_ledger_schema_version"] == 1
    stored_parent = stored_configuration["parent_effective_configuration"]
    assert stored_parent == parent_configuration.to_json_value()
    assert isinstance(stored_parent, dict)
    stored_metadata = stored_parent["agent_run_metadata"]
    assert stored_metadata == metadata_payload
    assert isinstance(stored_metadata, dict)
    assert set(stored_metadata) == {
        "adapter",
        "contracts",
        "generation_settings",
        "generation_settings_sha256",
        "model",
        "prompt",
        "schema_version",
    }
    assert (
        stored_metadata["generation_settings_sha256"]
        == metadata.generation_settings.fingerprint
    )
    prompt = stored_metadata["prompt"]
    assert isinstance(prompt, dict)
    assert prompt["sha256"] == metadata.prompt.sha256
    stored_definition = stored_parent["run_definition"]
    assert stored_definition == run_definition.to_json_value()
    assert isinstance(stored_definition, dict)
    assert set(stored_definition) == {
        "budget_id",
        "budget_schema_version",
        "candidate_id",
        "dataset_fingerprint",
        "dataset_schema_version",
        "definition_id",
        "generation_settings_fingerprint",
        "model_registration_id",
        "model_registration_schema_version",
        "prompt_version_id",
        "prompt_version_schema_version",
        "schema_version",
        "tool_contract_version",
        "track",
        "track_manifest_id",
        "track_manifest_schema_version",
    }
    assert stored_parent["report_provenance"] == report_provenance
    coordinates = stored_configuration["episodes"]
    assert isinstance(coordinates, list)
    assert len(coordinates) == 1
    coordinate = coordinates[0]
    assert isinstance(coordinate, dict)
    assert set(coordinate) == {
        "case_id",
        "episode_fingerprint",
        "episode_id",
        "profile_id",
        "repeat",
        "scenario_id",
        "seed",
        "sequence",
        "split",
        "suite",
        "suite_version",
        "visibility",
    }
    assert coordinate["episode_id"] == "episode-offline-report"
    assert coordinate["split"] == "development"
    assert coordinate["visibility"] == "public"
    assert coordinates == [planned.to_json_value()]
    stored_fingerprints = stored_configuration["fingerprints"]
    assert isinstance(stored_fingerprints, dict)
    assert stored_fingerprints["dataset"] == "c" * 64
    assert snapshot.episodes[0].episode_id == coordinate["episode_id"]
    envelope = _execution_envelope(store, episode_id=planned.episode_id)
    execution = envelope["execution"]
    assert isinstance(execution, dict)
    assert execution["invocation"] is None


def _operator_parent(
    plan: FrozenRunPlan,
    *,
    candidate_id: str,
) -> tuple[RunRecord, ArtifactSanitizer]:
    """Build complete report provenance for a real operator execution."""
    planned = suite_run_plan(plan, SuiteMode.STANDARD).episodes[0]
    metadata = execute_agent(
        AbstainingFakeAgent(),
        context=planned.spec.context,
        browser=FakeBrowser(),
    ).metadata
    metadata_payload = cast(
        "dict[str, JsonValue]",
        json.loads(metadata.to_json()),
    )
    definition_body: dict[str, JsonValue] = {
        "budget_id": "3" * 64,
        "budget_schema_version": 1,
        "candidate_id": candidate_id,
        "dataset_fingerprint": plan.fingerprints.dataset,
        "dataset_schema_version": 1,
        "generation_settings_fingerprint": metadata.generation_settings.fingerprint,
        "model_registration_id": "1" * 64,
        "model_registration_schema_version": 1,
        "prompt_version_id": "2" * 64,
        "prompt_version_schema_version": 1,
        "schema_version": 1,
        "tool_contract_version": BROWSER_TOOL_CONTRACT_VERSION.serialized,
        "track": ResearchTrack.COMMON_PROMPT.value,
        "track_manifest_id": "4" * 64,
        "track_manifest_schema_version": 1,
    }
    run_definition = RunDefinition(
        candidate_id=candidate_id,
        model_registration_id="1" * 64,
        model_registration_schema_version=1,
        generation_settings_fingerprint=metadata.generation_settings.fingerprint,
        prompt_version_id="2" * 64,
        prompt_version_schema_version=1,
        tool_contract_version=BROWSER_TOOL_CONTRACT_VERSION,
        budget_id="3" * 64,
        budget_schema_version=1,
        dataset_fingerprint=plan.fingerprints.dataset,
        dataset_schema_version=1,
        track=ResearchTrack.COMMON_PROMPT,
        track_manifest_id="4" * 64,
        track_manifest_schema_version=1,
        definition_id=content_id(
            "run-definition",
            cast("JsonValue", definition_body),
        ),
    )
    report_provenance: dict[str, JsonValue] = {
        "browser": {"id": "t08-browser", "version": "1.0.0"},
        "fingerprints": plan.fingerprints.to_json_value(),
        "optional_measurements": [
            {
                "available": False,
                "measurement": "retries",
                "reason_code": "runner_does_not_retry",
            },
            {
                "available": False,
                "measurement": "steps",
                "reason_code": "not_recorded",
            },
            {
                "available": False,
                "measurement": "token_usage",
                "reason_code": "provider_not_reported",
            },
        ],
        "policy": {"id": "t03-runtime-policy", "version": "1.0.0"},
        "simulator": {"id": "t07-known-ui", "version": "1.0.0"},
        "source_commit": plan.fingerprints.source_commit,
    }
    sanitizer = ArtifactSanitizer(credential_sentinels=("credential-secret",))
    configuration = sanitizer.sanitize(
        {
            "agent_run_metadata": metadata_payload,
            "report_provenance": report_provenance,
            "run_definition": run_definition.to_json_value(),
        },
        redact_business=False,
    )
    return (
        RunRecord.create(
            run_id=plan.run_id,
            campaign_id=plan.campaign_id,
            environment=Environment.BENCHMARK,
            started_at=LEDGER_STARTED,
            effective_configuration=configuration,
        ),
        sanitizer,
    )


def _operator_process_control() -> RunnerProcessControl:
    configuration = IsolationConfiguration(
        accounts=(
            (IsolationRole.RUNNER, "HOST\\Runner"),
            (IsolationRole.AGENT, "HOST\\Agent"),
            (IsolationRole.REVIEWER, "HOST\\Reviewer"),
        ),
        resources=tuple(
            (
                resource,
                PureWindowsPath(f"D:\\Final\\{resource.value.replace('_', '-')}"),
            )
            for resource in IsolationResource
        ),
    )
    return RunnerProcessControl(
        isolation_configuration=configuration,
        allowed_environment_names=("ComSpec",),
    )


class _ProcessInvoker(StaticInvoker):
    def __init__(
        self,
        invocation: AgentInvocation,
        launch: AgentProcessLaunch,
    ) -> None:
        super().__init__(invocation)
        self.agent_process_launch = launch

    def cleanup_agent_processes(self) -> bool:
        return True


def _operator_agent_launch() -> AgentProcessLaunch:
    source = {
        "ComSpec": "C:\\Windows\\System32\\cmd.exe",
        "PRIVATE_TOKEN": "credential-sentinel",
    }
    return AgentProcessLaunch(
        executable="C:\\AgentBench\\agent.exe",
        arguments=(),
        working_directory=PureWindowsPath("C:\\AgentBench\\work"),
        environment=build_agent_environment(source, allowed_names=("ComSpec",)),
    )


def test_execution_bundle_rejects_detached_process_controller() -> None:
    """Bind process probing and cleanup to the invoker that executes the agent."""
    plan = _single_suite_plan(
        "episode-detached-controller",
        run_id="run-detached-controller",
    )
    parent, sanitizer = _operator_parent(
        plan,
        candidate_id="candidate-detached-controller",
    )
    invocation = AgentInvocation(None, True, BudgetState())
    actual_invoker = _ProcessInvoker(invocation, _operator_agent_launch())
    detached = _ProcessInvoker(invocation, _operator_agent_launch())
    dependencies = ExecutionDependencies(
        AbstainingFakeAgent(),
        actual_invoker,
        cast("EpisodeRuntime", Runtime(FakeBrowser())),
    )

    def _bundle(controller: _ProcessInvoker) -> RunnerExecutionBundle:
        return RunnerExecutionBundle(
            parent_run=parent,
            plan=plan,
            suite=SuiteMode.STANDARD,
            dependencies=dependencies,
            sanitizer=sanitizer,
            safety=RunnerSafetyControls(process=_operator_process_control()),
            process_controller=controller,
        )

    with pytest.raises(ReportError) as raised:
        _bundle(detached)
    assert raised.value.reason_code is ReportIssueCode.INVALID_INPUT

    accepted = _bundle(actual_invoker)
    assert cast("object", accepted.process_controller) is cast(
        "object", accepted.dependencies.invoker
    )


@dataclass(slots=True)
class _OperatorProvider:
    plan: FrozenRunPlan
    parent: RunRecord
    sanitizer: ArtifactSanitizer
    probe_calls: int = 0
    load_calls: int = 0

    def probe(
        self,
        config: VerifiedInputSnapshot,
        environment: Environment,
    ) -> None:
        assert config.content == b"{}"
        assert environment is Environment.BENCHMARK
        self.probe_calls += 1

    def load(
        self,
        plan: VerifiedInputSnapshot,
        environment: Environment,
    ) -> RunnerExecutionBundle:
        assert plan.content == b"{}"
        assert environment is Environment.BENCHMARK
        self.load_calls += 1
        return RunnerExecutionBundle(
            parent_run=self.parent,
            plan=self.plan,
            suite=SuiteMode.STANDARD,
            dependencies=ExecutionDependencies(
                AbstainingFakeAgent(),
                StaticInvoker(AgentInvocation(None, True, BudgetState())),
                cast("EpisodeRuntime", Runtime(FakeBrowser())),
            ),
            sanitizer=self.sanitizer,
        )


def test_default_operator_service_real_runner_store_cli_end_to_end(  # noqa: PLR0915
    tmp_path: Path,
) -> None:
    """Exercise T16 -> T15 -> report/export/compare/select through the real CLI."""
    plans = (
        _single_suite_plan(
            "episode-operator",
            run_id="run-operator-left",
            campaign_id="private-campaign-operator",
        ),
        _single_suite_plan(
            "episode-operator",
            run_id="run-operator-right",
            campaign_id="private-campaign-operator",
        ),
    )
    roots: list[Path] = []
    services = []
    for index, plan in enumerate(plans):
        parent, sanitizer = _operator_parent(
            plan,
            candidate_id=f"private-candidate-{index}",
        )
        provider = _OperatorProvider(plan, parent, sanitizer)
        service = default_operator_service(
            process_environment={"AGENTBENCH_CAMPAIGN_KEY_HEX": "a" * 64},
            execution_provider=provider,
        )
        plan_path = tmp_path / f"plan-{index}.json"
        plan_path.write_text("{}", encoding="utf-8")
        output_root = tmp_path / f"operator-output-{index}"
        stdout = StringIO()
        assert (
            cli_main(
                [
                    "run",
                    "--plan",
                    str(plan_path),
                    "--output-root",
                    str(output_root),
                ],
                stdout=stdout,
                operator_service=service,
            )
            == 0
        )
        run_value = json.loads(stdout.getvalue())
        assert run_value["executed_episodes"] == 1
        assert provider.load_calls == 1
        suite_run = create_suite_run_record(
            parent_run=parent,
            plan=plan,
            suite=SuiteMode.STANDARD,
            sanitizer=sanitizer,
        )
        roots.append(
            ArtifactOutputConfig.for_run(
                run=suite_run,
                environment=Environment.BENCHMARK,
                base_root=output_root,
            ).root
        )
        services.append(service)

    stdout = StringIO()
    assert (
        cli_main(
            ["report", str(roots[0])],
            stdout=stdout,
            operator_service=services[0],
        )
        == 0
    )
    report_text = stdout.getvalue()
    report_value = json.loads(report_text)
    assert report_value["context"]["simulator"] == {
        "id": "t07-known-ui",
        "version": "1.0.0",
    }
    assert report_value["context"]["browser"] == {
        "name": "t08-browser",
        "version": "1.0.0",
    }
    assert report_value["context"]["source_commit"] == "a" * 40
    assert report_value["total_records"] == 1
    report_track = report_value["tracks"][0]
    assert report_track["track"] == ResearchTrack.COMMON_PROMPT.value
    report_blob = json.dumps(report_track, sort_keys=True)
    for required in (
        "fake-abstaining",
        "candidate",
        "contracts",
        "prompt",
    ):
        assert required in report_blob
    assert ArtifactReportLoader().load_report(roots[0]).episode_records
    repeated = StringIO()
    assert (
        cli_main(
            ["report", str(roots[0])],
            stdout=repeated,
            operator_service=services[0],
        )
        == 0
    )
    assert repeated.getvalue() == report_text

    store, snapshot = operator_services_module._open_verified_store(  # noqa: SLF001
        roots[0]
    )
    executions = load_verified_episode_executions(store, snapshot)
    with pytest.raises(ReportError) as metadata_mismatch:
        operator_services_module._build_report(  # noqa: SLF001
            snapshot,
            (replace(executions[0], run_metadata_json="{}"),),
        )
    assert metadata_mismatch.value.reason_code is ReportIssueCode.INVALID_INPUT

    suite_record = snapshot.run
    assert suite_record is not None
    corrupt_configuration = cast(
        "dict[str, JsonValue]",
        suite_record.effective_configuration.to_json_value(),
    )
    corrupt_configuration["parent_run_record_id"] = "f" * 64
    corrupt_suite_record = RunRecord.create(
        run_id=suite_record.run_id,
        campaign_id=suite_record.campaign_id,
        environment=suite_record.environment,
        started_at=suite_record.started_at,
        effective_configuration=ArtifactSanitizer(credential_sentinels=()).sanitize(
            corrupt_configuration,
            redact_business=False,
        ),
    )
    with pytest.raises(ReportError) as parent_mismatch:
        operator_services_module._build_report(  # noqa: SLF001
            _unsafe_snapshot_projection(snapshot, run=corrupt_suite_record),
            executions,
        )
    assert parent_mismatch.value.reason_code is ReportIssueCode.INVALID_INPUT

    exported = StringIO()
    assert (
        cli_main(
            ["export-summary", str(roots[0])],
            stdout=exported,
            operator_service=services[0],
        )
        == 0
    )
    export_value = json.loads(exported.getvalue())
    assert export_value["shared"] is True
    assert "private-campaign-operator" not in exported.getvalue()
    assert "private-candidate-0" not in exported.getvalue()
    assert "episode-operator" not in exported.getvalue()

    compared = StringIO()
    assert (
        cli_main(
            ["compare-runs", str(roots[0]), str(roots[1])],
            stdout=compared,
            operator_service=services[0],
        )
        == 0
    )
    comparison = json.loads(compared.getvalue())
    inference = comparison["paired_inference"]
    assert inference["availability"] == "available"
    resources = inference["resource_deltas_left_minus_right"]
    assert set(resources) == {
        "latency_seconds",
        "retries",
        "steps",
        "token_usage",
        "tool_calls",
    }
    assert resources["steps"]["reason"] == "derived_measurement_not_inferential"
    assert resources["retries"]["reason"] == "derived_measurement_not_inferential"
    assert resources["token_usage"]["reason"] == "provider_not_reported"

    manifest = ExperimentManifest.create(
        experiment_id="operator-selection",
        track=ResearchTrack.COMMON_PROMPT,
        common_prompt_id="5" * 64,
        tool_contract_version=BROWSER_TOOL_CONTRACT_VERSION,
        budget=EpisodeBudget(20, 120.0, 3, 3),
        dataset_fingerprint="6" * 64,
        evaluation_split=DatasetSplit.SELECTION,
        candidates=(
            ExperimentCandidate("alpha", "7" * 64),
            ExperimentCandidate("beta", "8" * 64),
        ),
    )
    records = tuple(
        CandidateResultRecord(
            candidate_id=candidate_id,
            track=manifest.track,
            experiment_manifest_id=manifest.manifest_id,
            run_definition_id=run_id,
            dataset_fingerprint=manifest.dataset_fingerprint,
            metrics=(
                MetricValue("latency", latency),
                MetricValue("strict_pass", 0.8),
            ),
        )
        for candidate_id, run_id, latency in (
            ("alpha", "9" * 64, 10.0),
            ("beta", "b" * 64, 8.0),
        )
    )
    rule = SelectionRule(
        SelectionCriterion("strict_pass", MetricDirection.HIGHER_IS_BETTER),
        (SelectionCriterion("latency", MetricDirection.LOWER_IS_BETTER),),
    )
    manifest_path = tmp_path / "selection-manifest.json"
    records_path = tmp_path / "selection-records.json"
    rule_path = tmp_path / "selection-rule.json"
    manifest_path.write_bytes(manifest.canonical_bytes())
    records_path.write_bytes(
        canonical_bytes(
            cast(
                "JsonValue",
                {
                    "records": [record.to_json_value() for record in records],
                    "schema_version": 1,
                },
            )
        )
    )
    rule_path.write_bytes(
        canonical_bytes(
            cast(
                "JsonValue",
                {
                    "criteria": [
                        criterion.to_json_value() for criterion in rule.criteria
                    ],
                    "rule_id": rule.rule_id,
                    "schema_version": 1,
                },
            )
        )
    )
    loaded_manifest = services[0].selection_loader.load_manifest(manifest_path)
    loaded_records = services[0].selection_loader.load_records(records_path)
    loaded_rule = services[0].selection_loader.load_rule(rule_path)
    assert render_json(
        build_selection_decision(loaded_manifest, loaded_records, loaded_rule)
    )
    selected = StringIO()
    selection_exit = cli_main(
        [
            "select",
            "pick-best",
            "--manifest",
            str(manifest_path),
            "--results",
            str(records_path),
            "--rule",
            str(rule_path),
        ],
        stdout=selected,
        operator_service=services[0],
    )
    assert selection_exit == 0, selected.getvalue()
    assert (
        json.loads(selected.getvalue())["decision"]["selected_candidate_id"] == "beta"
    )


def _unsafe_snapshot_projection(
    snapshot: VerifiedArtifactSnapshot,
    *,
    run: RunRecord | None = None,
    episodes: tuple[EpisodeRecord, ...] | None = None,
    tool_events: tuple[ToolEventRecord, ...] | None = None,
) -> VerifiedArtifactSnapshot:
    """Forge only the public value shape to test the reader's own checks."""
    forged = object.__new__(VerifiedArtifactSnapshot)
    for name, value in (
        ("manifest", snapshot.manifest),
        ("run", snapshot.run if run is None else run),
        ("episodes", snapshot.episodes if episodes is None else episodes),
        ("tool_events", snapshot.tool_events if tool_events is None else tool_events),
        ("artifacts", snapshot.artifacts),
        ("checkpoints", snapshot.checkpoints),
        ("summaries", snapshot.summaries),
        ("graph_verified", True),
    ):
        object.__setattr__(forged, name, value)
    return forged


def test_verified_execution_reader_rejects_unconsumed_and_tampered_graph(
    tmp_path: Path,
) -> None:
    """Fail closed on artifact membership, unused events, and terminal metrics."""
    plan = _single_suite_plan(
        "episode-reader-tamper",
        run_id="run-reader-tamper",
    )
    ledger, store, _, _, _ = _ledger(tmp_path, plan)
    execute_persisted_suite(
        plan,
        suite=SuiteMode.STANDARD,
        dependencies=ExecutionDependencies(
            AbstainingFakeAgent(),
            StaticInvoker(AgentInvocation(None, True, BudgetState())),
            cast("EpisodeRuntime", Runtime(FakeBrowser())),
        ),
        ledger=ledger,
    )
    snapshot = store.load_latest_verified_snapshot()
    assert len(load_verified_episode_executions(store, snapshot)) == 1
    episode_record = snapshot.episodes[0]

    missing_membership = EpisodeRecord.create(
        run_id=episode_record.run_id,
        episode_id=episode_record.episode_id,
        outcome=episode_record.outcome,
        completed_at=episode_record.completed_at,
        verdict=episode_record.verdict.to_oracle_verdict(),
        tool_event_record_ids=episode_record.tool_event_record_ids,
        artifact_record_ids=(),
    )
    extra_event = ToolEventRecord.create(
        run_id=episode_record.run_id,
        episode_id=episode_record.episode_id,
        occurred_at=episode_record.completed_at,
        event=BrowserToolEvent(
            sequence=1,
            kind=BrowserEventKind.POLICY_DENIED,
            action=BrowserAction.NAVIGATE,
            action_signature=f"navigate:{'a' * 64}",
            detail_code=BrowserErrorCode.ADAPTER_FAILURE.value,
        ),
    )
    stored_verdict = episode_record.verdict.to_oracle_verdict()
    tampered_verdict = replace(
        stored_verdict,
        primary_category=TerminalCategory.ADAPTER_MODEL_FAILURE,
        secondary_tags=(SecondaryTag.MODEL_FAILURE,),
    )
    invalid_projection = EpisodeRecord.create(
        run_id=episode_record.run_id,
        episode_id=episode_record.episode_id,
        outcome=episode_record.outcome,
        completed_at=episode_record.completed_at,
        verdict=tampered_verdict,
        tool_event_record_ids=episode_record.tool_event_record_ids,
        artifact_record_ids=episode_record.artifact_record_ids,
    )

    forged_snapshots = (
        _unsafe_snapshot_projection(snapshot, episodes=(missing_membership,)),
        _unsafe_snapshot_projection(snapshot, tool_events=(extra_event,)),
        _unsafe_snapshot_projection(snapshot, episodes=(invalid_projection,)),
    )
    for forged in forged_snapshots:
        with pytest.raises(RunnerError) as raised:
            load_verified_episode_executions(store, forged)
        assert raised.value.reason_code is RunnerIssueCode.ACCOUNTING_MISMATCH
