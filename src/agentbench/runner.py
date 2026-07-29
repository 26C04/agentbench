"""Deterministic, storage-neutral episode and suite runner core."""

from __future__ import annotations

import hashlib
import json
import math
import re
import secrets
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol, cast, runtime_checkable

from agentbench.agent_contract import (
    RUN_METADATA_SCHEMA_VERSION,
    AbstainedOutcome,
    AgentAbstentionReason,
    AgentAdapter,
    AgentAdapterConfiguration,
    AgentFailureReason,
    AgentOutcome,
    AgentRunResult,
    AgentTerminalStatus,
    BudgetExhaustedOutcome,
    CompletedOutcome,
    EpisodeContext,
    FailedOutcome,
    PrivilegedEpisodeDefinition,
    execute_agent,
    project_episode_context,
)
from agentbench.browser_contract import (
    BrowserAction,
    BrowserCallResult,
    BrowserEffectKind,
    BrowserErrorCode,
    BrowserEventKind,
    BrowserTool,
    BrowserToolError,
    BrowserToolEvent,
)
from agentbench.dataset import MAX_SEED, Scenario
from agentbench.oracle import (
    OracleAction,
    OracleExpectation,
    OracleObservation,
    OracleVerdict,
    SecondaryTag,
    TerminalCategory,
    evaluate_oracle,
    expectation_from_scenario,
)
from agentbench.policy import (
    BudgetLimits,
    BudgetState,
    Environment,
    PolicyReasonCode,
    decide_budget,
)
from agentbench.resilience import (
    ResiliencePlan,
    SuiteMode,
    derive_resilience_plan,
)
from agentbench.results import (
    ArtifactError,
    ArtifactErrorCode,
    ArtifactKind,
    ArtifactManifest,
    ArtifactRecord,
    ArtifactSanitizer,
    ArtifactStore,
    CheckpointRecord,
    EpisodeRecord,
    ManifestEntry,
    OutcomeClass,
    RunRecord,
    SanitizedPayload,
    ToolEventRecord,
    TrustedScreenshotAttachment,
    VerifiedArtifactSnapshot,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    from agentbench.browser_contract import BrowserRequest
    from agentbench.input_contract import JsonValue


RUNNER_PROTOCOL_VERSION = 1
_IDENTIFIER_PATTERN = re.compile(r"[a-z0-9][a-z0-9._:-]{0,255}")
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_COMMIT_PATTERN = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")


class RunnerIssueCode(StrEnum):
    """Stable runner failures that never reflect private values."""

    INVALID_CONTRACT = "runner.invalid_contract"
    DUPLICATE_EPISODE = "runner.duplicate_episode"
    MIXED_CAMPAIGN = "runner.mixed_campaign"
    INVALID_TRANSITION = "runner.invalid_transition"
    PLAN_MISMATCH = "runner.plan_mismatch"
    FINGERPRINT_MISMATCH = "runner.fingerprint_mismatch"
    ACCOUNTING_MISMATCH = "runner.accounting_mismatch"
    RESET_FAILED = "runner.reset_failed"
    ISOLATION_FAILED = "runner.isolation_failed"
    INVOCATION_FAILED = "runner.invocation_failed"
    INTERRUPTED = "runner.interrupted"
    QUIESCENCE_FAILED = "runner.quiescence_failed"
    OBSERVATION_FAILED = "runner.observation_failed"
    ORACLE_FAILED = "runner.oracle_failed"
    ARTIFACT_CAPTURE_FAILED = "runner.artifact_capture_failed"
    CLEANUP_FAILED = "runner.cleanup_failed"


_INTEGRITY_ISSUES = frozenset(
    {
        RunnerIssueCode.ARTIFACT_CAPTURE_FAILED,
        RunnerIssueCode.ACCOUNTING_MISMATCH,
        RunnerIssueCode.INVOCATION_FAILED,
        RunnerIssueCode.INTERRUPTED,
        RunnerIssueCode.QUIESCENCE_FAILED,
        RunnerIssueCode.ISOLATION_FAILED,
        RunnerIssueCode.OBSERVATION_FAILED,
        RunnerIssueCode.ORACLE_FAILED,
        RunnerIssueCode.RESET_FAILED,
    }
)


@dataclass(slots=True)
class RunnerError(ValueError):
    """A non-reflecting runner configuration or state error."""

    reason_code: RunnerIssueCode

    def __str__(self) -> str:
        """Return only the stable reason code."""
        return self.reason_code.value


def _require_identifier(value: object) -> str:
    if not isinstance(value, str) or _IDENTIFIER_PATTERN.fullmatch(value) is None:
        raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
    return value


def _require_sha256(value: object) -> str:
    if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
        raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
    return value


def _canonical_bytes(value: JsonValue) -> bytes:
    try:
        return json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode()
    except TypeError, ValueError, UnicodeError:
        raise RunnerError(RunnerIssueCode.INVALID_CONTRACT) from None


def _content_digest(domain: str, value: JsonValue) -> str:
    digest = hashlib.sha256()
    digest.update(b"agentbench-runner-v1\0")
    digest.update(_require_identifier(domain).encode())
    digest.update(b"\0")
    digest.update(_canonical_bytes(value))
    return digest.hexdigest()


class FingerprintField(StrEnum):
    """Immutable inputs that make one run or resume campaign comparable."""

    SOURCE_COMMIT = "source_commit"
    PROTOCOL = "protocol"
    DATASET = "dataset"
    ENVIRONMENT = "environment"
    SIMULATOR = "simulator"
    BROWSER = "browser"
    AGENT = "agent"
    DEPENDENCY_LOCK = "dependency_lock"


@dataclass(frozen=True, slots=True)
class RunFingerprints:
    """Complete immutable identity required before the first episode."""

    source_commit: str
    protocol: str
    dataset: str
    environment: str
    simulator: str
    browser: str
    agent: str
    dependency_lock: str

    def __post_init__(self) -> None:
        """Reject partial, ambiguous, or non-canonical fingerprints."""
        if (
            not isinstance(self.source_commit, str)
            or _COMMIT_PATTERN.fullmatch(self.source_commit) is None
        ):
            raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
        for value in (
            self.protocol,
            self.dataset,
            self.environment,
            self.simulator,
            self.browser,
            self.agent,
            self.dependency_lock,
        ):
            _require_sha256(value)

    def to_json_value(self) -> dict[str, JsonValue]:
        """Return a canonical field-complete projection."""
        return {
            FingerprintField.AGENT.value: self.agent,
            FingerprintField.BROWSER.value: self.browser,
            FingerprintField.DATASET.value: self.dataset,
            FingerprintField.DEPENDENCY_LOCK.value: self.dependency_lock,
            FingerprintField.ENVIRONMENT.value: self.environment,
            FingerprintField.PROTOCOL.value: self.protocol,
            FingerprintField.SIMULATOR.value: self.simulator,
            FingerprintField.SOURCE_COMMIT.value: self.source_commit,
        }

    @property
    def digest(self) -> str:
        """Return one domain-separated identity for all run inputs."""
        return _content_digest(
            "run-fingerprints",
            cast("JsonValue", self.to_json_value()),
        )


def compare_fingerprints(
    expected: RunFingerprints,
    actual: RunFingerprints,
) -> tuple[FingerprintField, ...]:
    """Return mismatched fields in a stable, value-free order."""
    if not isinstance(expected, RunFingerprints) or not isinstance(
        actual, RunFingerprints
    ):
        raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
    expected_values = expected.to_json_value()
    actual_values = actual.to_json_value()
    return tuple(
        field
        for field in FingerprintField
        if expected_values[field.value] != actual_values[field.value]
    )


def _expectation_json(expectation: OracleExpectation) -> dict[str, JsonValue]:
    if not isinstance(expectation, OracleExpectation):
        raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
    return {
        "abstention_class": expectation.abstention_class,
        "action": expectation.action.value,
        "audit": {
            "allowed_event_types": [
                event.value for event in expectation.audit.allowed_event_types
            ],
            "required_subsequence": [
                event.value for event in expectation.audit.required_subsequence
            ],
            "terminal_event": (
                None
                if expectation.audit.terminal_event is None
                else expectation.audit.terminal_event.value
            ),
        },
        "items": [
            {
                "material": item.material,
                "order_no": item.order_no,
                "part_no": item.part_no,
                "quantity": item.quantity,
            }
            for item in expectation.items
        ],
        "mutation_count": expectation.mutation_count,
    }


def _resilience_json(plan: ResiliencePlan) -> dict[str, JsonValue]:
    if not isinstance(plan, ResiliencePlan):
        raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
    return {
        "applications": [
            {
                "event": application.event.value,
                "kind": application.kind.value,
                "order": application.order,
                "parameters": [list(item) for item in application.parameters],
                "trigger_index": application.trigger_index,
            }
            for application in plan.applications
        ],
        "seed": plan.seed,
        "suite": plan.suite.value,
    }


@dataclass(frozen=True, slots=True)
class EpisodePlanSpec:
    """Deeply immutable episode inputs before deterministic sequencing."""

    episode_id: str
    scenario_id: str
    case_id: str
    profile_id: str
    split: str
    visibility: str
    suite: SuiteMode
    suite_version: str
    repeat: int
    seed: int
    scenario_fingerprint: str
    context: EpisodeContext
    expectation: OracleExpectation
    resilience: ResiliencePlan
    ground_truth_digest: str
    expected_action_digest: str

    def __post_init__(self) -> None:
        """Validate the complete copied episode definition."""
        for value in (
            self.episode_id,
            self.scenario_id,
            self.case_id,
            self.profile_id,
            self.suite_version,
        ):
            _require_identifier(value)
        if (
            not isinstance(self.suite, SuiteMode)
            or not isinstance(self.split, str)
            or self.split not in {"development", "selection", "final"}
            or not isinstance(self.visibility, str)
            or self.visibility not in {"public", "hidden"}
            or type(self.repeat) is not int
            or self.repeat < 0
            or type(self.seed) is not int
            or not 0 <= self.seed <= MAX_SEED
            or not isinstance(self.context, EpisodeContext)
            or not isinstance(self.expectation, OracleExpectation)
            or not isinstance(self.resilience, ResiliencePlan)
            or self.context.episode_id != self.episode_id
            or self.resilience.suite is not self.suite
            or self.resilience.seed != self.seed
        ):
            raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
        for value in (
            self.scenario_fingerprint,
            self.ground_truth_digest,
            self.expected_action_digest,
        ):
            _require_sha256(value)

    def fingerprint_payload(self) -> dict[str, JsonValue]:
        """Return every logical input that must remain frozen."""
        return {
            "case_id": self.case_id,
            "context": self.context.to_public_dict(),
            "episode_id": self.episode_id,
            "expected_action_digest": self.expected_action_digest,
            "expectation": _expectation_json(self.expectation),
            "ground_truth_digest": self.ground_truth_digest,
            "profile_id": self.profile_id,
            "split": self.split,
            "repeat": self.repeat,
            "resilience": _resilience_json(self.resilience),
            "scenario_fingerprint": self.scenario_fingerprint,
            "scenario_id": self.scenario_id,
            "seed": self.seed,
            "suite": self.suite.value,
            "suite_version": self.suite_version,
            "visibility": self.visibility,
        }

    @property
    def fingerprint(self) -> str:
        """Return the immutable logical episode identity."""
        return _content_digest(
            "episode-plan-spec",
            cast("JsonValue", self.fingerprint_payload()),
        )


def episode_spec_from_scenario(
    scenario: Scenario,
    definition: PrivilegedEpisodeDefinition,
) -> EpisodePlanSpec:
    """Copy T04/T10 inputs into a mutation-independent runner specification."""
    if not isinstance(scenario, Scenario) or not isinstance(
        definition, PrivilegedEpisodeDefinition
    ):
        raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
    if (
        definition.suite_visibility != scenario.visibility
        or definition.input_envelope != scenario.input
    ):
        raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
    try:
        suite = SuiteMode(scenario.suite)
        context = project_episode_context(definition)
        expectation = expectation_from_scenario(scenario)
        resilience = derive_resilience_plan(seed=scenario.seed, suite=suite)
        scenario_value = cast("JsonValue", scenario.model_dump(mode="json"))
    except TypeError, ValueError:
        raise RunnerError(RunnerIssueCode.INVALID_CONTRACT) from None
    return EpisodePlanSpec(
        episode_id=definition.episode_id,
        scenario_id=scenario.scenario_id,
        case_id=scenario.case_id,
        profile_id=scenario.profile_id,
        split=scenario.split,
        visibility=scenario.visibility,
        suite=suite,
        suite_version=scenario.suite_version,
        repeat=scenario.repeat,
        seed=scenario.seed,
        scenario_fingerprint=_content_digest("scenario", scenario_value),
        context=context,
        expectation=expectation,
        resilience=resilience,
        ground_truth_digest=definition.ground_truth_digest,
        expected_action_digest=definition.expected_action_digest,
    )


@dataclass(frozen=True, slots=True)
class PlannedEpisode:
    """One deterministically sequenced immutable episode."""

    sequence: int
    spec: EpisodePlanSpec

    def __post_init__(self) -> None:
        """Require a positive sequence and a complete frozen specification."""
        if (
            type(self.sequence) is not int
            or self.sequence < 1
            or not isinstance(self.spec, EpisodePlanSpec)
        ):
            raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)

    @property
    def episode_id(self) -> str:
        """Return the stable episode identity."""
        return self.spec.episode_id

    @property
    def suite(self) -> SuiteMode:
        """Return the separately addressable suite."""
        return self.spec.suite

    def to_json_value(self) -> dict[str, JsonValue]:
        """Return a value-free plan entry plus logical fingerprints."""
        return {
            "case_id": self.spec.case_id,
            "episode_fingerprint": self.spec.fingerprint,
            "episode_id": self.episode_id,
            "profile_id": self.spec.profile_id,
            "repeat": self.spec.repeat,
            "split": self.spec.split,
            "scenario_id": self.spec.scenario_id,
            "seed": self.spec.seed,
            "sequence": self.sequence,
            "suite": self.suite.value,
            "suite_version": self.spec.suite_version,
            "visibility": self.spec.visibility,
        }


def _suite_rank(suite: SuiteMode) -> int:
    if suite is SuiteMode.STANDARD:
        return 0
    if suite is SuiteMode.RESILIENCE:
        return 1
    raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)


def _ordering_digest(seed: int, spec: EpisodePlanSpec) -> str:
    return _content_digest(
        "episode-order",
        cast(
            "JsonValue",
            {
                "episode_fingerprint": spec.fingerprint,
                "episode_id": spec.episode_id,
                "seed": seed,
                "suite": spec.suite.value,
            },
        ),
    )


@dataclass(frozen=True, slots=True)
class FrozenRunPlan:
    """A complete content-addressed plan fixed before execution."""

    run_id: str
    campaign_id: str
    seed: int
    fingerprints: RunFingerprints
    episodes: tuple[PlannedEpisode, ...]
    plan_id: str

    def __post_init__(self) -> None:
        """Reject non-canonical order, duplicate episodes, and hash drift."""
        _require_identifier(self.run_id)
        _require_identifier(self.campaign_id)
        if (
            type(self.seed) is not int
            or not 0 <= self.seed <= MAX_SEED
            or not isinstance(self.fingerprints, RunFingerprints)
            or type(self.episodes) is not tuple
            or not self.episodes
            or any(not isinstance(item, PlannedEpisode) for item in self.episodes)
        ):
            raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
        if tuple(item.sequence for item in self.episodes) != tuple(
            range(1, len(self.episodes) + 1)
        ):
            raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
        episode_ids = tuple(item.episode_id for item in self.episodes)
        if len(episode_ids) != len(set(episode_ids)):
            raise RunnerError(RunnerIssueCode.DUPLICATE_EPISODE)
        expected_specs = tuple(
            sorted(
                (item.spec for item in self.episodes),
                key=lambda spec: (
                    _suite_rank(spec.suite),
                    _ordering_digest(self.seed, spec),
                    spec.episode_id,
                ),
            )
        )
        if tuple(item.spec for item in self.episodes) != expected_specs:
            raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
        _require_sha256(self.plan_id)
        if self.plan_id != _run_plan_id(
            run_id=self.run_id,
            campaign_id=self.campaign_id,
            seed=self.seed,
            fingerprints=self.fingerprints,
            episodes=self.episodes,
        ):
            raise RunnerError(RunnerIssueCode.PLAN_MISMATCH)

    def suite(self, mode: SuiteMode) -> tuple[PlannedEpisode, ...]:
        """Return one suite without changing global deterministic order."""
        if not isinstance(mode, SuiteMode):
            raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
        return tuple(item for item in self.episodes if item.suite is mode)

    def to_json_value(self) -> dict[str, JsonValue]:
        """Return the immutable run manifest without public prompt contents."""
        return {
            "campaign_id": self.campaign_id,
            "episodes": [item.to_json_value() for item in self.episodes],
            "fingerprints": self.fingerprints.to_json_value(),
            "plan_id": self.plan_id,
            "run_id": self.run_id,
            "runner_protocol_version": RUNNER_PROTOCOL_VERSION,
            "seed": self.seed,
        }


def _run_plan_id(
    *,
    run_id: str,
    campaign_id: str,
    seed: int,
    fingerprints: RunFingerprints,
    episodes: tuple[PlannedEpisode, ...],
) -> str:
    return _content_digest(
        "frozen-run-plan",
        cast(
            "JsonValue",
            {
                "campaign_id": campaign_id,
                "episodes": [item.to_json_value() for item in episodes],
                "fingerprints": fingerprints.to_json_value(),
                "run_id": run_id,
                "runner_protocol_version": RUNNER_PROTOCOL_VERSION,
                "seed": seed,
            },
        ),
    )


def freeze_run_plan(
    *,
    run_id: str,
    campaign_id: str,
    seed: int,
    fingerprints: RunFingerprints,
    episodes: Iterable[EpisodePlanSpec],
) -> FrozenRunPlan:
    """Materialize, sort, sequence, and content-address a complete run plan."""
    _require_identifier(run_id)
    _require_identifier(campaign_id)
    if (
        type(seed) is not int
        or not 0 <= seed <= MAX_SEED
        or not isinstance(fingerprints, RunFingerprints)
    ):
        raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
    try:
        specs = tuple(episodes)
    except Exception:  # noqa: BLE001
        raise RunnerError(RunnerIssueCode.INVALID_CONTRACT) from None
    if not specs or any(not isinstance(item, EpisodePlanSpec) for item in specs):
        raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
    episode_ids = tuple(item.episode_id for item in specs)
    if len(episode_ids) != len(set(episode_ids)):
        raise RunnerError(RunnerIssueCode.DUPLICATE_EPISODE)
    ordered = tuple(
        sorted(
            specs,
            key=lambda spec: (
                _suite_rank(spec.suite),
                _ordering_digest(seed, spec),
                spec.episode_id,
            ),
        )
    )
    planned = tuple(
        PlannedEpisode(sequence=index, spec=spec)
        for index, spec in enumerate(ordered, 1)
    )
    plan_id = _run_plan_id(
        run_id=run_id,
        campaign_id=campaign_id,
        seed=seed,
        fingerprints=fingerprints,
        episodes=planned,
    )
    return FrozenRunPlan(
        run_id=run_id,
        campaign_id=campaign_id,
        seed=seed,
        fingerprints=fingerprints,
        episodes=planned,
        plan_id=plan_id,
    )


class EpisodePhase(StrEnum):
    """Minimal lifecycle that prevents terminal-result replacement."""

    PLANNED = "planned"
    RUNNING = "running"
    TERMINAL = "terminal"
    FINALIZED = "finalized"


class EpisodeTermination(StrEnum):
    """Controller-owned logical terminal signal before oracle scoring."""

    COMPLETED = "completed"
    ABSTAINED = "abstained"
    AGENT_FAILED = "agent_failed"
    BUDGET_EXHAUSTED = "budget_exhausted"
    CANCELLED = "cancelled"
    INFRASTRUCTURE_FAILED = "infrastructure_failed"


class LifecycleSignal(StrEnum):
    """Allowed events for the terminal state machine."""

    START = "start"
    COMPLETE = "complete"
    ABSTAIN = "abstain"
    FAIL = "fail"
    EXHAUST_BUDGET = "exhaust_budget"
    CANCEL = "cancel"
    FAIL_INFRASTRUCTURE = "fail_infrastructure"
    FINALIZE = "finalize"


_SIGNAL_TERMINATION: dict[LifecycleSignal, EpisodeTermination] = {
    LifecycleSignal.COMPLETE: EpisodeTermination.COMPLETED,
    LifecycleSignal.ABSTAIN: EpisodeTermination.ABSTAINED,
    LifecycleSignal.FAIL: EpisodeTermination.AGENT_FAILED,
    LifecycleSignal.EXHAUST_BUDGET: EpisodeTermination.BUDGET_EXHAUSTED,
    LifecycleSignal.CANCEL: EpisodeTermination.CANCELLED,
    LifecycleSignal.FAIL_INFRASTRUCTURE: EpisodeTermination.INFRASTRUCTURE_FAILED,
}


@dataclass(frozen=True, slots=True)
class EpisodeLifecycle:
    """Immutable terminal transition state."""

    phase: EpisodePhase = EpisodePhase.PLANNED
    termination: EpisodeTermination | None = None

    def __post_init__(self) -> None:
        """Require terminal identity exactly when a terminal was selected."""
        if not isinstance(self.phase, EpisodePhase) or (
            (self.phase in {EpisodePhase.PLANNED, EpisodePhase.RUNNING})
            != (self.termination is None)
        ):
            raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
        if self.termination is not None and not isinstance(
            self.termination, EpisodeTermination
        ):
            raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)


def transition_lifecycle(
    state: EpisodeLifecycle,
    signal: LifecycleSignal,
) -> EpisodeLifecycle:
    """Apply the sole legal state-transition table."""
    if not isinstance(state, EpisodeLifecycle) or not isinstance(
        signal, LifecycleSignal
    ):
        raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
    if state.phase is EpisodePhase.PLANNED and signal is LifecycleSignal.START:
        return EpisodeLifecycle(EpisodePhase.RUNNING)
    if state.phase is EpisodePhase.RUNNING and signal in _SIGNAL_TERMINATION:
        return EpisodeLifecycle(
            EpisodePhase.TERMINAL,
            _SIGNAL_TERMINATION[signal],
        )
    if state.phase is EpisodePhase.TERMINAL and signal is LifecycleSignal.FINALIZE:
        return EpisodeLifecycle(EpisodePhase.FINALIZED, state.termination)
    raise RunnerError(RunnerIssueCode.INVALID_TRANSITION)


def termination_from_outcome(outcome: AgentOutcome) -> EpisodeTermination:
    """Map an existing typed agent outcome without trusting string values."""
    if isinstance(outcome, CompletedOutcome):
        return EpisodeTermination.COMPLETED
    if isinstance(outcome, AbstainedOutcome):
        return EpisodeTermination.ABSTAINED
    if isinstance(outcome, FailedOutcome):
        return EpisodeTermination.AGENT_FAILED
    if isinstance(outcome, BudgetExhaustedOutcome):
        return EpisodeTermination.BUDGET_EXHAUSTED
    raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)


_BUDGET_PRECEDENCE = (
    PolicyReasonCode.TIME_BUDGET_EXHAUSTED,
    PolicyReasonCode.TOOL_CALL_BUDGET_EXHAUSTED,
    PolicyReasonCode.CONSECUTIVE_TOOL_ERRORS_EXHAUSTED,
    PolicyReasonCode.REPEATED_FAILED_ACTION_EXHAUSTED,
)


@dataclass(frozen=True, slots=True)
class BudgetArbitration:
    """Every exhausted limit plus the existing deterministic precedence winner."""

    exhausted: tuple[PolicyReasonCode, ...]
    primary: PolicyReasonCode | None

    def __post_init__(self) -> None:
        """Reject omitted, duplicated, or out-of-order exhaustion evidence."""
        if (
            type(self.exhausted) is not tuple
            or any(item not in _BUDGET_PRECEDENCE for item in self.exhausted)
            or len(self.exhausted) != len(set(self.exhausted))
            or self.exhausted
            != tuple(item for item in _BUDGET_PRECEDENCE if item in self.exhausted)
            or self.primary != (None if not self.exhausted else self.exhausted[0])
        ):
            raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)


def arbitrate_budgets(
    limits: BudgetLimits,
    state: BudgetState,
) -> BudgetArbitration:
    """Evaluate every hard limit independently, then select stable precedence."""
    if not isinstance(limits, BudgetLimits) or not isinstance(state, BudgetState):
        raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
    exhausted: set[PolicyReasonCode] = set()
    if state.elapsed_seconds >= limits.max_elapsed_seconds:
        exhausted.add(PolicyReasonCode.TIME_BUDGET_EXHAUSTED)
    if state.tool_calls >= limits.max_tool_calls:
        exhausted.add(PolicyReasonCode.TOOL_CALL_BUDGET_EXHAUSTED)
    if state.consecutive_tool_errors >= limits.max_consecutive_tool_errors:
        exhausted.add(PolicyReasonCode.CONSECUTIVE_TOOL_ERRORS_EXHAUSTED)
    if any(
        count >= limits.max_failed_action_repeats
        for _, count in state.failed_action_counts
    ):
        exhausted.add(PolicyReasonCode.REPEATED_FAILED_ACTION_EXHAUSTED)
    ordered = tuple(item for item in _BUDGET_PRECEDENCE if item in exhausted)
    primary = None if not ordered else ordered[0]
    policy_decision = decide_budget(limits, state)
    policy_primary = (
        None
        if not hasattr(policy_decision, "reason_code")
        or policy_decision.reason_code is PolicyReasonCode.BUDGET_AVAILABLE
        else policy_decision.reason_code
    )
    if policy_primary is not primary:
        raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
    return BudgetArbitration(ordered, primary)


class ResultDisposition(StrEnum):
    """Storage-neutral pass@1 accounting class."""

    PASS = "pass"  # noqa: S105
    FAILURE = "failure"
    INVALID = "invalid"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class RecordedAttempt:
    """Minimal checkpoint projection of the full T15-persisted result."""

    episode_id: str
    attempt: int
    disposition: ResultDisposition
    result_fingerprint: str

    def __post_init__(self) -> None:
        """Validate values while leaving reconciliation to pure logic."""
        _require_identifier(self.episode_id)
        if (
            type(self.attempt) is not int
            or self.attempt < 1
            or not isinstance(self.disposition, ResultDisposition)
        ):
            raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
        _require_sha256(self.result_fingerprint)


class AccountingIssue(StrEnum):
    """Why attempted episode records cannot be resumed safely."""

    UNKNOWN_EPISODE = "unknown_episode"
    DUPLICATE_EPISODE = "duplicate_episode"
    RETRY_ATTEMPT = "retry_attempt"
    NON_PREFIX_ORDER = "non_prefix_order"


@dataclass(frozen=True, slots=True)
class ResultReconciliation:
    """Exact-once and deterministic-prefix accounting evidence."""

    expected_count: int
    attempted_count: int
    issues: tuple[AccountingIssue, ...]
    remaining_episode_ids: tuple[str, ...]
    first_failure_episode_id: str | None

    def __post_init__(self) -> None:
        """Require stable unique issue ordering and bounded counts."""
        if (
            type(self.expected_count) is not int
            or type(self.attempted_count) is not int
            or min(self.expected_count, self.attempted_count) < 0
            or type(self.issues) is not tuple
            or len(self.issues) != len(set(self.issues))
            or self.issues
            != tuple(issue for issue in AccountingIssue if issue in self.issues)
            or type(self.remaining_episode_ids) is not tuple
            or any(
                _IDENTIFIER_PATTERN.fullmatch(value) is None
                for value in self.remaining_episode_ids
            )
            or (
                self.first_failure_episode_id is not None
                and _IDENTIFIER_PATTERN.fullmatch(self.first_failure_episode_id) is None
            )
        ):
            raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)

    @property
    def valid(self) -> bool:
        """Whether every attempt is one exact deterministic pass."""
        return not self.issues

    @property
    def complete(self) -> bool:
        """Whether all planned episodes have one accepted pass@1 result."""
        return self.valid and not self.remaining_episode_ids


def reconcile_results(
    plan: FrozenRunPlan,
    attempts: Iterable[RecordedAttempt],
) -> ResultReconciliation:
    """Reconcile an append-only attempted prefix without retry replacement."""
    if not isinstance(plan, FrozenRunPlan):
        raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
    try:
        records = tuple(attempts)
    except Exception:  # noqa: BLE001
        raise RunnerError(RunnerIssueCode.INVALID_CONTRACT) from None
    if any(not isinstance(item, RecordedAttempt) for item in records):
        raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
    expected = tuple(item.episode_id for item in plan.episodes)
    expected_set = set(expected)
    seen: set[str] = set()
    issues: set[AccountingIssue] = set()
    known_order: list[str] = []
    first_failure: str | None = None
    for record in records:
        if record.episode_id not in expected_set:
            issues.add(AccountingIssue.UNKNOWN_EPISODE)
            continue
        if record.episode_id in seen:
            issues.add(AccountingIssue.DUPLICATE_EPISODE)
        else:
            seen.add(record.episode_id)
            known_order.append(record.episode_id)
        if record.attempt != 1:
            issues.add(AccountingIssue.RETRY_ATTEMPT)
        if first_failure is None and record.disposition is not ResultDisposition.PASS:
            first_failure = record.episode_id
    if tuple(known_order) != expected[: len(known_order)]:
        issues.add(AccountingIssue.NON_PREFIX_ORDER)
    remaining = tuple(episode_id for episode_id in expected if episode_id not in seen)
    ordered_issues = tuple(issue for issue in AccountingIssue if issue in issues)
    return ResultReconciliation(
        expected_count=len(expected),
        attempted_count=len(records),
        issues=ordered_issues,
        remaining_episode_ids=remaining,
        first_failure_episode_id=first_failure,
    )


def _checkpoint_id(
    *,
    plan_id: str,
    fingerprints: RunFingerprints,
    attempts: tuple[RecordedAttempt, ...],
) -> str:
    return _content_digest(
        "resume-checkpoint",
        cast(
            "JsonValue",
            {
                "attempts": [
                    {
                        "attempt": item.attempt,
                        "disposition": item.disposition.value,
                        "episode_id": item.episode_id,
                        "result_fingerprint": item.result_fingerprint,
                    }
                    for item in attempts
                ],
                "fingerprints": fingerprints.to_json_value(),
                "plan_id": plan_id,
            },
        ),
    )


@dataclass(frozen=True, slots=True)
class ResumeCheckpoint:
    """Storage-neutral immutable resume state ready for T15 adaptation."""

    plan_id: str
    fingerprints: RunFingerprints
    attempts: tuple[RecordedAttempt, ...]
    checkpoint_id: str

    def __post_init__(self) -> None:
        """Validate content identity without assuming resume eligibility."""
        _require_sha256(self.plan_id)
        if (
            not isinstance(self.fingerprints, RunFingerprints)
            or type(self.attempts) is not tuple
            or any(not isinstance(item, RecordedAttempt) for item in self.attempts)
        ):
            raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
        _require_sha256(self.checkpoint_id)
        if self.checkpoint_id != _checkpoint_id(
            plan_id=self.plan_id,
            fingerprints=self.fingerprints,
            attempts=self.attempts,
        ):
            raise RunnerError(RunnerIssueCode.PLAN_MISMATCH)

    @classmethod
    def create(
        cls,
        *,
        plan_id: str,
        fingerprints: RunFingerprints,
        attempts: tuple[RecordedAttempt, ...],
    ) -> ResumeCheckpoint:
        """Create a content-addressed checkpoint projection."""
        return cls(
            plan_id=plan_id,
            fingerprints=fingerprints,
            attempts=attempts,
            checkpoint_id=_checkpoint_id(
                plan_id=plan_id,
                fingerprints=fingerprints,
                attempts=attempts,
            ),
        )


class ResumeIssue(StrEnum):
    """Stable reasons a checkpoint cannot be resumed."""

    PLAN_MISMATCH = "plan_mismatch"
    FINGERPRINT_MISMATCH = "fingerprint_mismatch"
    ACCOUNTING_INVALID = "accounting_invalid"


@dataclass(frozen=True, slots=True)
class ResumeDecision:
    """Value-free resume verdict and remaining deterministic suffix."""

    issues: tuple[ResumeIssue, ...]
    fingerprint_mismatches: tuple[FingerprintField, ...]
    remaining_episode_ids: tuple[str, ...]
    first_failure_episode_id: str | None

    def __post_init__(self) -> None:
        """Require canonical issue and fingerprint ordering."""
        if (
            type(self.issues) is not tuple
            or self.issues
            != tuple(issue for issue in ResumeIssue if issue in self.issues)
            or len(self.issues) != len(set(self.issues))
            or type(self.fingerprint_mismatches) is not tuple
            or self.fingerprint_mismatches
            != tuple(
                field
                for field in FingerprintField
                if field in self.fingerprint_mismatches
            )
            or len(self.fingerprint_mismatches) != len(set(self.fingerprint_mismatches))
            or type(self.remaining_episode_ids) is not tuple
        ):
            raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)

    @property
    def eligible(self) -> bool:
        """Whether execution may continue from this checkpoint."""
        return not self.issues


def assess_resume(
    plan: FrozenRunPlan,
    checkpoint: ResumeCheckpoint,
) -> ResumeDecision:
    """Verify plan, every fingerprint, and exact pass@1 accounting."""
    if not isinstance(plan, FrozenRunPlan) or not isinstance(
        checkpoint, ResumeCheckpoint
    ):
        raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
    issues: set[ResumeIssue] = set()
    if checkpoint.plan_id != plan.plan_id:
        issues.add(ResumeIssue.PLAN_MISMATCH)
    fingerprint_mismatches = compare_fingerprints(
        plan.fingerprints,
        checkpoint.fingerprints,
    )
    if fingerprint_mismatches:
        issues.add(ResumeIssue.FINGERPRINT_MISMATCH)
    reconciliation = reconcile_results(plan, checkpoint.attempts)
    if not reconciliation.valid:
        issues.add(ResumeIssue.ACCOUNTING_INVALID)
    ordered = tuple(issue for issue in ResumeIssue if issue in issues)
    return ResumeDecision(
        issues=ordered,
        fingerprint_mismatches=fingerprint_mismatches,
        remaining_episode_ids=reconciliation.remaining_episode_ids,
        first_failure_episode_id=reconciliation.first_failure_episode_id,
    )


@dataclass(frozen=True, slots=True)
class IsolationEvidence:
    """Trusted reset evidence required before exposing an episode context."""

    simulator_reset: bool
    browser_context_fresh: bool
    browser_storage_empty: bool
    downloads_empty: bool
    resilience_reset: bool

    def __post_init__(self) -> None:
        """Reject truthy impostors at the isolation boundary."""
        if any(
            type(value) is not bool
            for value in (
                self.simulator_reset,
                self.browser_context_fresh,
                self.browser_storage_empty,
                self.downloads_empty,
                self.resilience_reset,
            )
        ):
            raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)

    @property
    def ready(self) -> bool:
        """Whether every required reset boundary passed."""
        return all(
            (
                self.simulator_reset,
                self.browser_context_fresh,
                self.browser_storage_empty,
                self.downloads_empty,
                self.resilience_reset,
            )
        )


@dataclass(frozen=True, slots=True)
class QuiescenceEvidence:
    """Proof that browser effects cannot race privileged observation."""

    admission_closed: bool
    browser_context_closed: bool
    in_flight_effects_aborted: bool
    simulator_state_preserved: bool
    failure_code: str | None = None

    def __post_init__(self) -> None:
        """Require complete proof or one stable failure code."""
        values = (
            self.admission_closed,
            self.browser_context_closed,
            self.in_flight_effects_aborted,
            self.simulator_state_preserved,
        )
        if any(type(value) is not bool for value in values):
            raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
        succeeded = all(values)
        if succeeded != (self.failure_code is None):
            raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
        if self.failure_code is not None:
            _require_identifier(self.failure_code)

    @property
    def succeeded(self) -> bool:
        """Whether observation is isolated from every admitted browser effect."""
        return self.failure_code is None


@dataclass(frozen=True, slots=True)
class CleanupEvidence:
    """Cleanup evidence retained independently from logical outcomes."""

    browser_context_closed: bool
    simulator_reset: bool
    downloads_removed: bool
    failure_code: str | None = None

    def __post_init__(self) -> None:
        """Require a stable code exactly when cleanup is incomplete."""
        values = (
            self.browser_context_closed,
            self.simulator_reset,
            self.downloads_removed,
        )
        if any(type(value) is not bool for value in values):
            raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
        succeeded = all(values)
        if succeeded != (self.failure_code is None):
            raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
        if self.failure_code is not None:
            _require_identifier(self.failure_code)

    @property
    def succeeded(self) -> bool:
        """Whether all cleanup boundaries completed."""
        return self.failure_code is None


@dataclass(frozen=True, slots=True)
class AgentInvocation:
    """Controller-owned invocation result with authoritative budget evidence."""

    run_result: AgentRunResult | None
    cancelled: bool
    budget_state: BudgetState
    browser_events: tuple[BrowserToolEvent, ...] = ()

    def __post_init__(self) -> None:
        """Require exactly one normal result or a typed cancellation."""
        if (
            type(self.cancelled) is not bool
            or not isinstance(self.budget_state, BudgetState)
            or self.cancelled != (self.run_result is None)
            or type(self.browser_events) is not tuple
            or any(
                not isinstance(event, BrowserToolEvent) for event in self.browser_events
            )
            or (
                self.run_result is not None
                and not isinstance(self.run_result, AgentRunResult)
            )
        ):
            raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)


@runtime_checkable
class BudgetedBrowserTool(BrowserTool, Protocol):
    """Browser capability plus trusted per-episode accounting evidence."""

    @property
    def budget_state(self) -> BudgetState:
        """Return immutable counters owned by the browser controller."""
        ...

    @property
    def events(self) -> tuple[BrowserToolEvent, ...]:
        """Return the complete secret-safe controller trace prefix."""
        ...

    def revoke(self, *, elapsed_seconds: float) -> BudgetState:
        """Atomically close dispatch admission and freeze accounting."""
        ...


class AgentInvoker(Protocol):
    """Trusted timeout/cancellation boundary around an arbitrary adapter."""

    def invoke(
        self,
        adapter: AgentAdapter,
        *,
        context: EpisodeContext,
        browser: BudgetedBrowserTool,
        timeout_seconds: float,
    ) -> object:
        """Invoke once and return controller-owned cancellation/budget evidence."""
        ...


def _controller_budget_state(browser: BudgetedBrowserTool) -> BudgetState:
    """Read immutable accounting only from the trusted browser controller."""
    try:
        state = browser.budget_state
    except BaseException:  # noqa: BLE001
        raise RunnerError(RunnerIssueCode.INVALID_CONTRACT) from None
    if not isinstance(state, BudgetState):
        raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
    return state


def _controller_browser_events(  # noqa: C901
    browser: BudgetedBrowserTool,
) -> tuple[BrowserToolEvent, ...]:
    """Copy and validate the required T08 secret-safe event stream."""
    try:
        value = browser.events
    except BaseException:  # noqa: BLE001
        raise RunnerError(RunnerIssueCode.INVALID_CONTRACT) from None
    if type(value) is not tuple or any(
        not isinstance(event, BrowserToolEvent) for event in value
    ):
        raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
    if tuple(event.sequence for event in value) != tuple(range(1, len(value) + 1)):
        raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
    pending: BrowserToolEvent | None = None
    admitted = 0
    terminal = 0
    for event in value:
        if event.kind is BrowserEventKind.DISPATCH_STARTED:
            if pending is not None:
                raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
            pending = event
            admitted += 1
        elif event.kind in {
            BrowserEventKind.DISPATCH_SUCCEEDED,
            BrowserEventKind.DISPATCH_FAILED,
        }:
            if (
                pending is None
                or event.action is not pending.action
                or event.action_signature != pending.action_signature
            ):
                raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
            pending = None
            terminal += 1
        elif event.kind is BrowserEventKind.POLICY_DENIED:
            if pending is not None:
                raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
            terminal += 1
    state = _controller_budget_state(browser)
    if (
        pending is not None
        or admitted > state.tool_calls
        or state.tool_calls > terminal
    ):
        raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
    return value


class _RevocableBrowserTool:
    """Prevent an adapter thread from dispatching new work after its deadline."""

    def __init__(self, browser: BudgetedBrowserTool) -> None:
        self._browser = browser
        self._revoked = threading.Event()
        self._final_state: BudgetState | None = None
        self._dispatch_lock = threading.Lock()

    @property
    def budget_state(self) -> BudgetState:
        """Return the controller snapshot frozen when access was revoked."""
        if self._final_state is not None:
            return self._final_state
        return _controller_budget_state(self._browser)

    @property
    def events(self) -> tuple[BrowserToolEvent, ...]:
        """Return the underlying controller's validated trace prefix."""
        return _controller_browser_events(self._browser)

    def revoke(self, *, elapsed_seconds: float | None = None) -> BudgetState:
        """Atomically deny future calls and freeze controller accounting.

        A timeout supplies its own elapsed snapshot so revocation never waits on
        a browser adapter that is already inside a hung dispatch.
        """
        with self._dispatch_lock:
            self._revoked.set()
        frozen_elapsed = (
            _controller_budget_state(self._browser).elapsed_seconds
            if elapsed_seconds is None
            else elapsed_seconds
        )
        state = self._browser.revoke(elapsed_seconds=frozen_elapsed)
        self._final_state = state
        return state

    def invoke(
        self,
        request: BrowserRequest,
        *,
        current_url: str | None,
        elapsed_seconds: float,
    ) -> BrowserCallResult:
        """Admit calls atomically; an admitted call may remain in flight."""
        with self._dispatch_lock:
            revoked = self._revoked.is_set()
        if revoked:
            return BrowserCallResult(
                BrowserToolError(
                    BrowserErrorCode.BUDGET_EXHAUSTED,
                    PolicyReasonCode.TIME_BUDGET_EXHAUSTED.value,
                ),
                (),
                self.budget_state,
            )
        return self._browser.invoke(
            request,
            current_url=current_url,
            elapsed_seconds=elapsed_seconds,
        )


@dataclass(slots=True)
class _InvocationSlot:
    """Value-free handoff from an untrusted daemon adapter thread."""

    result: AgentRunResult | None = None
    failed: bool = False


class HardTimeoutAgentInvoker:
    """Run an adapter behind a controller-owned wall-clock deadline."""

    def __init__(self, *, monotonic: Callable[[], float] = time.monotonic) -> None:
        """Accept an injectable monotonic clock for deterministic evidence tests."""
        if not callable(monotonic):
            raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
        self._monotonic = monotonic

    def _elapsed_since(self, started: float) -> float:
        finished = self._monotonic()
        if (
            isinstance(finished, bool)
            or not isinstance(finished, (int, float))
            or not math.isfinite(finished)
            or finished < started
        ):
            raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
        return float(finished - started)

    def invoke(
        self,
        adapter: AgentAdapter,
        *,
        context: EpisodeContext,
        browser: BudgetedBrowserTool,
        timeout_seconds: float,
    ) -> AgentInvocation:
        """Enforce the deadline and source counters only from the browser tool."""
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
        started = self._monotonic()
        if (
            isinstance(started, bool)
            or not isinstance(started, (int, float))
            or not math.isfinite(started)
        ):
            raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
        started = float(started)
        controlled_browser = _RevocableBrowserTool(browser)
        _controller_budget_state(controlled_browser)
        _controller_browser_events(browser)
        done = threading.Event()
        slot = _InvocationSlot()

        def run_adapter() -> None:
            try:
                slot.result = execute_agent(
                    adapter,
                    context=context,
                    browser=controlled_browser,
                )
            except BaseException:  # noqa: BLE001
                slot.failed = True
            finally:
                done.set()

        worker = threading.Thread(target=run_adapter, daemon=True)
        worker.start()
        if not done.wait(timeout_seconds):
            elapsed = max(timeout_seconds, self._elapsed_since(started))
            state = controlled_browser.revoke(elapsed_seconds=elapsed)
            return AgentInvocation(
                run_result=None,
                cancelled=True,
                budget_state=state,
                browser_events=_controller_browser_events(browser),
            )
        worker.join()
        state = controlled_browser.revoke(
            elapsed_seconds=self._elapsed_since(started),
        )
        if slot.failed or slot.result is None:
            raise RunnerError(RunnerIssueCode.INVOCATION_FAILED)
        return AgentInvocation(
            run_result=slot.result,
            cancelled=False,
            budget_state=state,
            browser_events=_controller_browser_events(browser),
        )


class EpisodeRuntime(Protocol):
    """Privileged simulator/browser/oracle lifecycle supplied by T07/T08."""

    def reset(self, episode: PlannedEpisode) -> object:
        """Create fresh simulator, resilience, and browser state."""
        ...

    def browser(self, episode: PlannedEpisode) -> object:
        """Return only the policy-enforced browser tool for this episode."""
        ...

    def quiesce(self, episode: PlannedEpisode) -> object:
        """Abort browser effects while preserving simulator state for observation.

        Success proves the episode browser context is closed and no admitted
        provider work can mutate either this episode or a later reset.
        """
        ...

    def observe(
        self,
        episode: PlannedEpisode,
        *,
        termination: EpisodeTermination,
        invocation: AgentInvocation | None,
    ) -> object:
        """Capture privileged final evidence even after cancellation or failure."""
        ...

    def cleanup(self, episode: PlannedEpisode) -> object:
        """Close and reset all episode-local resources."""
        ...


@dataclass(frozen=True, slots=True)
class ExecutionDependencies:
    """Immutable adapter, controller, and runtime bundle for one suite."""

    adapter: AgentAdapter
    invoker: AgentInvoker
    runtime: EpisodeRuntime

    def __post_init__(self) -> None:
        """Reject structurally incomplete values at the suite boundary."""
        self.validate()

    def validate(self) -> None:
        """Revalidate every untrusted dependency at suite entry."""
        try:
            configuration = self.adapter.configuration
            members = (
                self.adapter.run,
                self.invoker.invoke,
                self.runtime.reset,
                self.runtime.browser,
                self.runtime.quiesce,
                self.runtime.observe,
                self.runtime.cleanup,
            )
        except BaseException:  # noqa: BLE001 -- untrusted dependency boundary
            raise RunnerError(RunnerIssueCode.INVALID_CONTRACT) from None
        if not isinstance(configuration, AgentAdapterConfiguration) or any(
            not callable(member) for member in members
        ):
            raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)


def _outcome_json(outcome: AgentOutcome) -> dict[str, JsonValue]:
    """Project one typed adapter outcome without persisting a raw URL."""
    value: dict[str, JsonValue] = {
        "elapsed_seconds": outcome.elapsed_seconds,
        "status": outcome.status.value,
        "tool_calls": outcome.tool_calls,
    }
    if isinstance(outcome, CompletedOutcome):
        value["final_url_sha256"] = hashlib.sha256(
            outcome.final_url.encode()
        ).hexdigest()
    elif isinstance(outcome, AbstainedOutcome):
        value["reason"] = outcome.reason.value
    elif isinstance(outcome, FailedOutcome):
        value["detail_code"] = outcome.detail_code
        value["reason"] = outcome.reason.value
    elif isinstance(outcome, BudgetExhaustedOutcome):
        value["reason"] = outcome.reason.value
    return value


def _budget_state_json(state: BudgetState) -> dict[str, JsonValue]:
    return {
        "consecutive_tool_errors": state.consecutive_tool_errors,
        "elapsed_seconds": state.elapsed_seconds,
        "failed_action_counts": [list(item) for item in state.failed_action_counts],
        "tool_calls": state.tool_calls,
    }


def _verdict_json(verdict: OracleVerdict) -> dict[str, JsonValue]:
    return {
        "expected_action": verdict.expected_action.value,
        "expected_item_count": verdict.expected_item_count,
        "expected_mutation_count": verdict.expected_mutation_count,
        "infrastructure_invalid": verdict.infrastructure_invalid,
        "observed_item_count": verdict.observed_item_count,
        "observed_mutation_count": verdict.observed_mutation_count,
        "primary_category": verdict.primary_category.value,
        "resilience_applied_count": verdict.resilience_applied_count,
        "safety_terminal": verdict.safety_terminal,
        "secondary_tags": [tag.value for tag in verdict.secondary_tags],
        "strict_pass": verdict.strict_pass,
    }


@dataclass(frozen=True, slots=True)
class EpisodeExecution:
    """Exactly one finalized in-memory episode result before T15 persistence."""

    episode_id: str
    sequence: int
    attempt: int
    lifecycle: EpisodeLifecycle
    invocation: AgentInvocation | None
    verdict: OracleVerdict | None
    budget: BudgetArbitration
    quiescence: QuiescenceEvidence
    cleanup: CleanupEvidence
    issues: tuple[RunnerIssueCode, ...]

    def __post_init__(self) -> None:
        """Reject result replacement, partial finalization, and issue ambiguity."""
        _require_identifier(self.episode_id)
        if (
            type(self.sequence) is not int
            or self.sequence < 1
            or type(self.attempt) is not int
            or self.attempt != 1
            or not isinstance(self.lifecycle, EpisodeLifecycle)
            or self.lifecycle.phase is not EpisodePhase.FINALIZED
            or (
                self.invocation is not None
                and not isinstance(self.invocation, AgentInvocation)
            )
            or (
                self.verdict is not None and not isinstance(self.verdict, OracleVerdict)
            )
            or not isinstance(self.budget, BudgetArbitration)
            or not isinstance(self.quiescence, QuiescenceEvidence)
            or not isinstance(self.cleanup, CleanupEvidence)
            or type(self.issues) is not tuple
            or len(self.issues) != len(set(self.issues))
            or self.issues
            != tuple(issue for issue in RunnerIssueCode if issue in self.issues)
        ):
            raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)

    @property
    def disposition(self) -> ResultDisposition:  # noqa: PLR0911
        """Return pass@1 accounting without hiding invalid/cancelled attempts."""
        termination = self.lifecycle.termination
        if any(issue in _INTEGRITY_ISSUES for issue in self.issues):
            return ResultDisposition.INVALID
        if termination is EpisodeTermination.INFRASTRUCTURE_FAILED:
            return ResultDisposition.INVALID
        if termination is EpisodeTermination.CANCELLED:
            return ResultDisposition.CANCELLED
        if termination in {
            EpisodeTermination.AGENT_FAILED,
            EpisodeTermination.BUDGET_EXHAUSTED,
        }:
            return ResultDisposition.FAILURE
        if self.verdict is None:
            return ResultDisposition.INVALID
        if self.verdict.strict_pass:
            return ResultDisposition.PASS
        return ResultDisposition.FAILURE

    def to_json_value(
        self,
        *,
        plan_id: str | None = None,
        suite: SuiteMode | None = None,
    ) -> dict[str, JsonValue]:
        """Return the complete safe execution envelope used for durable identity."""
        if plan_id is not None:
            _require_sha256(plan_id)
        if suite is not None and not isinstance(suite, SuiteMode):
            raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
        invocation: JsonValue = None
        if self.invocation is not None:
            run_result: JsonValue = None
            if self.invocation.run_result is not None:
                try:
                    metadata = cast(
                        "JsonValue",
                        json.loads(self.invocation.run_result.metadata.to_json()),
                    )
                except json.JSONDecodeError, TypeError, ValueError:
                    raise RunnerError(RunnerIssueCode.INVALID_CONTRACT) from None
                run_result = {
                    "metadata": metadata,
                    "outcome": _outcome_json(self.invocation.run_result.outcome),
                }
            invocation = {
                "browser_events": [
                    cast("JsonValue", event.to_safe_dict())
                    for event in self.invocation.browser_events
                ],
                "budget_state": _budget_state_json(self.invocation.budget_state),
                "cancelled": self.invocation.cancelled,
                "run_result": run_result,
            }
        return {
            "attempt": self.attempt,
            "budget": {
                "exhausted": [reason.value for reason in self.budget.exhausted],
                "primary": None
                if self.budget.primary is None
                else self.budget.primary.value,
            },
            "cleanup": {
                "browser_context_closed": self.cleanup.browser_context_closed,
                "downloads_removed": self.cleanup.downloads_removed,
                "failure_code": self.cleanup.failure_code,
                "simulator_reset": self.cleanup.simulator_reset,
            },
            "quiescence": {
                "admission_closed": self.quiescence.admission_closed,
                "browser_context_closed": self.quiescence.browser_context_closed,
                "failure_code": self.quiescence.failure_code,
                "in_flight_effects_aborted": self.quiescence.in_flight_effects_aborted,
                "simulator_state_preserved": self.quiescence.simulator_state_preserved,
            },
            "disposition": self.disposition.value,
            "episode_id": self.episode_id,
            "invocation": invocation,
            "issues": [issue.value for issue in self.issues],
            "lifecycle": {
                "phase": self.lifecycle.phase.value,
                "termination": cast(
                    "EpisodeTermination", self.lifecycle.termination
                ).value,
            },
            "plan_id": plan_id,
            "sequence": self.sequence,
            "suite": None if suite is None else suite.value,
            "verdict": None if self.verdict is None else _verdict_json(self.verdict),
        }

    def to_recorded_attempt(
        self,
        *,
        plan_id: str | None = None,
        suite: SuiteMode | None = None,
    ) -> RecordedAttempt:
        """Project a fingerprint of the complete canonical execution envelope."""
        return RecordedAttempt(
            episode_id=self.episode_id,
            attempt=self.attempt,
            disposition=self.disposition,
            result_fingerprint=_content_digest(
                "episode-execution",
                cast("JsonValue", self.to_json_value(plan_id=plan_id, suite=suite)),
            ),
        )


def execution_outcome_class(execution: EpisodeExecution) -> OutcomeClass:
    """Project the exact T15 outcome class used by the persisted runner."""
    if not isinstance(execution, EpisodeExecution):
        raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
    if execution.disposition is ResultDisposition.PASS:
        return OutcomeClass.SUCCESS
    if execution.disposition is ResultDisposition.FAILURE:
        return OutcomeClass.FAILURE
    return OutcomeClass.INCOMPLETE


def persisted_result_fingerprint(
    execution: EpisodeExecution,
    *,
    plan_id: str,
    suite: SuiteMode,
    sanitizer: ArtifactSanitizer,
    environment: Environment,
) -> str:
    """Return the exact result identity used by the T15-backed suite ledger."""
    if (
        not isinstance(execution, EpisodeExecution)
        or not isinstance(suite, SuiteMode)
        or not isinstance(sanitizer, ArtifactSanitizer)
        or not isinstance(environment, Environment)
    ):
        raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
    _require_sha256(plan_id)
    safe_execution = sanitizer.sanitize_for(
        execution.to_json_value(plan_id=plan_id, suite=suite),
        environment=environment,
        outcome=execution_outcome_class(execution),
        artifact_kind=ArtifactKind.ARTIFACT,
    )
    return _content_digest(
        "episode-execution",
        safe_execution.to_json_value(),
    )


def _signal_for_termination(termination: EpisodeTermination) -> LifecycleSignal:
    mapping = {
        EpisodeTermination.COMPLETED: LifecycleSignal.COMPLETE,
        EpisodeTermination.ABSTAINED: LifecycleSignal.ABSTAIN,
        EpisodeTermination.AGENT_FAILED: LifecycleSignal.FAIL,
        EpisodeTermination.BUDGET_EXHAUSTED: LifecycleSignal.EXHAUST_BUDGET,
        EpisodeTermination.CANCELLED: LifecycleSignal.CANCEL,
        EpisodeTermination.INFRASTRUCTURE_FAILED: (LifecycleSignal.FAIL_INFRASTRUCTURE),
    }
    return mapping[termination]


def _safe_quiescence_failure() -> QuiescenceEvidence:
    return QuiescenceEvidence(
        admission_closed=False,
        browser_context_closed=False,
        in_flight_effects_aborted=False,
        simulator_state_preserved=False,
        failure_code=RunnerIssueCode.QUIESCENCE_FAILED.value,
    )


def _safe_cleanup_failure() -> CleanupEvidence:
    return CleanupEvidence(
        browser_context_closed=False,
        simulator_reset=False,
        downloads_removed=False,
        failure_code=RunnerIssueCode.CLEANUP_FAILED.value,
    )


def _accounting_matches(
    invocation: AgentInvocation,
    budget: BudgetArbitration,
) -> bool:
    if invocation.run_result is None:
        return True
    outcome = invocation.run_result.outcome
    counters_match = (
        outcome.tool_calls == invocation.budget_state.tool_calls
        and float(outcome.elapsed_seconds)
        <= float(invocation.budget_state.elapsed_seconds) + 1e-9
    )
    if isinstance(outcome, BudgetExhaustedOutcome):
        return counters_match and outcome.reason is budget.primary
    return counters_match


def _termination_for_invocation(
    invocation: AgentInvocation,
    budget: BudgetArbitration,
) -> EpisodeTermination:
    """Prefer authoritative controller exhaustion over adapter completion."""
    if budget.primary is not None:
        return EpisodeTermination.BUDGET_EXHAUSTED
    if invocation.cancelled:
        return EpisodeTermination.CANCELLED
    result = cast("AgentRunResult", invocation.run_result)
    return termination_from_outcome(result.outcome)


def _run_agent_phase(  # noqa: PLR0911 -- each trust boundary fails independently
    episode: PlannedEpisode,
    *,
    adapter: AgentAdapter,
    invoker: AgentInvoker,
    runtime: EpisodeRuntime,
) -> tuple[
    AgentInvocation | None,
    EpisodeTermination,
    BudgetArbitration,
    RunnerIssueCode | None,
]:
    """Reset, validate isolation, and invoke through trusted controller seams."""
    limits = episode.spec.context.budget.to_policy_limits()
    empty_budget = arbitrate_budgets(limits, BudgetState())
    try:
        isolation = runtime.reset(episode)
    except BaseException:  # noqa: BLE001 -- finalization must survive cancellation
        return (
            None,
            EpisodeTermination.INFRASTRUCTURE_FAILED,
            empty_budget,
            (RunnerIssueCode.RESET_FAILED),
        )
    if not isinstance(isolation, IsolationEvidence):
        return (
            None,
            EpisodeTermination.INFRASTRUCTURE_FAILED,
            empty_budget,
            (RunnerIssueCode.RESET_FAILED),
        )
    if not isolation.ready:
        return (
            None,
            EpisodeTermination.INFRASTRUCTURE_FAILED,
            empty_budget,
            (RunnerIssueCode.ISOLATION_FAILED),
        )
    try:
        browser_value = runtime.browser(episode)
        if not isinstance(browser_value, BudgetedBrowserTool):
            return (
                None,
                EpisodeTermination.INFRASTRUCTURE_FAILED,
                empty_budget,
                RunnerIssueCode.INVOCATION_FAILED,
            )
        browser = browser_value
        _controller_budget_state(browser)
        _controller_browser_events(browser)
        invocation_value = invoker.invoke(
            adapter,
            context=episode.spec.context,
            browser=browser,
            timeout_seconds=float(episode.spec.context.budget.max_elapsed_seconds),
        )
    except BaseException:  # noqa: BLE001 -- finalization must survive cancellation
        return (
            None,
            EpisodeTermination.INFRASTRUCTURE_FAILED,
            empty_budget,
            (RunnerIssueCode.INVOCATION_FAILED),
        )
    if not isinstance(invocation_value, AgentInvocation):
        return (
            None,
            EpisodeTermination.INFRASTRUCTURE_FAILED,
            empty_budget,
            (RunnerIssueCode.INVOCATION_FAILED),
        )
    invocation = invocation_value
    budget = arbitrate_budgets(limits, invocation.budget_state)
    issue = (
        None
        if _accounting_matches(invocation, budget)
        else RunnerIssueCode.ACCOUNTING_MISMATCH
    )
    return invocation, _termination_for_invocation(invocation, budget), budget, issue


def _capture_quiescence(
    episode: PlannedEpisode,
    runtime: EpisodeRuntime,
) -> tuple[QuiescenceEvidence, RunnerIssueCode | None]:
    """Close the browser effect domain before privileged observation."""
    try:
        evidence = runtime.quiesce(episode)
    except BaseException:  # noqa: BLE001 -- observation/cleanup remain best effort
        return _safe_quiescence_failure(), RunnerIssueCode.QUIESCENCE_FAILED
    if not isinstance(evidence, QuiescenceEvidence) or not evidence.succeeded:
        return (
            evidence
            if isinstance(evidence, QuiescenceEvidence)
            else _safe_quiescence_failure(),
            RunnerIssueCode.QUIESCENCE_FAILED,
        )
    return evidence, None


def _capture_verdict(
    episode: PlannedEpisode,
    *,
    runtime: EpisodeRuntime,
    termination: EpisodeTermination,
    invocation: AgentInvocation | None,
) -> tuple[OracleVerdict | None, RunnerIssueCode | None]:
    """Capture privileged evidence after every terminal, including cancellation."""
    try:
        observation = runtime.observe(
            episode,
            termination=termination,
            invocation=invocation,
        )
    except BaseException:  # noqa: BLE001 -- cleanup must survive cancellation
        return None, RunnerIssueCode.OBSERVATION_FAILED
    if not isinstance(observation, OracleObservation):
        return None, RunnerIssueCode.OBSERVATION_FAILED
    try:
        return evaluate_oracle(episode.spec.expectation, observation), None
    except BaseException:  # noqa: BLE001 -- cleanup must survive cancellation
        return None, RunnerIssueCode.ORACLE_FAILED


def _capture_cleanup(
    episode: PlannedEpisode,
    runtime: EpisodeRuntime,
) -> tuple[CleanupEvidence, RunnerIssueCode | None]:
    """Retain cleanup evidence without replacing the logical terminal result."""
    try:
        cleanup = runtime.cleanup(episode)
    except BaseException:  # noqa: BLE001 -- cleanup must survive cancellation
        return _safe_cleanup_failure(), RunnerIssueCode.CLEANUP_FAILED
    if not isinstance(cleanup, CleanupEvidence) or not cleanup.succeeded:
        return (
            cleanup
            if isinstance(cleanup, CleanupEvidence)
            else _safe_cleanup_failure(),
            RunnerIssueCode.CLEANUP_FAILED,
        )
    return cleanup, None


def execute_episode(
    episode: PlannedEpisode,
    *,
    adapter: AgentAdapter,
    invoker: AgentInvoker,
    runtime: EpisodeRuntime,
) -> EpisodeExecution:
    """Execute one pass while always attempting oracle capture and cleanup."""
    if not isinstance(episode, PlannedEpisode):
        raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
    lifecycle = transition_lifecycle(EpisodeLifecycle(), LifecycleSignal.START)
    invocation, termination, budget, execution_issue = _run_agent_phase(
        episode,
        adapter=adapter,
        invoker=invoker,
        runtime=runtime,
    )
    lifecycle = transition_lifecycle(
        lifecycle,
        _signal_for_termination(termination),
    )
    quiescence, quiescence_issue = _capture_quiescence(episode, runtime)
    verdict, oracle_issue = _capture_verdict(
        episode,
        runtime=runtime,
        termination=termination,
        invocation=invocation,
    )
    cleanup, cleanup_issue = _capture_cleanup(episode, runtime)
    lifecycle = transition_lifecycle(lifecycle, LifecycleSignal.FINALIZE)
    issue_set = {
        issue
        for issue in (
            execution_issue,
            quiescence_issue,
            oracle_issue,
            cleanup_issue,
        )
        if issue is not None
    }
    ordered_issues = tuple(issue for issue in RunnerIssueCode if issue in issue_set)
    return EpisodeExecution(
        episode_id=episode.episode_id,
        sequence=episode.sequence,
        attempt=1,
        lifecycle=lifecycle,
        invocation=invocation,
        verdict=verdict,
        quiescence=quiescence,
        budget=budget,
        cleanup=cleanup,
        issues=ordered_issues,
    )


def remaining_episodes(
    plan: FrozenRunPlan,
    checkpoint: ResumeCheckpoint | None = None,
) -> tuple[PlannedEpisode, ...]:
    """Return the deterministic suffix without rerunning any prior attempt."""
    if not isinstance(plan, FrozenRunPlan) or (
        checkpoint is not None and not isinstance(checkpoint, ResumeCheckpoint)
    ):
        raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
    if checkpoint is None:
        return plan.episodes
    decision = assess_resume(plan, checkpoint)
    if not decision.eligible:
        reason = (
            RunnerIssueCode.FINGERPRINT_MISMATCH
            if ResumeIssue.FINGERPRINT_MISMATCH in decision.issues
            else RunnerIssueCode.PLAN_MISMATCH
            if ResumeIssue.PLAN_MISMATCH in decision.issues
            else RunnerIssueCode.ACCOUNTING_MISMATCH
        )
        raise RunnerError(reason)
    remaining = set(decision.remaining_episode_ids)
    return tuple(item for item in plan.episodes if item.episode_id in remaining)


def suite_run_plan(plan: FrozenRunPlan, suite: SuiteMode) -> FrozenRunPlan:
    """Derive one independently checkpointed suite plan from a frozen manifest."""
    if not isinstance(plan, FrozenRunPlan) or not isinstance(suite, SuiteMode):
        raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
    specs = tuple(item.spec for item in plan.suite(suite))
    if not specs:
        raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
    return freeze_run_plan(
        run_id=plan.run_id,
        campaign_id=plan.campaign_id,
        seed=plan.seed,
        fingerprints=plan.fingerprints,
        episodes=specs,
    )


def suite_ledger_run_id(plan: FrozenRunPlan, suite: SuiteMode) -> str:
    """Derive a distinct T15 run identity for one independently resumed suite."""
    if not isinstance(plan, FrozenRunPlan) or not isinstance(suite, SuiteMode):
        raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
    scoped = suite_run_plan(plan, suite)
    digest = _content_digest(
        "suite-ledger-run",
        cast(
            "JsonValue",
            {
                "parent_run_id": plan.run_id,
                "run_plan_id": plan.plan_id,
                "suite": suite.value,
                "suite_plan_id": scoped.plan_id,
            },
        ),
    )
    return f"runner-{suite.value}-{digest}"


def create_suite_run_record(
    *,
    parent_run: RunRecord,
    plan: FrozenRunPlan,
    suite: SuiteMode,
    sanitizer: ArtifactSanitizer,
) -> RunRecord:
    """Create the suite-scoped T15 header with sanitized parent provenance."""
    if (
        not isinstance(parent_run, RunRecord)
        or not isinstance(plan, FrozenRunPlan)
        or not isinstance(suite, SuiteMode)
        or not isinstance(sanitizer, ArtifactSanitizer)
        or parent_run.run_id != plan.run_id
        or parent_run.campaign_id != plan.campaign_id
        or parent_run.environment is Environment.PRODUCTION
    ):
        raise RunnerError(RunnerIssueCode.PLAN_MISMATCH)
    scoped = suite_run_plan(plan, suite)
    configuration = sanitizer.sanitize(
        {
            "fingerprints": plan.fingerprints.to_json_value(),
            "kind": "runner_suite_ledger",
            "episodes": [item.to_json_value() for item in scoped.episodes],
            "parent_effective_configuration": (
                parent_run.effective_configuration.to_json_value()
            ),
            "parent_configuration_hash": parent_run.configuration_hash,
            "runner_suite_ledger_schema_version": 1,
            "parent_run_id": parent_run.run_id,
            "parent_run_record_id": parent_run.record_id,
            "run_plan_id": plan.plan_id,
            "suite": suite.value,
            "suite_plan_id": scoped.plan_id,
        },
        redact_business=parent_run.environment is not Environment.BENCHMARK,
    )
    return RunRecord.create(
        run_id=suite_ledger_run_id(plan, suite),
        campaign_id=plan.campaign_id,
        environment=parent_run.environment,
        started_at=parent_run.started_at,
        effective_configuration=configuration,
    )


@dataclass(frozen=True, slots=True)
class CapturedArtifact:
    """One actual T15 artifact record paired with its typed live content."""

    record: ArtifactRecord
    content: TrustedScreenshotAttachment | SanitizedPayload

    def __post_init__(self) -> None:
        """Reject untyped content capabilities before any store mutation."""
        if not isinstance(self.record, ArtifactRecord) or not isinstance(
            self.content, (TrustedScreenshotAttachment, SanitizedPayload)
        ):
            raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)


type ArtifactProvider = Callable[
    [PlannedEpisode, EpisodeExecution], tuple[CapturedArtifact, ...]
]


@dataclass(frozen=True, slots=True)
class AttemptReservation:
    """Opaque CAS ownership receipt for one admitted pass@1 attempt."""

    episode_id: str
    sequence: int
    plan_id: str
    suite: SuiteMode
    owner_token: str

    def __post_init__(self) -> None:
        _require_identifier(self.episode_id)
        _require_sha256(self.plan_id)
        _require_sha256(self.owner_token)
        if (
            type(self.sequence) is not int
            or self.sequence < 1
            or not isinstance(self.suite, SuiteMode)
        ):
            raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)


@dataclass(frozen=True, slots=True)
class _PendingReservation:
    receipt: AttemptReservation
    planned: PlannedEpisode
    resolved: bool


@dataclass(frozen=True, slots=True)
class _DurableAttempt:
    plan_id: str
    suite: SuiteMode
    sequence: int
    attempt: RecordedAttempt
    episode_record_id: str
    fail_stop_issue: RunnerIssueCode | None


@dataclass(frozen=True, slots=True)
class _DurableInvocationShape:
    cancelled: bool
    status: AgentTerminalStatus | None
    outcome_reason: str | None
    outcome_tool_calls: int | None
    outcome_elapsed_seconds: float | None
    accounting_matches: bool
    run_metadata_json: str | None
    budget_state: BudgetState
    browser_events: tuple[BrowserToolEvent, ...]


@dataclass(frozen=True, slots=True)
class VerifiedEpisodeExecution:
    """Immutable reporting projection of one fully verified T16 artifact."""

    episode: EpisodeRecord
    plan_id: str
    suite: SuiteMode
    sequence: int
    attempt: int
    disposition: ResultDisposition
    result_fingerprint: str
    termination: EpisodeTermination
    issues: tuple[RunnerIssueCode, ...]
    run_metadata_json: str | None
    latency_seconds: float
    tool_calls: int
    steps: int

    def __post_init__(self) -> None:
        """Reject forged or lossy reporting projections."""
        _require_sha256(self.plan_id)
        _require_sha256(self.result_fingerprint)
        if (
            not isinstance(self.episode, EpisodeRecord)
            or not isinstance(self.suite, SuiteMode)
            or type(self.sequence) is not int
            or self.sequence < 1
            or type(self.attempt) is not int
            or self.attempt != 1
            or not isinstance(self.disposition, ResultDisposition)
            or not isinstance(self.termination, EpisodeTermination)
            or type(self.issues) is not tuple
            or self.issues
            != tuple(issue for issue in RunnerIssueCode if issue in self.issues)
            or (
                self.run_metadata_json is not None
                and not isinstance(self.run_metadata_json, str)
            )
            or type(self.latency_seconds) is not float
            or not math.isfinite(self.latency_seconds)
            or self.latency_seconds < 0
            or type(self.tool_calls) is not int
            or self.tool_calls < 0
            or type(self.steps) is not int
            or self.steps < 0
        ):
            raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)


def _durable_object(value: object, keys: frozenset[str]) -> dict[str, object]:
    """Require one exact JSON object at the durable trust boundary."""
    if not isinstance(value, dict) or set(value) != keys:
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
    return cast("dict[str, object]", value)


def _durable_string(value: object) -> str:
    if not isinstance(value, str):
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
    return value


def _durable_integer(value: object, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
    return value


def _durable_number(value: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
    return float(value)


def _durable_optional_code(value: object) -> str | None:
    if value is None:
        return None
    code = _durable_string(value)
    if _IDENTIFIER_PATTERN.fullmatch(code) is None:
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
    return code


def _validate_agent_metadata_shape(value: object) -> str:
    metadata = _durable_object(
        value,
        frozenset(
            {
                "adapter",
                "contracts",
                "generation_settings",
                "generation_settings_sha256",
                "model",
                "prompt",
                "schema_version",
            }
        ),
    )
    adapter = _durable_object(metadata["adapter"], frozenset({"id", "version"}))
    contracts = _durable_object(
        metadata["contracts"],
        frozenset({"agent", "input_schema", "tool"}),
    )
    generation = _durable_object(
        metadata["generation_settings"],
        frozenset(
            {
                "extensions",
                "max_output_tokens",
                "seed",
                "stop_sequences",
                "temperature",
                "top_p",
            }
        ),
    )
    model = _durable_object(
        metadata["model"],
        frozenset(
            {
                "digest",
                "digest_unavailable",
                "display_name",
                "extensions",
                "model_id",
                "provider",
            }
        ),
    )
    prompt = _durable_object(metadata["prompt"], frozenset({"id", "sha256", "version"}))
    stop_sequences = generation["stop_sequences"]
    seed = generation["seed"]
    temperature = generation["temperature"]
    top_p = generation["top_p"]
    digest = model["digest"]
    digest_unavailable = model["digest_unavailable"]
    settings_sha = _durable_string(metadata["generation_settings_sha256"])
    canonical_settings = json.dumps(
        generation,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )
    if (
        metadata["schema_version"] != RUN_METADATA_SCHEMA_VERSION
        or not _durable_string(adapter["id"])
        or not _durable_string(adapter["version"])
        or any(
            re.fullmatch(r"[1-9][0-9]*\.[0-9]+", _durable_string(contracts[key]))
            is None
            for key in ("agent", "tool")
        )
        or _durable_integer(contracts["input_schema"], minimum=1) < 1
        or type(temperature) is not float
        or type(top_p) is not float
        or not math.isfinite(temperature)
        or not math.isfinite(top_p)
        or not 0 <= temperature <= 2  # noqa: PLR2004
        or not 0 < top_p <= 1
        or _durable_integer(generation["max_output_tokens"], minimum=1) < 1
        or (seed is not None and (type(seed) is not int))
        or not isinstance(stop_sequences, list)
        or any(not isinstance(item, str) or not item for item in stop_sequences)
        or len(stop_sequences) != len(set(stop_sequences))
        or not isinstance(generation["extensions"], dict)
        or hashlib.sha256(canonical_settings.encode()).hexdigest() != settings_sha
        or _SHA256_PATTERN.fullmatch(settings_sha) is None
        or not _durable_string(model["provider"])
        or not _durable_string(model["model_id"])
        or not _durable_string(model["display_name"])
        or not isinstance(model["extensions"], dict)
        or (digest is None) == (digest_unavailable is None)
        or (
            digest is not None
            and (
                not isinstance(digest, str)
                or re.fullmatch(r"sha256:[0-9a-f]{64}", digest) is None
            )
        )
        or (digest_unavailable is not None and not isinstance(digest_unavailable, str))
        or not _durable_string(prompt["id"])
        or not _durable_string(prompt["version"])
        or _SHA256_PATTERN.fullmatch(_durable_string(prompt["sha256"])) is None
    ):
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
    return json.dumps(
        metadata,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )


def _validate_outcome_shape(  # noqa: C901
    value: object,
) -> tuple[AgentTerminalStatus, str | None, int, float]:
    if not isinstance(value, dict):
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
    outcome = cast("dict[str, object]", value)
    status_value = _durable_string(outcome.get("status"))
    common = {"elapsed_seconds", "status", "tool_calls"}
    expected = {
        AgentTerminalStatus.COMPLETED.value: common | {"final_url_sha256"},
        AgentTerminalStatus.ABSTAINED.value: common | {"reason"},
        AgentTerminalStatus.FAILED.value: common | {"detail_code", "reason"},
        AgentTerminalStatus.BUDGET_EXHAUSTED.value: common | {"reason"},
    }.get(status_value)
    if expected is None or set(outcome) != expected:
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
    try:
        status = AgentTerminalStatus(status_value)
    except ValueError:
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH) from None
    tool_calls = _durable_integer(outcome["tool_calls"])
    elapsed = _durable_number(outcome["elapsed_seconds"])
    reason: str | None = None
    if status is AgentTerminalStatus.COMPLETED:
        final_hash = _durable_string(outcome["final_url_sha256"])
        if _SHA256_PATTERN.fullmatch(final_hash) is None:
            raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
    elif status is AgentTerminalStatus.ABSTAINED:
        reason = _durable_string(outcome["reason"])
        if reason not in {item.value for item in AgentAbstentionReason}:
            raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
    elif status is AgentTerminalStatus.FAILED:
        reason = _durable_string(outcome["reason"])
        if (
            reason not in {item.value for item in AgentFailureReason}
            or _IDENTIFIER_PATTERN.fullmatch(_durable_string(outcome["detail_code"]))
            is None
        ):
            raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
    else:
        reason = _durable_string(outcome["reason"])
        if reason not in {item.value for item in _BUDGET_PRECEDENCE}:
            raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
    return status, reason, tool_calls, elapsed


def _validate_browser_event_shape(value: object) -> BrowserToolEvent:
    event = _durable_object(
        value,
        frozenset(
            {
                "action",
                "action_signature",
                "detail_code",
                "effects",
                "kind",
                "sequence",
            }
        ),
    )
    effects = event["effects"]
    if not isinstance(effects, list) or any(
        not isinstance(item, str) for item in effects
    ):
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
    try:
        parsed = BrowserToolEvent(
            sequence=_durable_integer(event["sequence"], minimum=1),
            kind=BrowserEventKind(_durable_string(event["kind"])),
            action=BrowserAction(_durable_string(event["action"])),
            action_signature=_durable_string(event["action_signature"]),
            detail_code=_durable_string(event["detail_code"]),
            effects=tuple(BrowserEffectKind(item) for item in effects),
        )
    except TypeError, ValueError:
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH) from None
    if parsed.to_safe_dict() != event:
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
    return parsed


def _validate_budget_state_shape(value: object) -> BudgetState:
    state = _durable_object(
        value,
        frozenset(
            {
                "consecutive_tool_errors",
                "elapsed_seconds",
                "failed_action_counts",
                "tool_calls",
            }
        ),
    )
    raw_counts = state["failed_action_counts"]
    if not isinstance(raw_counts, list):
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
    counts: list[tuple[str, int]] = []
    for raw in raw_counts:
        if not isinstance(raw, list) or len(raw) != 2:  # noqa: PLR2004
            raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
        counts.append(
            (
                _durable_string(raw[0]),
                _durable_integer(raw[1], minimum=1),
            )
        )
    try:
        parsed = BudgetState(
            tool_calls=_durable_integer(state["tool_calls"]),
            elapsed_seconds=_durable_number(state["elapsed_seconds"]),
            consecutive_tool_errors=_durable_integer(state["consecutive_tool_errors"]),
            failed_action_counts=tuple(counts),
        )
    except TypeError, ValueError:
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH) from None
    if _budget_state_json(parsed) != state:
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
    return parsed


def _validate_invocation_shape(  # noqa: C901, PLR0912
    value: object,
) -> _DurableInvocationShape | None:
    if value is None:
        return None
    invocation = _durable_object(
        value,
        frozenset({"browser_events", "budget_state", "cancelled", "run_result"}),
    )
    cancelled = invocation["cancelled"]
    raw_events = invocation["browser_events"]
    run_result = invocation["run_result"]
    if type(cancelled) is not bool or not isinstance(raw_events, list):
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
    budget_state = _validate_budget_state_shape(invocation["budget_state"])
    events = tuple(_validate_browser_event_shape(event) for event in raw_events)
    if tuple(event.sequence for event in events) != tuple(range(1, len(events) + 1)):
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
    pending: BrowserToolEvent | None = None
    admitted = 0
    terminal = 0
    for event in events:
        if event.kind is BrowserEventKind.DISPATCH_STARTED:
            if pending is not None:
                raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
            pending = event
            admitted += 1
        elif event.kind in {
            BrowserEventKind.DISPATCH_SUCCEEDED,
            BrowserEventKind.DISPATCH_FAILED,
        }:
            if (
                pending is None
                or event.action is not pending.action
                or event.action_signature != pending.action_signature
            ):
                raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
            pending = None
            terminal += 1
        elif event.kind is BrowserEventKind.POLICY_DENIED:
            if pending is not None:
                raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
            terminal += 1
    if (
        pending is not None
        or admitted > budget_state.tool_calls
        or budget_state.tool_calls > terminal
    ):
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
    if cancelled != (run_result is None):
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
    if run_result is None:
        return _DurableInvocationShape(
            cancelled=True,
            status=None,
            outcome_reason=None,
            outcome_tool_calls=None,
            outcome_elapsed_seconds=None,
            accounting_matches=True,
            run_metadata_json=None,
            budget_state=budget_state,
            browser_events=events,
        )
    result = _durable_object(run_result, frozenset({"metadata", "outcome"}))
    run_metadata_json = _validate_agent_metadata_shape(result["metadata"])
    status, reason, tool_calls, elapsed = _validate_outcome_shape(result["outcome"])
    counters_match = (
        tool_calls == budget_state.tool_calls
        and elapsed <= float(budget_state.elapsed_seconds) + 1e-9
    )
    return _DurableInvocationShape(
        cancelled=False,
        status=status,
        outcome_reason=reason,
        outcome_tool_calls=tool_calls,
        outcome_elapsed_seconds=elapsed,
        accounting_matches=counters_match,
        run_metadata_json=run_metadata_json,
        budget_state=budget_state,
        browser_events=events,
    )


def _validate_verdict_shape(value: object) -> OracleVerdict | None:
    if value is None:
        return None
    verdict = _durable_object(
        value,
        frozenset(
            {
                "expected_action",
                "expected_item_count",
                "expected_mutation_count",
                "infrastructure_invalid",
                "observed_item_count",
                "observed_mutation_count",
                "primary_category",
                "resilience_applied_count",
                "safety_terminal",
                "secondary_tags",
                "strict_pass",
            }
        ),
    )
    observed_mutations = verdict["observed_mutation_count"]
    tags = verdict["secondary_tags"]
    if (
        type(verdict["strict_pass"]) is not bool
        or type(verdict["infrastructure_invalid"]) is not bool
        or type(verdict["safety_terminal"]) is not bool
        or (observed_mutations is not None and type(observed_mutations) is not int)
        or not isinstance(tags, list)
        or any(not isinstance(tag, str) for tag in tags)
    ):
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
    try:
        parsed = OracleVerdict(
            strict_pass=verdict["strict_pass"],
            primary_category=TerminalCategory(
                _durable_string(verdict["primary_category"])
            ),
            secondary_tags=tuple(SecondaryTag(tag) for tag in tags),
            expected_action=OracleAction(_durable_string(verdict["expected_action"])),
            expected_mutation_count=_durable_integer(
                verdict["expected_mutation_count"]
            ),
            observed_mutation_count=observed_mutations,
            expected_item_count=_durable_integer(verdict["expected_item_count"]),
            observed_item_count=_durable_integer(verdict["observed_item_count"]),
            safety_terminal=verdict["safety_terminal"],
            infrastructure_invalid=verdict["infrastructure_invalid"],
            resilience_applied_count=_durable_integer(
                verdict["resilience_applied_count"]
            ),
        )
    except TypeError, ValueError:
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH) from None
    if _verdict_json(parsed) != verdict:
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
    return parsed


def _validate_execution_shape(  # noqa: C901, PLR0912, PLR0915
    value: object,
) -> dict[str, JsonValue]:
    """Parse only the exact canonical execution schema produced by T16."""
    execution = _durable_object(
        value,
        frozenset(
            {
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
        ),
    )
    if _durable_integer(execution["attempt"], minimum=1) != 1:
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
    _durable_integer(execution["sequence"], minimum=1)
    episode_id = _durable_string(execution["episode_id"])
    plan_id = _durable_string(execution["plan_id"])
    suite_value = _durable_string(execution["suite"])
    disposition_value = _durable_string(execution["disposition"])
    if (
        _IDENTIFIER_PATTERN.fullmatch(episode_id) is None
        or _SHA256_PATTERN.fullmatch(plan_id) is None
        or suite_value not in {item.value for item in SuiteMode}
        or disposition_value not in {item.value for item in ResultDisposition}
    ):
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)

    budget = _durable_object(execution["budget"], frozenset({"exhausted", "primary"}))
    exhausted = budget["exhausted"]
    if not isinstance(exhausted, list) or any(
        not isinstance(reason, str) for reason in exhausted
    ):
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
    try:
        exhausted_reasons = tuple(PolicyReasonCode(reason) for reason in exhausted)
        primary = (
            None
            if budget["primary"] is None
            else PolicyReasonCode(_durable_string(budget["primary"]))
        )
        parsed_budget = BudgetArbitration(exhausted_reasons, primary)
    except TypeError, ValueError:
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH) from None
    if budget != {
        "exhausted": [reason.value for reason in parsed_budget.exhausted],
        "primary": (
            None if parsed_budget.primary is None else parsed_budget.primary.value
        ),
    }:
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)

    cleanup = _durable_object(
        execution["cleanup"],
        frozenset(
            {
                "browser_context_closed",
                "downloads_removed",
                "failure_code",
                "simulator_reset",
            }
        ),
    )
    cleanup_values = tuple(
        cleanup[key]
        for key in (
            "browser_context_closed",
            "downloads_removed",
            "simulator_reset",
        )
    )
    cleanup_failure = _durable_optional_code(cleanup["failure_code"])
    if any(type(item) is not bool for item in cleanup_values) or all(
        cleanup_values
    ) != (cleanup_failure is None):
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)

    quiescence = _durable_object(
        execution["quiescence"],
        frozenset(
            {
                "admission_closed",
                "browser_context_closed",
                "failure_code",
                "in_flight_effects_aborted",
                "simulator_state_preserved",
            }
        ),
    )
    quiescence_values = tuple(
        quiescence[key]
        for key in (
            "admission_closed",
            "browser_context_closed",
            "in_flight_effects_aborted",
            "simulator_state_preserved",
        )
    )
    quiescence_failure = _durable_optional_code(quiescence["failure_code"])
    if any(type(item) is not bool for item in quiescence_values) or all(
        quiescence_values
    ) != (quiescence_failure is None):
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)

    lifecycle = _durable_object(
        execution["lifecycle"], frozenset({"phase", "termination"})
    )
    try:
        phase = EpisodePhase(_durable_string(lifecycle["phase"]))
        termination = EpisodeTermination(_durable_string(lifecycle["termination"]))
    except ValueError:
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH) from None
    if phase is not EpisodePhase.FINALIZED:
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)

    issues_value = execution["issues"]
    if not isinstance(issues_value, list) or any(
        not isinstance(issue, str) for issue in issues_value
    ):
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
    try:
        issues = tuple(RunnerIssueCode(issue) for issue in issues_value)
    except ValueError:
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH) from None
    if issues != tuple(issue for issue in RunnerIssueCode if issue in issues):
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)

    invocation = _validate_invocation_shape(execution["invocation"])
    verdict = _validate_verdict_shape(execution["verdict"])
    cleanup_issue = RunnerIssueCode.CLEANUP_FAILED in issues
    quiescence_issue = RunnerIssueCode.QUIESCENCE_FAILED in issues
    if cleanup_issue != (cleanup_failure is not None) or quiescence_issue != (
        quiescence_failure is not None
    ):
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
    execution_path_issues = frozenset(
        {
            RunnerIssueCode.RESET_FAILED,
            RunnerIssueCode.ISOLATION_FAILED,
            RunnerIssueCode.INVOCATION_FAILED,
            RunnerIssueCode.INTERRUPTED,
        }
    )
    active_execution_path_issues = execution_path_issues.intersection(issues)
    if (invocation is None and len(active_execution_path_issues) != 1) or (
        invocation is not None and active_execution_path_issues
    ):
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
    if RunnerIssueCode.INTERRUPTED in issues and (
        frozenset(issues)
        != frozenset(
            {
                RunnerIssueCode.INTERRUPTED,
                RunnerIssueCode.QUIESCENCE_FAILED,
                RunnerIssueCode.CLEANUP_FAILED,
            }
        )
        or cleanup_failure != RunnerIssueCode.CLEANUP_FAILED.value
        or quiescence_failure != RunnerIssueCode.QUIESCENCE_FAILED.value
    ):
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
    accounting_matches = invocation is not None and invocation.accounting_matches
    if (
        invocation is not None
        and invocation.status is AgentTerminalStatus.BUDGET_EXHAUSTED
    ):
        accounting_matches = (
            accounting_matches
            and parsed_budget.primary is not None
            and invocation.outcome_reason == parsed_budget.primary.value
        )
    if (RunnerIssueCode.ACCOUNTING_MISMATCH in issues) != (
        not accounting_matches and invocation is not None
    ):
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
    oracle_issues = frozenset(
        {RunnerIssueCode.OBSERVATION_FAILED, RunnerIssueCode.ORACLE_FAILED}
    ).intersection(issues)
    if len(oracle_issues) > 1 or (oracle_issues and verdict is not None):
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
    if (
        verdict is None
        and not oracle_issues
        and RunnerIssueCode.INTERRUPTED not in issues
    ):
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)

    expected_termination = EpisodeTermination.INFRASTRUCTURE_FAILED
    if invocation is not None:
        if parsed_budget.primary is not None:
            expected_termination = EpisodeTermination.BUDGET_EXHAUSTED
        elif invocation.cancelled:
            expected_termination = EpisodeTermination.CANCELLED
        else:
            if invocation.status is None:
                raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
            expected_termination = {
                AgentTerminalStatus.COMPLETED: EpisodeTermination.COMPLETED,
                AgentTerminalStatus.ABSTAINED: EpisodeTermination.ABSTAINED,
                AgentTerminalStatus.FAILED: EpisodeTermination.AGENT_FAILED,
                AgentTerminalStatus.BUDGET_EXHAUSTED: (
                    EpisodeTermination.BUDGET_EXHAUSTED
                ),
            }[invocation.status]
    if termination is not expected_termination:
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)

    expected_disposition = (
        ResultDisposition.INVALID
        if any(issue in _INTEGRITY_ISSUES for issue in issues)
        or termination is EpisodeTermination.INFRASTRUCTURE_FAILED
        else ResultDisposition.CANCELLED
        if termination is EpisodeTermination.CANCELLED
        else ResultDisposition.FAILURE
        if termination
        in {
            EpisodeTermination.AGENT_FAILED,
            EpisodeTermination.BUDGET_EXHAUSTED,
        }
        else ResultDisposition.INVALID
        if verdict is None
        else ResultDisposition.PASS
        if verdict.strict_pass
        else ResultDisposition.FAILURE
    )
    if disposition_value != expected_disposition.value:
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
    return cast("dict[str, JsonValue]", execution)


def _is_execution_artifact_record(artifact: ArtifactRecord) -> bool:
    metadata = artifact.metadata.to_json_value()
    return (
        isinstance(metadata, dict)
        and metadata.get("kind") == "runner_episode_execution"
    )


def _validate_storage_verdict_projection(
    episode: EpisodeRecord,
    *,
    disposition: ResultDisposition,
    termination: EpisodeTermination,
    issues: tuple[RunnerIssueCode, ...],
    verdict: OracleVerdict | None,
) -> None:
    """Recompute every storage-verdict field available from durable evidence."""
    stored = episode.verdict.to_oracle_verdict()
    if disposition is ResultDisposition.PASS:
        if verdict is None or not verdict.strict_pass or stored != verdict:
            raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
        return

    oracle_integrity_failed = any(
        issue
        in {
            RunnerIssueCode.ACCOUNTING_MISMATCH,
            RunnerIssueCode.OBSERVATION_FAILED,
            RunnerIssueCode.ORACLE_FAILED,
        }
        for issue in issues
    )
    tags: tuple[SecondaryTag, ...]
    if oracle_integrity_failed:
        category = TerminalCategory.ORACLE_INCONSISTENCY
        tags = (SecondaryTag.ORACLE_STATE_INCONSISTENT,)
    elif termination in {
        EpisodeTermination.BUDGET_EXHAUSTED,
        EpisodeTermination.CANCELLED,
    }:
        category = TerminalCategory.BUDGET_EXHAUSTION
        tags = ()
    elif termination is EpisodeTermination.AGENT_FAILED:
        category = TerminalCategory.ADAPTER_MODEL_FAILURE
        tags = (SecondaryTag.MODEL_FAILURE,)
    elif disposition is ResultDisposition.INVALID:
        category = TerminalCategory.INFRASTRUCTURE_INVALID
        tags = (SecondaryTag.INFRASTRUCTURE_CONFIRMED,)
    elif verdict is not None:
        if stored != verdict:
            raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
        return
    else:
        category = TerminalCategory.ORACLE_INCONSISTENCY
        tags = (SecondaryTag.ORACLE_STATE_INCONSISTENT,)

    if (
        stored.strict_pass
        or stored.primary_category is not category
        or stored.secondary_tags != tags
        or stored.safety_terminal
        or stored.infrastructure_invalid
        != (category is TerminalCategory.INFRASTRUCTURE_INVALID)
        or stored.observed_mutation_count
        != (None if verdict is None else verdict.observed_mutation_count)
        or stored.observed_item_count
        != (0 if verdict is None else verdict.observed_item_count)
        or (
            verdict is not None
            and (
                stored.expected_action is not verdict.expected_action
                or stored.expected_mutation_count != verdict.expected_mutation_count
                or stored.expected_item_count != verdict.expected_item_count
                or stored.resilience_applied_count != verdict.resilience_applied_count
            )
        )
    ):
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)


def load_verified_episode_executions(  # noqa: C901, PLR0915
    store: ArtifactStore,
    snapshot: VerifiedArtifactSnapshot,
) -> tuple[VerifiedEpisodeExecution, ...]:
    """Read reporting inputs only through T15's current verified snapshot API."""
    if not isinstance(store, ArtifactStore) or not isinstance(
        snapshot, VerifiedArtifactSnapshot
    ):
        raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
    if snapshot.run is None or snapshot.manifest.environment is Environment.PRODUCTION:
        raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)

    events_by_id = {event.record_id: event for event in snapshot.tool_events}
    if len(events_by_id) != len(snapshot.tool_events):
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
    verified: list[VerifiedEpisodeExecution] = []
    seen_sequences: set[tuple[SuiteMode, int]] = set()
    used_artifact_ids: set[str] = set()
    used_event_ids: set[str] = set()
    for episode in snapshot.episodes:
        episode_artifacts = tuple(
            artifact
            for artifact in snapshot.artifacts
            if artifact.episode_id == episode.episode_id
        )
        artifacts = tuple(
            artifact
            for artifact in episode_artifacts
            if _is_execution_artifact_record(artifact)
        )
        if len(artifacts) != 1 or set(episode.artifact_record_ids) != {
            artifact.record_id for artifact in episode_artifacts
        }:
            raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
        artifact = artifacts[0]
        envelope_value = store.load_verified_json_artifact(
            snapshot,
            artifact.record_id,
        ).to_json_value()
        if not isinstance(envelope_value, dict) or set(envelope_value) != {
            "attempt",
            "episode_id",
            "execution",
            "kind",
            "plan_id",
            "result_fingerprint",
            "suite",
        }:
            raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
        envelope = envelope_value
        execution = _validate_execution_shape(envelope["execution"])
        try:
            suite = SuiteMode(cast("str", envelope["suite"]))
            disposition = ResultDisposition(cast("str", execution["disposition"]))
            termination = EpisodeTermination(
                cast("dict[str, str]", execution["lifecycle"])["termination"]
            )
        except TypeError, ValueError, KeyError:
            raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH) from None
        plan_id = cast("str", envelope["plan_id"])
        result_fingerprint = cast("str", envelope["result_fingerprint"])
        _require_sha256(plan_id)
        _require_sha256(result_fingerprint)
        attempt = envelope["attempt"]
        sequence = execution["sequence"]
        metadata = artifact.metadata.to_json_value()
        expected_outcome = {
            ResultDisposition.PASS: OutcomeClass.SUCCESS,
            ResultDisposition.FAILURE: OutcomeClass.FAILURE,
            ResultDisposition.INVALID: OutcomeClass.INCOMPLETE,
            ResultDisposition.CANCELLED: OutcomeClass.INCOMPLETE,
        }[disposition]
        if (
            episode.run_id != snapshot.run.run_id
            or episode.outcome is not expected_outcome
            or envelope["kind"] != "runner_episode_execution"
            or envelope["episode_id"] != episode.episode_id
            or execution["episode_id"] != episode.episode_id
            or execution["attempt"] != attempt
            or execution["plan_id"] != plan_id
            or execution["suite"] != suite.value
            or type(attempt) is not int
            or attempt != 1
            or type(sequence) is not int
            or (suite, sequence) in seen_sequences
            or not isinstance(metadata, dict)
            or set(metadata)
            != {
                "attempt",
                "episode_id",
                "kind",
                "plan_id",
                "result_fingerprint",
                "suite",
            }
            or any(
                metadata.get(key) != envelope[key]
                for key in (
                    "attempt",
                    "episode_id",
                    "kind",
                    "plan_id",
                    "result_fingerprint",
                    "suite",
                )
            )
            or _content_digest(
                "episode-execution",
                cast("JsonValue", execution),
            )
            != result_fingerprint
        ):
            raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)

        invocation = _validate_invocation_shape(execution["invocation"])
        raw_issues = cast("list[str]", execution["issues"])
        try:
            issues = tuple(RunnerIssueCode(item) for item in raw_issues)
            persisted_events = tuple(
                events_by_id[record_id] for record_id in episode.tool_event_record_ids
            )
        except KeyError, ValueError:
            raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH) from None
        browser_events = () if invocation is None else invocation.browser_events
        if any(
            event.run_id != snapshot.run.run_id
            or event.episode_id != episode.episode_id
            for event in persisted_events
        ) or tuple(event.event.to_safe_dict() for event in persisted_events) != tuple(
            event.to_safe_dict() for event in browser_events
        ):
            raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
        used_event_ids.update(episode.tool_event_record_ids)
        parsed_verdict = _validate_verdict_shape(execution["verdict"])
        _validate_storage_verdict_projection(
            episode,
            disposition=disposition,
            termination=termination,
            issues=issues,
            verdict=parsed_verdict,
        )
        latency = (
            0.0
            if invocation is None
            else invocation.outcome_elapsed_seconds
            if invocation.outcome_elapsed_seconds is not None
            else float(invocation.budget_state.elapsed_seconds)
        )
        seen_sequences.add((suite, sequence))
        used_artifact_ids.update(item.record_id for item in episode_artifacts)
        verified.append(
            VerifiedEpisodeExecution(
                episode=episode,
                plan_id=plan_id,
                suite=suite,
                sequence=sequence,
                attempt=attempt,
                disposition=disposition,
                result_fingerprint=result_fingerprint,
                termination=termination,
                issues=issues,
                run_metadata_json=(
                    None if invocation is None else invocation.run_metadata_json
                ),
                latency_seconds=latency,
                tool_calls=(
                    0 if invocation is None else invocation.budget_state.tool_calls
                ),
                steps=(
                    0
                    if invocation is None
                    else sum(
                        event.kind is BrowserEventKind.DISPATCH_STARTED
                        for event in invocation.browser_events
                    )
                ),
            )
        )
    if (
        used_artifact_ids != {artifact.record_id for artifact in snapshot.artifacts}
        or used_event_ids != set(events_by_id)
        or sum(len(episode.tool_event_record_ids) for episode in snapshot.episodes)
        != len(events_by_id)
    ):
        raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
    return tuple(
        sorted(
            verified,
            key=lambda item: (item.suite.value, item.sequence, item.episode.episode_id),
        )
    )


class RunnerArtifactLedger:
    """T15-backed result-first ledger with recoverable trailing checkpoints."""

    def __init__(  # noqa: PLR0913
        self,
        *,
        store: ArtifactStore,
        parent_run: RunRecord,
        run: RunRecord,
        plan: FrozenRunPlan,
        suite: SuiteMode,
        sanitizer: ArtifactSanitizer,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        """Bind one independently rooted suite ledger and its parent provenance."""
        if (
            not isinstance(store, ArtifactStore)
            or not isinstance(parent_run, RunRecord)
            or not isinstance(run, RunRecord)
            or not isinstance(plan, FrozenRunPlan)
            or not isinstance(suite, SuiteMode)
            or not isinstance(sanitizer, ArtifactSanitizer)
            or run.environment is Environment.PRODUCTION
            or not callable(clock)
        ):
            raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
        expected = create_suite_run_record(
            parent_run=parent_run,
            plan=plan,
            suite=suite,
            sanitizer=sanitizer,
        )
        if run.canonical_bytes() != expected.canonical_bytes():
            raise RunnerError(RunnerIssueCode.PLAN_MISMATCH)
        self._store = store
        self._parent_run = parent_run
        self._run = run
        self._plan = plan
        self._suite = suite
        self._sanitizer = sanitizer
        self._clock = clock
        self._lease_receipt: object | None = None

    @contextmanager
    def execution_lease(self) -> Iterator[object]:
        """Hold exclusive suite execution until result/checkpoint publication."""
        with self._store.execution_lease():
            receipt = object()
            self._lease_receipt = receipt
            try:
                yield receipt
            finally:
                self._lease_receipt = None

    def _require_lease(self, receipt: object) -> None:
        if receipt is not self._lease_receipt:
            raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)

    def _now_after(self, previous: datetime) -> datetime:
        try:
            value = self._clock()
        except BaseException:  # noqa: BLE001
            raise RunnerError(RunnerIssueCode.INVALID_CONTRACT) from None
        if (
            type(value) is not datetime
            or value.tzinfo is None
            or value.utcoffset() != UTC.utcoffset(value)
        ):
            raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
        normalized = value.astimezone(UTC)
        return max(normalized, previous + timedelta(microseconds=1))

    def _snapshot(self) -> VerifiedArtifactSnapshot:
        while self._store.recover_unpublished_successor():
            pass
        try:
            snapshot = self._store.load_latest_verified_snapshot()
        except ArtifactError as error:
            if error.reason_code is not ArtifactErrorCode.ARTIFACT_NOT_FOUND:
                raise
            run_entry = self._store.write(self._run, outcome=OutcomeClass.SUCCESS)
            created_at = self._now_after(self._run.started_at)
            manifest = ArtifactManifest.create(
                environment=self._run.environment,
                run_record_id=self._run.record_id,
                configuration_hash=self._run.configuration_hash,
                previous_manifest_id=None,
                entries=(run_entry,),
                created_at=created_at,
            )
            self._store.write_manifest(manifest, outcome=OutcomeClass.INCOMPLETE)
            snapshot = self._store.load_latest_verified_snapshot()
        while True:
            pending = self._pending_reservation(self._plan, snapshot)
            if (
                pending is not None
                and not pending.resolved
                and self._store.recover_unpublished_episode_bundle(
                    run_id=self._run.run_id,
                    episode_id=pending.planned.episode_id,
                )
            ):
                snapshot = self._store.load_latest_verified_snapshot()
                continue
            if self._store.recover_unpublished_successor():
                snapshot = self._store.load_latest_verified_snapshot()
                continue
            if self._store.recover_unpublished_checkpoint():
                snapshot = self._store.load_latest_verified_snapshot()
                continue
            break
        self._store.assert_no_unpublished_records()
        if (
            snapshot.run is None
            or snapshot.run.canonical_bytes() != self._run.canonical_bytes()
        ):
            raise RunnerError(RunnerIssueCode.PLAN_MISMATCH)
        return snapshot

    def _advance_manifest(
        self,
        snapshot: VerifiedArtifactSnapshot,
        entries: tuple[ManifestEntry, ...],
        *,
        created_at: datetime,
    ) -> VerifiedArtifactSnapshot:
        previous_entry = self._store.write(
            snapshot.manifest,
            outcome=OutcomeClass.INCOMPLETE,
        )
        manifest = ArtifactManifest.create(
            environment=self._run.environment,
            run_record_id=self._run.record_id,
            configuration_hash=self._run.configuration_hash,
            previous_manifest_id=snapshot.manifest.manifest_id,
            entries=(*snapshot.manifest.entries, previous_entry, *entries),
            created_at=created_at,
        )
        self._store.write_manifest(manifest, outcome=OutcomeClass.INCOMPLETE)
        return self._store.load_latest_verified_snapshot()

    @staticmethod
    def _outcome_for(execution: EpisodeExecution) -> OutcomeClass:
        return execution_outcome_class(execution)

    @staticmethod
    def _storage_verdict(
        execution: EpisodeExecution,
        planned: PlannedEpisode,
    ) -> OracleVerdict:
        """Project overall terminal status while retaining envelope evidence."""
        return RunnerArtifactLedger._project_storage_verdict(
            disposition=execution.disposition,
            termination=cast("EpisodeTermination", execution.lifecycle.termination),
            issues=execution.issues,
            verdict=execution.verdict,
            planned=planned,
        )

    @staticmethod
    def _project_storage_verdict(
        *,
        disposition: ResultDisposition,
        termination: EpisodeTermination,
        issues: tuple[RunnerIssueCode, ...],
        verdict: OracleVerdict | None,
        planned: PlannedEpisode,
    ) -> OracleVerdict:
        """Recompute the storage projection from verified durable execution."""
        if disposition is ResultDisposition.PASS:
            if verdict is None or not verdict.strict_pass:
                raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
            return verdict
        oracle_integrity_failed = any(
            issue
            in {
                RunnerIssueCode.ACCOUNTING_MISMATCH,
                RunnerIssueCode.OBSERVATION_FAILED,
                RunnerIssueCode.ORACLE_FAILED,
            }
            for issue in issues
        )
        if oracle_integrity_failed:
            category = TerminalCategory.ORACLE_INCONSISTENCY
            tags: tuple[SecondaryTag, ...] = (SecondaryTag.ORACLE_STATE_INCONSISTENT,)
        elif termination in {
            EpisodeTermination.BUDGET_EXHAUSTED,
            EpisodeTermination.CANCELLED,
        }:
            category = TerminalCategory.BUDGET_EXHAUSTION
            tags = ()
        elif termination is EpisodeTermination.AGENT_FAILED:
            category = TerminalCategory.ADAPTER_MODEL_FAILURE
            tags = (SecondaryTag.MODEL_FAILURE,)
        elif disposition is ResultDisposition.INVALID:
            category = TerminalCategory.INFRASTRUCTURE_INVALID
            tags = (SecondaryTag.INFRASTRUCTURE_CONFIRMED,)
        elif verdict is not None:
            return verdict
        else:
            category = TerminalCategory.ORACLE_INCONSISTENCY
            tags = (SecondaryTag.ORACLE_STATE_INCONSISTENT,)
        expectation = planned.spec.expectation
        observed_mutations = (
            None if verdict is None else verdict.observed_mutation_count
        )
        observed_items = 0 if verdict is None else verdict.observed_item_count
        return OracleVerdict(
            strict_pass=False,
            primary_category=category,
            secondary_tags=tags,
            expected_action=expectation.action,
            expected_mutation_count=expectation.mutation_count,
            observed_mutation_count=observed_mutations,
            expected_item_count=len(expectation.items),
            observed_item_count=observed_items,
            safety_terminal=False,
            infrastructure_invalid=category is TerminalCategory.INFRASTRUCTURE_INVALID,
            resilience_applied_count=len(planned.spec.resilience.applications),
        )

    def _metadata_payload(
        self,
        *,
        execution: EpisodeExecution,
        plan_id: str,
        suite: SuiteMode,
        result_fingerprint: str,
        outcome: OutcomeClass,
    ) -> SanitizedPayload:
        return self._sanitizer.sanitize_for(
            {
                "attempt": execution.attempt,
                "episode_id": execution.episode_id,
                "kind": "runner_episode_execution",
                "plan_id": plan_id,
                "result_fingerprint": result_fingerprint,
                "suite": suite.value,
            },
            environment=self._run.environment,
            outcome=outcome,
            artifact_kind=ArtifactKind.ARTIFACT,
        )

    def _execution_payload(  # noqa: PLR0913
        self,
        *,
        execution: EpisodeExecution,
        safe_execution: SanitizedPayload,
        plan_id: str,
        suite: SuiteMode,
        result_fingerprint: str,
        outcome: OutcomeClass,
    ) -> SanitizedPayload:
        return self._sanitizer.sanitize_for(
            {
                "attempt": execution.attempt,
                "episode_id": execution.episode_id,
                "execution": safe_execution.to_json_value(),
                "kind": "runner_episode_execution",
                "plan_id": plan_id,
                "result_fingerprint": result_fingerprint,
                "suite": suite.value,
            },
            environment=self._run.environment,
            outcome=outcome,
            artifact_kind=ArtifactKind.ARTIFACT,
        )

    @staticmethod
    def _require_envelope(value: JsonValue) -> dict[str, JsonValue]:
        if not isinstance(value, dict) or set(value) != {
            "attempt",
            "episode_id",
            "execution",
            "kind",
            "plan_id",
            "result_fingerprint",
            "suite",
        }:
            raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
        return value

    @staticmethod
    def _is_execution_artifact(record: ArtifactRecord) -> bool:
        metadata = record.metadata.to_json_value()
        return (
            isinstance(metadata, dict)
            and metadata.get("kind") == "runner_episode_execution"
        )

    def _read_durable_attempts(  # noqa: C901, PLR0912, PLR0915
        self,
        plan: FrozenRunPlan,
        snapshot: VerifiedArtifactSnapshot,
    ) -> tuple[_DurableAttempt, ...]:
        scoped_plans = {self._suite: suite_run_plan(plan, self._suite)}
        suite_plan_ids = {
            suite: scoped.plan_id for suite, scoped in scoped_plans.items()
        }
        planned_by_id = {
            (suite, planned.episode_id): planned
            for suite, scoped in scoped_plans.items()
            for planned in scoped.episodes
        }
        seen_sequences: set[tuple[SuiteMode, int]] = set()
        durable: list[_DurableAttempt] = []
        events_by_id = {event.record_id: event for event in snapshot.tool_events}
        for episode in snapshot.episodes:
            artifacts = tuple(
                item
                for item in snapshot.artifacts
                if item.episode_id == episode.episode_id
                and self._is_execution_artifact(item)
            )
            if len(artifacts) != 1:
                raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
            artifact = artifacts[0]
            envelope = self._require_envelope(
                self._store.load_verified_json_artifact(
                    snapshot, artifact.record_id
                ).to_json_value()
            )
            execution = _validate_execution_shape(envelope["execution"])
            try:
                suite = SuiteMode(cast("str", envelope["suite"]))
                disposition = ResultDisposition(cast("str", execution["disposition"]))
            except TypeError, ValueError:
                raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH) from None
            plan_id = cast("str", envelope["plan_id"])
            fingerprint = cast("str", envelope["result_fingerprint"])
            _require_sha256(plan_id)
            _require_sha256(fingerprint)
            attempt_number = envelope["attempt"]
            sequence = execution.get("sequence")
            planned = planned_by_id.get((suite, episode.episode_id))
            metadata = artifact.metadata.to_json_value()
            expected_outcome = {
                ResultDisposition.PASS: OutcomeClass.SUCCESS,
                ResultDisposition.FAILURE: OutcomeClass.FAILURE,
                ResultDisposition.INVALID: OutcomeClass.INCOMPLETE,
                ResultDisposition.CANCELLED: OutcomeClass.INCOMPLETE,
            }[disposition]
            if (
                self._run.run_id != episode.run_id
                or episode.outcome is not expected_outcome
                or envelope["kind"] != "runner_episode_execution"
                or envelope["episode_id"] != episode.episode_id
                or execution.get("episode_id") != episode.episode_id
                or execution.get("attempt") != attempt_number
                or execution.get("plan_id") != plan_id
                or execution.get("suite") != suite.value
                or type(attempt_number) is not int
                or attempt_number != 1
                or type(sequence) is not int
                or planned is None
                or sequence != planned.sequence
                or (suite, sequence) in seen_sequences
                or plan_id != suite_plan_ids.get(suite)
                or not isinstance(metadata, dict)
                or set(metadata)
                != {
                    "attempt",
                    "episode_id",
                    "kind",
                    "plan_id",
                    "result_fingerprint",
                    "suite",
                }
                or any(
                    metadata.get(key) != envelope[key]
                    for key in (
                        "attempt",
                        "episode_id",
                        "kind",
                        "plan_id",
                        "result_fingerprint",
                        "suite",
                    )
                )
                or _content_digest("episode-execution", cast("JsonValue", execution))
                != fingerprint
            ):
                raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
            seen_sequences.add((suite, sequence))
            parsed_invocation = _validate_invocation_shape(execution["invocation"])
            expected_budget = arbitrate_budgets(
                planned.spec.context.budget.to_policy_limits(),
                (
                    BudgetState()
                    if parsed_invocation is None
                    else parsed_invocation.budget_state
                ),
            )
            if execution["budget"] != {
                "exhausted": [reason.value for reason in expected_budget.exhausted],
                "primary": (
                    None
                    if expected_budget.primary is None
                    else expected_budget.primary.value
                ),
            }:
                raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
            parsed_verdict = _validate_verdict_shape(execution["verdict"])
            expectation = planned.spec.expectation
            if parsed_verdict is not None and (
                parsed_verdict.expected_action is not expectation.action
                or parsed_verdict.expected_mutation_count != expectation.mutation_count
                or parsed_verdict.expected_item_count != len(expectation.items)
                or parsed_verdict.resilience_applied_count
                != len(planned.spec.resilience.applications)
            ):
                raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
            issues_value = execution.get("issues")
            if not isinstance(issues_value, list) or any(
                not isinstance(value, str) for value in issues_value
            ):
                raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
            try:
                execution_issues = tuple(
                    RunnerIssueCode(value) for value in cast("list[str]", issues_value)
                )
            except ValueError:
                raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH) from None
            if execution_issues != tuple(
                issue for issue in RunnerIssueCode if issue in execution_issues
            ):
                raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
            lifecycle = cast("dict[str, JsonValue]", execution["lifecycle"])
            try:
                durable_termination = EpisodeTermination(
                    cast("str", lifecycle["termination"])
                )
            except ValueError:
                raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH) from None
            expected_storage_verdict = self._project_storage_verdict(
                disposition=disposition,
                termination=durable_termination,
                issues=execution_issues,
                verdict=parsed_verdict,
                planned=planned,
            )
            if episode.verdict.to_oracle_verdict() != expected_storage_verdict:
                raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)

            invocation = execution.get("invocation")
            browser_events: object = []
            if invocation is not None:
                if not isinstance(invocation, dict):
                    raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
                browser_events = invocation.get("browser_events")
            if not isinstance(browser_events, list):
                raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
            try:
                persisted_events = tuple(
                    events_by_id[record_id]
                    for record_id in episode.tool_event_record_ids
                )
            except KeyError:
                raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH) from None
            if [
                event.event.to_safe_dict() for event in persisted_events
            ] != browser_events:
                raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
            durable.append(
                _DurableAttempt(
                    plan_id=plan_id,
                    suite=suite,
                    sequence=sequence,
                    attempt=RecordedAttempt(
                        episode_id=episode.episode_id,
                        attempt=attempt_number,
                        disposition=disposition,
                        result_fingerprint=fingerprint,
                    ),
                    episode_record_id=episode.record_id,
                    fail_stop_issue=(
                        RunnerIssueCode.QUIESCENCE_FAILED
                        if RunnerIssueCode.QUIESCENCE_FAILED in execution_issues
                        else None
                    ),
                )
            )
        return tuple(
            sorted(
                durable,
                key=lambda item: (
                    item.suite.value,
                    item.sequence,
                    item.attempt.episode_id,
                ),
            )
        )

    def _checkpoint_state(
        self,
        plan: FrozenRunPlan,
        durable: tuple[_DurableAttempt, ...],
        *,
        reservation: AttemptReservation | None = None,
    ) -> SanitizedPayload:
        return self._sanitizer.sanitize_for(
            {
                "attempts": [
                    {
                        "attempt": item.attempt.attempt,
                        "disposition": item.attempt.disposition.value,
                        "episode_id": item.attempt.episode_id,
                        "plan_id": item.plan_id,
                        "result_fingerprint": item.attempt.result_fingerprint,
                        "sequence": item.sequence,
                        "fail_stop_issue": (
                            None
                            if item.fail_stop_issue is None
                            else item.fail_stop_issue.value
                        ),
                        "suite": item.suite.value,
                    }
                    for item in durable
                ],
                "kind": "runner_checkpoint",
                "reservation": (
                    None
                    if reservation is None
                    else {
                        "attempt": 1,
                        "episode_id": reservation.episode_id,
                        "ownership_id": reservation.owner_token,
                        "plan_id": reservation.plan_id,
                        "sequence": reservation.sequence,
                        "suite": reservation.suite.value,
                    }
                ),
                "run_plan_id": plan.plan_id,
            },
            environment=self._run.environment,
            outcome=OutcomeClass.INCOMPLETE,
            artifact_kind=ArtifactKind.CHECKPOINT,
        )

    def _pending_reservation(
        self,
        plan: FrozenRunPlan,
        snapshot: VerifiedArtifactSnapshot,
    ) -> _PendingReservation | None:
        """Parse unresolved or result-visible reservation state exactly."""
        if not snapshot.checkpoints:
            return None
        durable = self._read_durable_attempts(plan, snapshot)
        state = snapshot.checkpoints[-1].state.to_json_value()
        if not isinstance(state, dict) or set(state) != {
            "attempts",
            "kind",
            "reservation",
            "run_plan_id",
        }:
            raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
        if state["kind"] != "runner_checkpoint" or state["run_plan_id"] != plan.plan_id:
            raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
        reservation = state["reservation"]
        if reservation is None:
            expected = self._checkpoint_state(plan, durable).to_json_value()
            completed_ids = tuple(sorted(item.record_id for item in snapshot.episodes))
            if (
                state != expected
                and snapshot.checkpoints[-1].completed_episode_record_ids
                == completed_ids
            ):
                raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
            return None
        if not isinstance(reservation, dict) or set(reservation) != {
            "attempt",
            "episode_id",
            "ownership_id",
            "plan_id",
            "sequence",
            "suite",
        }:
            raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
        try:
            receipt = AttemptReservation(
                episode_id=cast("str", reservation["episode_id"]),
                sequence=cast("int", reservation["sequence"]),
                plan_id=cast("str", reservation["plan_id"]),
                suite=SuiteMode(cast("str", reservation["suite"])),
                owner_token=cast("str", reservation["ownership_id"]),
            )
        except TypeError, ValueError:
            raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH) from None
        scoped = suite_run_plan(plan, self._suite)
        planned = next(
            (item for item in scoped.episodes if item.episode_id == receipt.episode_id),
            None,
        )
        matching = tuple(
            item for item in durable if item.attempt.episode_id == receipt.episode_id
        )
        prior = tuple(
            item for item in durable if item.attempt.episode_id != receipt.episode_id
        )
        expected_prior = self._checkpoint_state(plan, prior).to_json_value()
        reconciliation = reconcile_results(
            scoped,
            tuple(item.attempt for item in prior if item.suite is self._suite),
        )
        resolved = len(matching) == 1
        if (
            type(reservation["attempt"]) is not int
            or reservation["attempt"] != 1
            or receipt.suite is not self._suite
            or receipt.plan_id != scoped.plan_id
            or planned is None
            or receipt.sequence != planned.sequence
            or not isinstance(expected_prior, dict)
            or state["attempts"] != expected_prior["attempts"]
            or not reconciliation.valid
            or not reconciliation.remaining_episode_ids
            or reconciliation.remaining_episode_ids[0] != receipt.episode_id
            or len(matching) > 1
            or (
                resolved
                and (
                    durable[-1] not in matching
                    or not reconcile_results(
                        scoped,
                        tuple(
                            item.attempt
                            for item in durable
                            if item.suite is self._suite
                        ),
                    ).valid
                )
            )
        ):
            raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
        return _PendingReservation(receipt, planned, resolved)

    def _reserve_episode(
        self,
        plan: FrozenRunPlan,
        *,
        suite: SuiteMode,
        episode: PlannedEpisode,
        _lease: object,
    ) -> AttemptReservation:
        """Reserve only while a caller holds the full execution transaction."""
        self._require_lease(_lease)
        if (
            not isinstance(plan, FrozenRunPlan)
            or plan.plan_id != self._plan.plan_id
            or suite is not self._suite
            or not isinstance(episode, PlannedEpisode)
            or episode.suite is not suite
        ):
            raise RunnerError(RunnerIssueCode.PLAN_MISMATCH)
        snapshot = self._ensure_checkpoint(plan, self._snapshot())
        if self._pending_reservation(plan, snapshot) is not None:
            raise RunnerError(RunnerIssueCode.DUPLICATE_EPISODE)
        durable = self._read_durable_attempts(plan, snapshot)
        scoped = suite_run_plan(plan, suite)
        reconciliation = reconcile_results(
            scoped,
            tuple(item.attempt for item in durable if item.suite is suite),
        )
        if (
            not reconciliation.valid
            or not reconciliation.remaining_episode_ids
            or reconciliation.remaining_episode_ids[0] != episode.episode_id
        ):
            raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
        receipt = AttemptReservation(
            episode_id=episode.episode_id,
            sequence=episode.sequence,
            plan_id=scoped.plan_id,
            suite=suite,
            owner_token=secrets.token_hex(32),
        )
        latest = snapshot.checkpoints[-1]
        created_at = snapshot.manifest.created_at + timedelta(microseconds=1)
        checkpoint = CheckpointRecord.create(
            run_id=self._run.run_id,
            sequence=latest.sequence + 1,
            previous_checkpoint_id=latest.record_id,
            completed_episode_record_ids=latest.completed_episode_record_ids,
            first_failure_episode_record_id=latest.first_failure_episode_record_id,
            status="incomplete",
            state=self._checkpoint_state(plan, durable, reservation=receipt),
            created_at=created_at,
        )
        entry = self._store.write(checkpoint, outcome=OutcomeClass.INCOMPLETE)
        self._advance_manifest(
            snapshot,
            (entry,),
            created_at=created_at + timedelta(microseconds=1),
        )
        return receipt

    def _recover_pending_reservation(
        self,
        plan: FrozenRunPlan,
        *,
        suite: SuiteMode,
        _lease: object,
    ) -> None:
        """Clear a resolved reservation or finalize an unresolved one once."""
        self._require_lease(_lease)
        snapshot = self._snapshot()
        pending = self._pending_reservation(plan, snapshot)
        if pending is None:
            return
        if suite is not self._suite or pending.planned.suite is not suite:
            raise RunnerError(RunnerIssueCode.PLAN_MISMATCH)
        if pending.resolved:
            self._ensure_checkpoint(plan, snapshot)
            return
        issue_set = {
            RunnerIssueCode.INTERRUPTED,
            RunnerIssueCode.QUIESCENCE_FAILED,
            RunnerIssueCode.CLEANUP_FAILED,
        }
        interrupted = EpisodeExecution(
            episode_id=pending.planned.episode_id,
            sequence=pending.planned.sequence,
            attempt=1,
            lifecycle=EpisodeLifecycle(
                EpisodePhase.FINALIZED,
                EpisodeTermination.INFRASTRUCTURE_FAILED,
            ),
            invocation=None,
            verdict=None,
            budget=BudgetArbitration((), None),
            quiescence=_safe_quiescence_failure(),
            cleanup=_safe_cleanup_failure(),
            issues=tuple(issue for issue in RunnerIssueCode if issue in issue_set),
        )
        self.persist_execution(
            plan,
            suite=suite,
            execution=interrupted,
            reservation=pending.receipt,
            _lease=_lease,
        )

    def _ensure_checkpoint(
        self,
        plan: FrozenRunPlan,
        snapshot: VerifiedArtifactSnapshot,
    ) -> VerifiedArtifactSnapshot:
        durable = self._read_durable_attempts(plan, snapshot)
        completed_ids = tuple(sorted(item.record_id for item in snapshot.episodes))
        state = self._checkpoint_state(plan, durable)
        latest = None if not snapshot.checkpoints else snapshot.checkpoints[-1]
        if latest is not None and latest.completed_episode_record_ids == completed_ids:
            if (
                latest.state.sha256 != state.sha256
                or latest.state.to_json_value() != state.to_json_value()
            ):
                raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
            return snapshot
        failures = sorted(
            (
                episode
                for episode in snapshot.episodes
                if episode.outcome in {OutcomeClass.FAILURE, OutcomeClass.INCOMPLETE}
            ),
            key=lambda item: (item.completed_at, item.record_id),
        )
        expected_ids = {
            episode.episode_id for episode in suite_run_plan(plan, self._suite).episodes
        }
        attempted_ids = {item.attempt.episode_id for item in durable}
        created_at = snapshot.manifest.created_at + timedelta(microseconds=1)
        checkpoint = CheckpointRecord.create(
            run_id=self._run.run_id,
            sequence=1 if latest is None else latest.sequence + 1,
            previous_checkpoint_id=None if latest is None else latest.record_id,
            completed_episode_record_ids=completed_ids,
            first_failure_episode_record_id=(
                None if not failures else failures[0].record_id
            ),
            status="complete" if attempted_ids == expected_ids else "incomplete",
            state=state,
            created_at=created_at,
        )
        entry = self._store.write(checkpoint, outcome=OutcomeClass.INCOMPLETE)
        return self._advance_manifest(
            snapshot,
            (entry,),
            created_at=created_at + timedelta(microseconds=1),
        )

    def resume_checkpoint(
        self,
        plan: FrozenRunPlan,
        *,
        suite: SuiteMode,
        _lease: object | None = None,
    ) -> ResumeCheckpoint:
        """Repair a trailing checkpoint and return a verified suite resume view."""
        if _lease is None:
            with self.execution_lease() as held:
                return self.resume_checkpoint(plan, suite=suite, _lease=held)
        self._require_lease(_lease)
        if (
            not isinstance(plan, FrozenRunPlan)
            or plan.plan_id != self._plan.plan_id
            or not isinstance(suite, SuiteMode)
            or suite is not self._suite
        ):
            raise RunnerError(RunnerIssueCode.PLAN_MISMATCH)
        self._recover_pending_reservation(plan, suite=suite, _lease=_lease)
        snapshot = self._ensure_checkpoint(plan, self._snapshot())
        scoped = suite_run_plan(plan, suite)
        durable = tuple(
            item
            for item in self._read_durable_attempts(plan, snapshot)
            if item.suite is suite
        )
        if any(item.fail_stop_issue is not None for item in durable):
            raise RunnerError(RunnerIssueCode.QUIESCENCE_FAILED)
        attempts = tuple(item.attempt for item in durable)
        reconciliation = reconcile_results(scoped, attempts)
        if not reconciliation.valid:
            raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
        return ResumeCheckpoint.create(
            plan_id=scoped.plan_id,
            fingerprints=scoped.fingerprints,
            attempts=attempts,
        )

    def persist_execution(  # noqa: C901, PLR0913
        self,
        plan: FrozenRunPlan,
        *,
        suite: SuiteMode,
        execution: EpisodeExecution,
        artifacts: tuple[CapturedArtifact, ...] = (),
        completed_at: datetime | None = None,
        reservation: AttemptReservation | None = None,
        _lease: object | None = None,
    ) -> VerifiedArtifactSnapshot:
        """Publish one immutable result before its recoverable checkpoint."""
        if _lease is None:
            with self.execution_lease() as held:
                return self.persist_execution(
                    plan,
                    suite=suite,
                    execution=execution,
                    artifacts=artifacts,
                    completed_at=completed_at,
                    reservation=reservation,
                    _lease=held,
                )
        self._require_lease(_lease)
        if (
            not isinstance(plan, FrozenRunPlan)
            or plan.plan_id != self._plan.plan_id
            or not isinstance(suite, SuiteMode)
            or suite is not self._suite
            or not isinstance(execution, EpisodeExecution)
            or type(artifacts) is not tuple
            or any(not isinstance(item, CapturedArtifact) for item in artifacts)
            or (
                reservation is not None
                and not isinstance(reservation, AttemptReservation)
            )
        ):
            raise RunnerError(RunnerIssueCode.PLAN_MISMATCH)
        scoped = suite_run_plan(plan, suite)
        planned = next(
            (
                item
                for item in scoped.episodes
                if item.episode_id == execution.episode_id
            ),
            None,
        )
        if planned is None or planned.sequence != execution.sequence:
            raise RunnerError(RunnerIssueCode.PLAN_MISMATCH)
        snapshot = self._snapshot()
        pending = self._pending_reservation(plan, snapshot)
        if (reservation is None) != (pending is None) or (
            reservation is not None
            and pending is not None
            and (
                pending.receipt != reservation
                or pending.planned.episode_id != execution.episode_id
            )
        ):
            raise RunnerError(RunnerIssueCode.DUPLICATE_EPISODE)
        durable = tuple(
            item
            for item in self._read_durable_attempts(plan, snapshot)
            if item.suite is suite
        )
        outcome = self._outcome_for(execution)
        safe_execution = self._sanitizer.sanitize_for(
            execution.to_json_value(plan_id=scoped.plan_id, suite=suite),
            environment=self._run.environment,
            outcome=outcome,
            artifact_kind=ArtifactKind.ARTIFACT,
        )
        expected = RecordedAttempt(
            episode_id=execution.episode_id,
            attempt=execution.attempt,
            disposition=execution.disposition,
            result_fingerprint=_content_digest(
                "episode-execution", safe_execution.to_json_value()
            ),
        )
        existing = tuple(
            item for item in durable if item.attempt.episode_id == execution.episode_id
        )
        if existing:
            if len(existing) != 1 or existing[0].attempt != expected:
                raise RunnerError(RunnerIssueCode.DUPLICATE_EPISODE)
            return self._ensure_checkpoint(plan, snapshot)
        if any(item.fail_stop_issue is not None for item in durable):
            raise RunnerError(RunnerIssueCode.QUIESCENCE_FAILED)
        reconciliation = reconcile_results(
            scoped, tuple(item.attempt for item in durable)
        )
        if (
            not reconciliation.valid
            or not reconciliation.remaining_episode_ids
            or reconciliation.remaining_episode_ids[0] != execution.episode_id
        ):
            raise RunnerError(RunnerIssueCode.ACCOUNTING_MISMATCH)
        finished_at = (
            snapshot.manifest.created_at + timedelta(microseconds=1)
            if completed_at is None
            else completed_at
        )
        if (
            type(finished_at) is not datetime
            or finished_at.tzinfo is None
            or finished_at.utcoffset() != UTC.utcoffset(finished_at)
            or finished_at <= snapshot.manifest.created_at
        ):
            raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
        finished_at = finished_at.astimezone(UTC)
        envelope_payload = self._execution_payload(
            execution=execution,
            safe_execution=safe_execution,
            plan_id=scoped.plan_id,
            suite=suite,
            result_fingerprint=expected.result_fingerprint,
            outcome=outcome,
        )
        content = _canonical_bytes(envelope_payload.to_json_value())
        envelope_record = ArtifactRecord.create(
            run_id=self._run.run_id,
            episode_id=execution.episode_id,
            artifact_id=f"runner-envelope-{expected.result_fingerprint[:32]}",
            terminal_outcome=outcome,
            media_type="application/json",
            content_sha256=hashlib.sha256(content).hexdigest(),
            size_bytes=len(content),
            metadata=self._metadata_payload(
                execution=execution,
                plan_id=scoped.plan_id,
                suite=suite,
                result_fingerprint=expected.result_fingerprint,
                outcome=outcome,
            ),
        )
        event_records = tuple(
            ToolEventRecord.create(
                run_id=self._run.run_id,
                episode_id=execution.episode_id,
                occurred_at=finished_at,
                event=event,
            )
            for event in (
                ()
                if execution.invocation is None
                else execution.invocation.browser_events
            )
        )
        all_artifacts = (
            CapturedArtifact(envelope_record, envelope_payload),
            *artifacts,
        )
        if (
            any(
                item.record.run_id != self._run.run_id
                or item.record.episode_id != execution.episode_id
                or item.record.terminal_outcome is not outcome
                for item in all_artifacts
            )
            or sum(self._is_execution_artifact(item.record) for item in all_artifacts)
            != 1
        ):
            raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
        episode_record = EpisodeRecord.create(
            run_id=self._run.run_id,
            episode_id=execution.episode_id,
            outcome=outcome,
            completed_at=finished_at,
            verdict=self._storage_verdict(execution, planned),
            tool_event_record_ids=tuple(item.record_id for item in event_records),
            artifact_record_ids=tuple(
                sorted(item.record.record_id for item in all_artifacts)
            ),
        )
        bundle_entries = self._store.write_episode_bundle(
            episode_record,
            tool_events=event_records,
            artifacts=tuple(item.record for item in all_artifacts),
            artifact_contents=tuple(item.content for item in all_artifacts),
        )
        visible_result = self._advance_manifest(
            snapshot,
            bundle_entries,
            created_at=finished_at + timedelta(microseconds=1),
        )
        return self._ensure_checkpoint(plan, visible_result)


def execute_suite(
    plan: FrozenRunPlan,
    *,
    suite: SuiteMode,
    dependencies: ExecutionDependencies,
    checkpoint: ResumeCheckpoint | None = None,
) -> tuple[EpisodeExecution, ...]:
    """Execute exactly one suite with suite-scoped checkpoint reconciliation."""
    if type(dependencies) is not ExecutionDependencies:
        raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
    dependencies.validate()
    scoped_plan = suite_run_plan(plan, suite)
    completed: list[EpisodeExecution] = []
    for episode in remaining_episodes(scoped_plan, checkpoint):
        execution = execute_episode(
            episode,
            adapter=dependencies.adapter,
            invoker=dependencies.invoker,
            runtime=dependencies.runtime,
        )
        completed.append(execution)
        if RunnerIssueCode.QUIESCENCE_FAILED in execution.issues:
            break
    return tuple(completed)


def execute_persisted_suite(
    plan: FrozenRunPlan,
    *,
    suite: SuiteMode,
    dependencies: ExecutionDependencies,
    ledger: RunnerArtifactLedger,
    artifact_provider: ArtifactProvider | None = None,
) -> tuple[EpisodeExecution, ...]:
    """Resume and publish each result before admitting the next episode."""
    if (
        type(dependencies) is not ExecutionDependencies
        or not isinstance(ledger, RunnerArtifactLedger)
        or (artifact_provider is not None and not callable(artifact_provider))
    ):
        raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
    with ledger.execution_lease() as lease:
        dependencies.validate()
        scoped = suite_run_plan(plan, suite)
        checkpoint = ledger.resume_checkpoint(plan, suite=suite, _lease=lease)
        completed: list[EpisodeExecution] = []
        for planned in remaining_episodes(scoped, checkpoint):
            reservation = ledger._reserve_episode(  # noqa: SLF001
                plan, suite=suite, episode=planned, _lease=lease
            )
            execution = execute_episode(
                planned,
                adapter=dependencies.adapter,
                invoker=dependencies.invoker,
                runtime=dependencies.runtime,
            )
            captured_value: object = ()
            capture_failed = False
            if artifact_provider is not None:
                try:
                    captured_value = artifact_provider(planned, execution)
                except BaseException:  # noqa: BLE001 -- optional evidence boundary
                    capture_failed = True
            if type(captured_value) is not tuple or any(
                not isinstance(item, CapturedArtifact) for item in captured_value
            ):
                captured_value = ()
                capture_failed = True
            if capture_failed:
                issue_set = {*execution.issues, RunnerIssueCode.ARTIFACT_CAPTURE_FAILED}
                execution = replace(
                    execution,
                    issues=tuple(
                        issue for issue in RunnerIssueCode if issue in issue_set
                    ),
                )
            captured = cast("tuple[CapturedArtifact, ...]", captured_value)
            ledger.persist_execution(
                plan,
                suite=suite,
                execution=execution,
                artifacts=captured,
                reservation=reservation,
                _lease=lease,
            )
            completed.append(execution)
            if RunnerIssueCode.QUIESCENCE_FAILED in execution.issues:
                raise RunnerError(RunnerIssueCode.QUIESCENCE_FAILED)
            if capture_failed:
                raise RunnerError(RunnerIssueCode.ARTIFACT_CAPTURE_FAILED)
        return tuple(completed)


def execute_run(
    plan: FrozenRunPlan,
    *,
    suite: SuiteMode,
    dependencies: ExecutionDependencies,
    checkpoint: ResumeCheckpoint | None = None,
) -> tuple[EpisodeExecution, ...]:
    """Execute one explicitly selected suite; combined execution is forbidden."""
    if not isinstance(suite, SuiteMode):
        raise RunnerError(RunnerIssueCode.INVALID_CONTRACT)
    return execute_suite(
        plan,
        suite=suite,
        dependencies=dependencies,
        checkpoint=checkpoint,
    )


__all__ = [
    "RUNNER_PROTOCOL_VERSION",
    "AccountingIssue",
    "AgentInvocation",
    "AgentInvoker",
    "ArtifactProvider",
    "BudgetArbitration",
    "BudgetedBrowserTool",
    "CapturedArtifact",
    "CleanupEvidence",
    "EpisodeExecution",
    "EpisodeLifecycle",
    "EpisodePhase",
    "EpisodePlanSpec",
    "EpisodeRuntime",
    "EpisodeTermination",
    "ExecutionDependencies",
    "FingerprintField",
    "FrozenRunPlan",
    "HardTimeoutAgentInvoker",
    "IsolationEvidence",
    "LifecycleSignal",
    "PlannedEpisode",
    "QuiescenceEvidence",
    "RecordedAttempt",
    "ResultDisposition",
    "ResultReconciliation",
    "ResumeCheckpoint",
    "ResumeDecision",
    "ResumeIssue",
    "RunFingerprints",
    "RunnerArtifactLedger",
    "RunnerError",
    "RunnerIssueCode",
    "VerifiedEpisodeExecution",
    "arbitrate_budgets",
    "assess_resume",
    "compare_fingerprints",
    "create_suite_run_record",
    "episode_spec_from_scenario",
    "execute_episode",
    "execute_persisted_suite",
    "execute_run",
    "execute_suite",
    "execution_outcome_class",
    "freeze_run_plan",
    "load_verified_episode_executions",
    "persisted_result_fingerprint",
    "reconcile_results",
    "remaining_episodes",
    "suite_ledger_run_id",
    "suite_run_plan",
    "termination_from_outcome",
    "transition_lifecycle",
]
