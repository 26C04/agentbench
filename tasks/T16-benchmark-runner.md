# T16: Episode and Suite Runner

## Goal

Orchestrate isolated, budgeted episodes and reproducible suites without
coupling execution to a specific agent or browser implementation.

## Scope

- Resolve and freeze a run manifest before the first episode.
- Reset simulator state and browser context per episode.
- Provide only the projected public episode context to the agent.
- Enforce policy and every budget independently of adapter cooperation.
- Capture terminal result, oracle verdict, traces, metrics, and cleanup status.
- Run standard and resilience suites separately with deterministic order.
- Support safe resume from persisted checkpoints without rerunning completed
  pass@1 episodes.
- Durably reserve pass@1 admission before invocation and hold one cross-process
  execution lease through reservation, invocation, result publication, and checkpoint.
- Quiesce and revoke the browser effect domain before privileged observation.
- Treat cleanup failures as evidence, not a reason to overwrite outcomes.

## Acceptance criteria

- The same run manifest and seed produce the same episode order and logical
  outcomes with deterministic fakes.
- No cookie, local storage, cache, download, or simulator state crosses an
  episode boundary.
- Exactly one result record exists for every attempted episode.
- Resume verifies commit/protocol/dataset/environment fingerprints first.
- A failed episode is not automatically retried or replaced.
- Agent cancellation cannot bypass oracle capture or final policy accounting.
- A crash in any reservation/result/checkpoint publication window either adopts the
  sole exact successor or materializes one INVALID interrupted attempt; it never
  invokes the episode again.
- A complete expected orphan bundle is adoptable, while partial, foreign, forked,
  or self-inconsistent durable state fails closed before agent invocation.
- Browser revocation proves admission is closed, the context is closed, in-flight
  effects are aborted, and simulator state is preserved for observation.

## Pure-function tests

- Run-plan expansion and deterministic ordering.
- Resume eligibility and fingerprint mismatch decisions.
- Terminal-state transition table.
- Budget arbitration when multiple limits trigger.
- Result/accounting reconciliation.

## Integration tests

- Perfect, known-bad, abstaining, looping, and crashing fake agents.
- Runner interruption and checkpoint resume.
- Standard/resilience separation and fresh browser/simulator state.
