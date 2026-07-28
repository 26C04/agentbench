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
