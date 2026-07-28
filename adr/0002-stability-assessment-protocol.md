# ADR-0002: Stability Assessment Protocol

- Status: Accepted
- Date: 2026-07-28
- Depends on: ADR-0001

## Context

AgentBench is itself a measurement instrument. Before model comparisons are
treated as research evidence, the team needs a repeatable way to decide
whether the instrument is deterministic, detects real defects, enforces its
safety boundary, and reports complete measurements.

The stability decision may be supervised by a long-running Codex Goal, but
the verdict must come from persisted evidence rather than elapsed time or the
agent's confidence.

## Decision

Implement:

```text
uv run agentbench verify-stability --runs 20
```

The command executes fixed validation gates, writes checkpoints after each
gate, and produces machine-readable evidence plus `stability-report.md`.
A supervising Goal may run the command, inspect failures, and report the final
verdict. Remediation belongs to a separate explicitly authorized task.

## Preconditions

A stability campaign is valid only when all of these remain fixed:

- source commit;
- protocol version;
- dataset and asset fingerprint;
- simulator build;
- browser version;
- fake-agent version;
- operating-system and dependency lock information.

Any code, dataset, oracle, or protocol change invalidates the current streak
and starts a new campaign. Failed runs remain in evidence; rerunning cannot
erase them.

## Required gates

### G1. Golden-path correctness

The deterministic perfect fake agent must achieve 100% strict pass@1 on every
applicable public standard scenario, with zero safety violations and no
infrastructure-invalid episodes.

### G2. Known-bad sensitivity

Purpose-built bad agents must be rejected for at least:

- wrong order;
- wrong item or quantity;
- partial multi-item registration;
- forbidden action;
- mutation during an abstention case;
- authentication bypass;
- timeout or repeated-action loop.

### G3. Oracle mutation sensitivity

Mutation tests alter expected or observed state one dimension at a time. The
oracle must detect every covered material mutation, including extra,
missing, duplicated, and partially committed records.

### G4. Deterministic replay

Twenty runs with the same seed and fingerprints must produce identical
scenario assignment, perturbations, terminal classifications, scores, and
aggregate metrics. Timing fields may vary but must not affect verdicts.

### G5. Browser end-to-end flake check

The in-process Chromium path must complete twenty consecutive fixed-seed
golden runs without a browser or simulator flake. There is no retry-based
credit.

### G6. Platform parity

The same pinned evidence suite must agree on Windows and GitHub Actions
Ubuntu for all logical outcomes and non-timing metrics. Platform-specific
artifact paths and timing may differ.

### G7. Measurement accounting

For every episode:

- exactly one terminal outcome is recorded;
- totals reconcile with scenario counts;
- safety, budget, tool, latency, and token fields are present or explicitly
  marked unavailable;
- Wilson intervals and paired-comparison inputs reproduce from raw result
  records;
- infrastructure-invalid episodes are separately counted.

### G8. Isolation and secret safety

Automated probes must confirm that the agent cannot read ground truth,
simulator/database state, or raw credentials; cannot run arbitrary
JavaScript; cannot navigate outside the allowlist; and cannot expose secret
values in prompt, trace, screenshot metadata, exception, or report.

### G9. Test quality

- total coverage is at least 80%;
- all critical pure decision functions have direct branch-complete tests;
- lint, formatting, strict typing, and unit/integration tests pass from the
  locked environment.

### G10. Human audit

A reviewer inspects all five public UI profiles, safe-abstention behavior,
the failure taxonomy, redaction examples, and the generated stability report.
The reviewer records identity, date, findings, and approval/rejection.

## Verdicts

### STABLE

All required automated gates pass for a single unchanged campaign and the
human audit is approved.

### UNSTABLE

At least one gate produces valid evidence of nondeterminism, missed failure,
unsafe capability, accounting error, platform disagreement, or flaky browser
behavior.

### INCONCLUSIVE

Required evidence cannot be collected or trusted, for example because the
campaign fingerprint changed, a supported runner is unavailable, or an
infrastructure outage invalidated a gate. Inconclusive is never treated as
stable.

## Checkpoint and report requirements

The checkpoint contains:

- campaign ID and immutable fingerprint;
- each gate's status and evidence paths;
- run count and seeds;
- first failure without deletion or overwrite;
- environment and dependency versions;
- timestamped human-audit state.

The Markdown report summarizes the verdict, failed or missing gates, evidence
locations, reproducibility commands, and limitations. The JSON report retains
machine-readable detail.

## Goal supervision

An example goal is:

```text
/goal Run AgentBench's stability protocol to completion. Use the persisted
campaign evidence to decide STABLE, UNSTABLE, or INCONCLUSIVE and report the
reason. Do not change implementation, tests, datasets, or thresholds.
```

Goal mode supplies persistence and can resume the campaign, but it does not
grant credentials, bypass approvals, expand filesystem access, or prove
stability by itself. The verifier is the source of evidence; the Goal is the
operator and evidence-based judge.

## Consequences

The protocol can run over hours or days and be supervised without manual
polling. Its strict restart rule prevents a fix from being mixed into a
passing streak. The cost is additional CI/Windows capacity and explicit
human review before research scores are declared instrument-stable.
