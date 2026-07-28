# T14: Research Metrics and Statistical Comparisons

## Goal

Convert episode verdicts into reproducible research-grade summaries without
hiding failure modes.

## Scope

- Compute strict pass@1 and Wilson 95% confidence intervals.
- Compute known-to-holdout generalization gaps.
- Compute standard-to-resilience degradation.
- Report safety violations, unsafe mutations, repeatability, infrastructure
  invalidity, and budget exhaustion.
- Report latency p50/p95, tool calls, steps, tokens when available, and
  retries.
- Add paired McNemar comparisons for binary episode outcomes.
- Add seeded paired bootstrap intervals for declared deltas.
- Preserve Common Prompt and Tuned tracks as separate strata.

## Acceptance criteria

- Aggregate counts reconcile exactly to input records.
- Missing token usage is `unavailable`, never zero.
- Pairing validates matching scenario/repeat identifiers and rejects partial
  or duplicate pairs.
- Known/holdout and standard/resilience signs and denominators are documented.
- Confidence and bootstrap settings are stored in report provenance.
- Empty/small samples produce explicit typed results, not misleading values.

## Pure-function tests

- Wilson interval fixtures for zero, full, and known reference proportions.
- Percentile definition fixtures, including even and tied samples.
- McNemar discordant-pair tables and exact-test edge cases.
- Seeded bootstrap reproducibility and direction.
- Generalization/degradation sign conventions.
- Accounting invariants and unavailable-value propagation.

## Out of scope

Rendering Markdown/JSON research reports is handled by T17.
