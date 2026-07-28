# T17: CLI, Reports, Comparison, and Selection

## Goal

Expose the benchmark's complete operator workflow and produce inspectable
machine/human research reports.

## Scope

- Implement all CLI commands declared in ADR-0001.
- Keep argument parsing thin; commands call testable services.
- Add `smoke`, `run`, `report`, `export-summary`, `select pick-best`, and
  `compare-runs`.
- Render JSON and Markdown reports from immutable result records.
- Include provenance, metric definitions, confidence intervals, failure
  taxonomy, safety outcomes, missingness, and declared limitations.
- Show Common Prompt and Tuned results in separate sections/files.
- Refuse incomparable runs unless explicitly requested as a descriptive,
  prominently labeled comparison.

## Acceptance criteria

- Every command has stable exit codes and machine-readable error output.
- Reports reproduce exactly from stored records without rerunning episodes.
- Model, prompt, dataset, simulator, browser, adapter, policy, and commit
  provenance are visible.
- Final shared reports anonymize private identifiers and omit sensitive
  traces.
- Candidate selection uses T12's declared rule and emits an auditable
  decision record.
- CLI help documents which commands may mutate simulator/staging state.

## Pure-function tests

- CLI-to-service argument mapping.
- Comparability decision matrix.
- Report view-model construction and rounding rules.
- Exit-code mapping.
- Markdown and JSON snapshot fixtures with timestamps normalized.

## Integration tests

- End-to-end fake run → report → export → compare → select workflow.
- Corrupt/incomplete result sets fail with actionable diagnostics.
