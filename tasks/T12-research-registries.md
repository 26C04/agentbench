# T12: Model, Prompt, and Research-Track Registries

## Goal

Make model selection and prompt tuning explicit, immutable research variables.

## Scope

- Add model `probe`, `register`, and `list` services/commands.
- Add prompt `add`, `list`, `show`, `activate`, and `rollback` commands.
- Store content-addressed prompt versions; activation creates history rather
  than changing prior run definitions.
- Define Common Prompt and Tuned experiment manifests.
- Common Prompt requires one prompt/tool/budget contract for every candidate.
- Tuned Track permits model-specific prompts optimized only on development
  data and evaluated blind on selection data.
- Prevent result aggregation across tracks.
- Implement deterministic candidate selection from declared metrics and
  tie-breakers.

## Acceptance criteria

- Every run references immutable model, prompt, tool, budget, dataset, and
  track versions.
- The Common Prompt validator rejects model-specific prompt overrides.
- The Tuned validator rejects optimization evidence sourced from selection or
  final splits.
- Rollback changes future activation only; history and result provenance stay
  intact.
- Selection results can be reproduced from the run manifest and records.

## Pure-function tests

- Content-addressed prompt identity and activation history.
- Track validation and leakage prevention.
- Candidate eligibility and deterministic tie-break rules.
- Immutable run-definition construction.
- Model-settings canonicalization.

## Out of scope

Automatic prompt evolution is deferred until T20 declares the instrument
stable.
