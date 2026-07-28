# T07: Holdout Profiles and Seeded Resilience Controls

## Goal

Measure UI generalization and controlled degradation without introducing
untracked environmental randomness.

## Scope

- Profile D changes labels, grouping, and DOM order relative to known sites.
- Profile E uses an icon-heavy wizard with intentionally weaker but realistic
  accessibility metadata.
- Package holdout fixtures and templates so public development commands cannot
  enumerate their expected labels or state.
- Implement seeded perturbations for delay, modal interruption, label/DOM
  reorder, session expiry, deterministic first failure, and download failure.
- Keep standard and resilience suites separately addressable.
- Record every applied perturbation in privileged run evidence.

## Acceptance criteria

- A fixed seed always selects the same perturbations and parameters.
- A different seed changes only declared perturbation dimensions.
- Standard mode contains no accidental resilience injection.
- Agent-visible output does not include `known`, `holdout`, perturbation names,
  expected actions, or ground truth.
- Holdout profile source can move to a private external package without
  changing simulator, browser, runner, or oracle protocols.

## Pure-function tests

- Perturbation selection and parameter derivation.
- Standard/resilience suite separation.
- Holdout visibility filtering.
- Profile-package discovery and compatibility checks.
- Deterministic ordering when multiple perturbations apply.

## Browser tests

- Each perturbation has a focused deterministic test.
- Fixed-seed screenshots/snapshots prove the perturbation is present.
- Reset removes all prior perturbation state.
