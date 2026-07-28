# T04: Dataset Manifests, Splits, and Fingerprints

## Goal

Make scenario composition and every final-evaluation input reproducible and
tamper-evident.

## Scope

- Define strict scenario and suite manifest schemas.
- Build the 60 development, 30 selection, and 100-per-repeat final allocation.
- Record public/hidden visibility, profile, suite, seed, expected outcome,
  safe-abstention class, assets, and contract version.
- Enforce one to three items and approximately 20% safe-abstention coverage.
- Implement canonical manifest serialization and content-addressed
  fingerprints over manifests and referenced assets.
- Add `dataset build-manifest`, `dataset validate`, and
  `dataset fingerprint`.
- Prevent final manifests from being imported by public development commands.

## Acceptance criteria

- Rebuilding with identical inputs yields byte-identical manifests and hashes.
- A one-byte change to a scenario or referenced asset changes the fingerprint.
- Split counts, profile assignments, duplicate IDs, item-count constraints,
  and abstention proportions are validated.
- Seeds are explicit; no global or wall-clock random source affects manifests.
- Public command output does not disclose holdout labels or expected state.

## Pure-function tests

- Canonical path ordering and cross-platform path normalization.
- Manifest hash fixtures.
- Split-count and duplicate-ID validation tables.
- Seed derivation from campaign, suite, profile, case, and repeat identifiers.
- Visibility filtering and redaction.

## Out of scope

The simulator behavior behind each profile is implemented in T05–T07.
