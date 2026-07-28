# T20: Stability Verifier and Goal-Supervised Campaign

## Goal

Implement ADR-0002 as a checkpointed command that produces a defensible
`STABLE`, `UNSTABLE`, or `INCONCLUSIVE` verdict.

## Scope

- Add `verify-stability --runs 20`.
- Fingerprint commit, protocol, dataset/assets, simulator, browser, fake agent,
  OS, and dependency lock before execution.
- Implement gates G1–G10 from ADR-0002.
- Persist checkpoint state and append-only evidence after each gate/run.
- Preserve the first failure and prevent retry replacement.
- Invalidate/restart a campaign after a relevant fingerprint change.
- Generate `stability-report.json` and `stability-report.md`.
- Provide a documented Goal prompt that supervises and judges evidence but
  does not remediate code.

## Acceptance criteria

- Perfect fakes pass every applicable public case; known-bad fakes fail for
  every declared defect.
- Oracle mutation tests detect every material mutation.
- Twenty fixed-seed logical replays and twenty browser golden runs are
  identical/flake-free as required.
- Windows and Ubuntu logical evidence agrees.
- Accounting, security isolation, coverage, and human-audit gates are present.
- Missing runner/audit/evidence yields `INCONCLUSIVE`, never `STABLE`.
- Any valid gate failure yields `UNSTABLE` and names its evidence.
- Resume cannot mix commits, fingerprints, protocol versions, or erased
  failures.

## Pure-function tests

- Campaign fingerprint construction.
- Gate state machine and verdict reduction.
- Resume/restart eligibility.
- Evidence completeness and first-failure retention.
- Cross-platform logical-evidence comparison with allowed timing/path
  differences.
- Report view model for every verdict.

## Integration tests

- Complete stable campaign with deterministic fixtures.
- One failing fixture per gate.
- Interrupted campaign resume.
- Source/dataset change invalidation.
- Missing human audit and unavailable Windows runner produce
  `INCONCLUSIVE`.

## Operational completion

H06 provides both supported runner evidences and H07 records the five-profile
human audit. A successful command alone is insufficient if either required
human gate is absent.
