# T18: Deterministic CI and Browser End-to-End Coverage

## Goal

Qualify the default fake-agent browser path on Ubuntu CI and Windows while
keeping real-model and staging tests opt-in.

## Scope

- Extend GitHub Actions with pinned Chromium/Playwright installation.
- Run format, lint, strict typing, unit, contract, simulator, and fake browser
  E2E checks.
- Exercise login, success, abstention, atomic rollback, policy denial, and
  resilience paths.
- Publish test, coverage, and failure artifacts without sensitive values.
- Add a Windows verification command/runbook using the same lockfile.
- Keep `local_model`, `staging`, and `isolation` markers excluded by default.
- Pin timezone, locale, viewport, clock, animation behavior, and seeds.

## Acceptance criteria

- Default CI requires no model service, partner system, secret, or external
  web resource.
- Chromium version and browser dependencies are recorded in evidence.
- E2E failures preserve sanitized trace/screenshot evidence.
- Logical outcomes match between supported Windows and Ubuntu runs.
- Browser tests do not gain pass credit from automatic retries.
- A deterministic fake MCP mapping test covers the external adapter boundary.

## Tests

- Fixed-seed golden path for all three known profiles.
- Focused holdout tests in an appropriately protected job/package.
- Every resilience perturbation.
- Secret sentinel and denied-origin navigation.
- Repeat-run script suitable for T20's 20-run flake gate.

## Out of scope

Real staging checks are defined in T19 and never become default CI.
