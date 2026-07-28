# T01: Project Scaffold and Quality Baseline

## Goal

Create an installable Python 3.14 project whose local and CI quality workflow
matches OCRBench.

## Scope

- Add `pyproject.toml`, `uv.lock`, `src/agentbench/`, and `tests/`.
- Use Hatchling, Pydantic, `argparse`, pytest, coverage, Ruff, and strict Mypy.
- Add `agentbench --version` and a version source with no import side effects.
- Add Lefthook commands for formatting, lint, typing, and unit tests.
- Add GitHub Actions for locked `uv` install and the same checks on Ubuntu.
- Define pytest markers for `browser`, `local_model`, `staging`, and
  `isolation`; default CI excludes the last three.
- Set total coverage failure threshold to 80%.

## Acceptance criteria

- `uv sync --frozen` succeeds from a clean checkout.
- `uv run agentbench --version` exits zero and prints the package version.
- Ruff check/format, strict Mypy, pytest, and coverage pass locally and in CI.
- Importing `agentbench` does not start a server, browser, or model process.
- CI uses the committed lockfile and fails when it is stale.

## Tests

- CLI version smoke test.
- Package import smoke test.
- Test configuration proves markers are registered and unknown markers fail.

## Out of scope

Chromium installation and full browser E2E are completed in T18.
