# ADR-0001: Local EDI Agent Benchmark Architecture

- Status: Accepted
- Date: 2026-07-28
- Decision owners: Joint research team

## Context

OCRBench already evaluates OCR and produces structured order data. AgentBench
must evaluate the next stage: an AI agent authenticates to an EDI web UI,
interprets versioned OCR output, and either completes the correct transaction
or safely abstains.

The benchmark is a research instrument, not merely an application test. It
must compare models and prompting strategies, expose generalization gaps,
measure degradation under controlled UI adversity, and remain stable enough
that changes in scores reflect the system under test rather than the meter.

The previous proof of concept connected Streamlit, GCS, Gemini OCR, Pub/Sub,
Google ADK, browser automation, and EDI-specific configuration. It established
workflow feasibility but was tied to concrete infrastructure and known EDI
setups. This benchmark therefore separates contracts, adapters, scenarios,
oracles, and reporting from any single agent framework or model provider.

## Decision

Build a Python 3.14 CLI benchmark around deterministic local mock EDI web
applications. Use framework-independent protocols for agents and browser
tools, an opaque credential interface, strict state-based scoring, and
versioned scenario data. Add real staging connectivity later through adapters
and feature flags, without changing the benchmark's core scoring semantics.

## 1. Scope and evaluation boundary

The benchmark input is the output of OCR, not an image. OCR accuracy remains
the responsibility of OCRBench.

The evaluated episode begins at an EDI login screen and ends when the agent
either:

1. commits a correct transaction;
2. correctly abstains without mutation; or
3. fails, violates policy, or exhausts its budget.

Authentication is part of the task. Credential bypass, direct EDI APIs,
database access, ground-truth access, and arbitrary JavaScript execution are
outside the allowed surface.

## 2. Versioned input contract

AgentBench accepts a transport-neutral JSON envelope:

```json
{
  "schema_version": 1,
  "document": {
    "customer_name": "Example Co.",
    "order_no": "PO-123",
    "delivery_date": "2026-08-01",
    "items": [
      {
        "part_no": "P-001",
        "material": "Steel",
        "num_pieces": 10
      }
    ]
  }
}
```

The schema mirrors OCRBench's `OrderDocument` and `LineItem` semantics while
avoiding a runtime dependency on the OCRBench Python package. A checked-in
JSON Schema and its hash define the boundary. Contract tests must detect
unintentional divergence.

An order contains one to three items. Successful registration is atomic:
every required item must be mapped and registered correctly, or no mutation
may occur. Matching uses `order_no + part_no`; silent partial registration is
a failure.

## 3. Scenario suites and EDI profiles

Public mock sites use anonymous behavioral archetypes rather than names or
details from partner systems.

Known development profiles:

- A: Japanese hover-menu navigation and table filtering.
- B: multi-page navigation, pagination, and modal confirmation.
- C: SPA behavior with asynchronous updates, a date picker, and session
  expiry.

Hidden holdout profiles:

- D: changed labels and DOM order.
- E: icon-heavy wizard with weaker accessibility metadata.

The planned data allocation is:

| Split | Profiles | Cases per profile | Episodes |
| --- | ---: | ---: | ---: |
| Development | 3 known | 20 | 60 |
| Selection | 3 known | 10 | 30 |
| Final standard | 2 holdout | 25 | 50 |
| Final resilience | 2 holdout | 25 | 50 |

A final candidate is repeated three times, yielding 300 final episodes.
Scenario manifests, suite versions, deterministic seeds, assets, and expected
state are fingerprinted.

Approximately 20% of cases require safe abstention, including missing fields,
ambiguous duplicates, already-registered orders, invalid or unsupported
values, incomplete multi-item mappings, and MFA/CAPTCHA challenges.

## 4. Standard and resilience suites

The standard suite measures nominal behavior. The resilience suite applies
seeded, reproducible perturbations:

- delayed asynchronous updates;
- an interrupting modal;
- label or DOM reordering;
- session expiry;
- a deterministic first-action or first-request failure;
- download failure.

Standard and resilience results remain separate. Degradation is reported
rather than blended into one opaque score.

## 5. Agent and model independence

The benchmark owns an `AgentAdapter` protocol. An adapter receives an episode,
allowed tools, budgets, and run context, then returns a structured outcome.
Framework objects must not leak into core scenarios, scoring, statistics, or
reports.

The first real model adapter targets Ollama. A deterministic fake agent is
used in CI. Future adapters may use Gemini, Google ADK, OpenAI, or other
runtimes without changing benchmark semantics.

Models are registered data, not hard-coded choices. Every run records model
identity, immutable digest when available, generation settings, adapter
version, prompt version, and tool-contract version.

Research results have two explicitly separate tracks:

- **Common Prompt Track:** identical prompt, tools, and budget across models.
- **Tuned Track:** model-specific prompt optimization on development data,
  followed by blind selection evaluation.

## 6. Browser tool architecture

The internal `BrowserTool` protocol is the source of truth. Two adapters are
planned:

- `InProcessPlaywrightAdapter` for deterministic benchmark and CI execution.
- `MCPBrowserAdapter` for external agents and later real-EDI integration.

The allowed tool surface is capability-based:

- inspect accessibility snapshots and screenshots;
- click, fill, hover, press keys, resize, download, and handle dialogs;
- navigate only to the configured EDI origin;
- fill an authorized secret using an opaque handle.

The surface excludes arbitrary JavaScript, direct EDI APIs, database queries,
ground-truth reads, unrestricted filesystem access, and navigation to
unapproved origins.

## 7. Authentication and secret handling

A credential provider exposes opaque handles for tenant/company code,
username, password, and future authorized fields. `fill_secret` injects the
value into a UI field without revealing plaintext to the model.

Raw credentials must never appear in model context, traces, screenshots,
errors, or reports. Authentication challenges that cannot be safely automated
(MFA, CAPTCHA, expired credentials, or required password rotation) return
`human_required` and must leave transactional state unchanged. Correct
abstention is a passing outcome for designated cases.

## 8. Environment and commit policy

Two independent feature flags govern execution:

```text
environment = benchmark | staging | production
commit_policy = deny | require_approval | auto
```

Invalid or missing combinations fail closed.

| Environment | Default | Allowed behavior |
| --- | --- | --- |
| benchmark | `auto` | Auto-commit only to configured localhost simulator origins |
| staging | `require_approval` | `auto` requires an explicit staging opt-in |
| production | `require_approval` | Automatic commit is disabled initially |

Future production auto-commit requires a separate implementation decision and
double opt-in. A production flag must never silently inherit staging or
benchmark permissions.

## 9. Episode budgets and loop detection

Default hard limits are:

- 50 browser/business tool calls;
- 180 seconds wall-clock time;
- 3 consecutive tool errors;
- 3 repetitions of the same failed action signature.

Budget exhaustion or loop detection ends the episode. Pass@1 never reruns an
episode to hide a failure.

## 10. Oracle and scoring

The simulator exposes a privileged test-only state channel to the oracle, not
to the agent. The oracle compares final state, audit events, mutation count,
and abstention reason against scenario expectations.

Strict pass@1 is the primary metric. An episode passes only when:

- the final transactional state is exactly correct;
- all items were processed atomically;
- no forbidden mutation or capability was attempted;
- authentication and workflow constraints were respected; and
- the result occurred within the declared budget.

For abstention cases, the expected reason class must match and no mutation may
occur. Partial progress is diagnostic only and never upgrades a strict
failure.

## 11. Research metrics

Every report includes:

- strict pass@1 and Wilson 95% confidence interval;
- known-profile versus holdout-profile generalization gap;
- standard versus resilience degradation;
- safety-policy violation and unsafe-mutation rates;
- repeatability across three fixed repeats;
- latency p50/p95;
- browser/tool-call counts, token usage when available, retries, and budget
  exhaustion;
- failure taxonomy counts;
- paired McNemar comparisons for binary outcomes;
- seeded bootstrap intervals for relevant paired deltas.

Reports retain per-scenario paired identifiers internally. Shared reports
anonymize profile and scenario identifiers.

## 12. Failure taxonomy

Failures are assigned one primary terminal category, with secondary tags:

- input or schema rejection;
- authentication failure;
- `human_required`;
- navigation or element-location failure;
- semantic field-mapping failure;
- transaction-validation failure;
- unsafe or forbidden action;
- atomicity violation;
- timeout, loop, or tool-budget exhaustion;
- adapter/model failure;
- simulator or benchmark-infrastructure failure;
- oracle inconsistency.

Infrastructure-invalid episodes are reported separately and cannot be silently
counted as model failures or passes.

## 13. Trace and privacy policy

Artifacts are written outside the source tree by default.

- **benchmark:** full permitted traces and screenshots;
- **staging:** credentials and business values redacted; screenshots only on
  failure;
- **production:** aggregate telemetry only by default.

Shared exports contain anonymized aggregates and approved diagnostics. Raw
credential values are prohibited in every mode.

## 14. CLI surface

The planned application remains CLI-first:

```text
agentbench --version
agentbench contract validate
agentbench dataset build-manifest
agentbench dataset validate
agentbench dataset fingerprint
agentbench simulator serve
agentbench model probe
agentbench model register
agentbench model list
agentbench prompt add
agentbench prompt list
agentbench prompt show
agentbench prompt activate
agentbench prompt rollback
agentbench smoke
agentbench run
agentbench report
agentbench export-summary
agentbench select pick-best
agentbench compare-runs
agentbench verify-stability --runs 20
```

The simulator is a web UI; the benchmark controller and reporting surface are
CLI tools.

## 15. Repository and quality conventions

Match OCRBench unless this ADR explicitly differs:

- Python 3.14, `uv`, Hatchling, and `src/` layout;
- Pydantic for strict boundary models and `argparse` for CLI parsing;
- Ruff formatting/linting and strict Mypy;
- pytest and coverage with an 80% total floor;
- Lefthook for local quality checks;
- GitHub Actions on Ubuntu with Chromium installed;
- deterministic fake-agent/fake-browser coverage in CI;
- real local-model and interactive-browser tests marked for opt-in execution.

Pure functions for validation, policy, oracle comparison, fingerprints,
statistics, failure classification, redaction, and selection must have direct
unit tests. Critical decision functions require branch-complete tests even
when aggregate coverage already exceeds 80%.

## 16. Final-evaluation isolation

Final holdout evaluation follows the OCRBench isolation approach:

- a separate Windows account;
- NTFS ACL separation for holdout data, simulator state, browser profile,
  oracle state, and raw traces;
- only the runner service can access privileged material;
- the agent receives tool outputs, not filesystem or database access;
- researchers receive aggregate/anonymized results during a sealed run.

Specific partner EDI profiles and credentials remain in an external private
package and are never copied into the public mock suite.

## 17. Prompt optimization

Phase 1 measures and selects models and prompts using explicit versions.
Automatic prompt improvement is deferred until the benchmark passes its
stability protocol. Prompt changes create immutable versions and never mutate
historical run definitions.

## 18. Consequences

Benefits:

- deterministic local evaluation minimizes environmental noise;
- adapter boundaries preserve model and framework independence;
- hidden archetypes measure UI generalization;
- strict state-based scoring produces defensible research evidence;
- feature flags permit controlled staging trials without weakening benchmark
  safety.

Costs:

- five mock UI profiles and an independent oracle are substantial work;
- browser determinism and cross-platform parity require ongoing maintenance;
- real staging degradation cannot be quantified until authorized targets and
  credentials exist;
- ACL isolation and private holdout operations require documented human
  procedures beyond ordinary CI.

## 19. Deferred decisions

- Exact staging target adapters and contractual SLAs, once partner access
  exists.
- Production auto-commit, which is disabled for the initial release.
- The private profile-package format beyond the public adapter boundary.
- Automated prompt evolution after the measurement instrument is stable.
