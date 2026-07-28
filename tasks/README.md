# AgentBench Implementation Plan

This plan turns [ADR-0001](../adr/0001-local-edi-agent-benchmark-architecture.md)
and [ADR-0002](../adr/0002-stability-assessment-protocol.md) into reviewable
work packages. A task is complete only when its acceptance criteria and tests
pass; creating a file or command stub is not completion.

## Delivery principles

- Preserve a framework-independent core. Provider and browser libraries live
  behind protocols.
- Treat scenarios, prompts, models, policies, and reports as versioned data.
- Keep the oracle on a privileged path unavailable to the evaluated agent.
- Fail closed on missing configuration, unknown schema versions, and invalid
  permission combinations.
- Test pure decision logic directly and exhaustively.
- Keep real-model and real-staging execution opt-in; CI must be deterministic.

## Work packages

| ID | Work package | Depends on | Primary result |
| --- | --- | --- | --- |
| [T01](T01-project-scaffold-and-quality.md) | Project scaffold and quality | — | OCRBench-aligned Python/CI baseline |
| [T02](T02-input-contract.md) | Versioned input contract | T01 | OCRBench-compatible JSON boundary |
| [T03](T03-runtime-policy.md) | Runtime configuration and policy | T01 | Fail-closed environment/commit policy |
| [T04](T04-dataset-and-fingerprints.md) | Dataset manifests and fingerprints | T02 | Reproducible split and case identity |
| [T05](T05-simulator-domain-and-auth.md) | Simulator domain, auth, and atomicity | T02, T03 | Deterministic transactional backend |
| [T06](T06-known-ui-profiles.md) | Three known UI profiles | T05 | Public development web sites |
| [T07](T07-holdout-and-resilience.md) | Holdouts and resilience controls | T04, T05 | Hidden profiles and seeded adversity |
| [T08](T08-browser-tool-contract.md) | Browser tool protocol and adapters | T03, T06 | Playwright and MCP-compatible boundary |
| [T09](T09-credential-provider.md) | Opaque credential provider | T03, T08 | Model-safe authentication |
| [T10](T10-agent-and-model-contracts.md) | Agent/model contracts | T02, T08 | Framework-neutral evaluation API |
| [T11](T11-ollama-adapter.md) | Ollama adapter and tool loop | T09, T10 | First real local-model runner |
| [T12](T12-research-registries.md) | Model/prompt registries and tracks | T04, T10 | Reproducible Common/Tuned experiments |
| [T13](T13-oracle-and-failures.md) | Oracle and failure taxonomy | T05, T07 | Strict state-based episode verdicts |
| [T14](T14-metrics-and-statistics.md) | Metrics and statistical comparisons | T13 | Research-grade aggregate evidence |
| [T15](T15-results-traces-and-redaction.md) | Results, traces, and redaction | T03, T13 | Privacy-aware immutable artifacts |
| [T16](T16-benchmark-runner.md) | Episode and suite runner | T07–T15 | Budgeted, reproducible execution |
| [T17](T17-cli-and-reporting.md) | CLI and reports | T12, T14–T16 | Complete operator surface |
| [T18](T18-ci-and-browser-e2e.md) | Deterministic CI and browser E2E | T06, T08, T13, T16 | Cross-platform test pipeline |
| [T19](T19-isolation-and-staging.md) | Final isolation and staging readiness | T09, T15–T17 | ACL runbook and safe staging path |
| [T20](T20-stability-verifier.md) | Stability verifier | T14, T17–T19 | Evidence-backed stability verdict |

`T07–T15` in the T16 dependency means each of those contracts must be
available before the runner is considered complete. Partial vertical slices
are encouraged earlier.

## Suggested delivery waves

### Wave 1: Measurement substrate

T01–T05. Establish reproducible packaging, contracts, policy, datasets, and
transaction semantics before building agent behavior.

### Wave 2: UI and capability boundary

T06–T10. Deliver known mock sites, holdout/resilience infrastructure, safe
browser capabilities, opaque credentials, and framework-independent agent
interfaces.

### Wave 3: Research execution

T11–T17. Add the first real model, registries, oracle, metrics, traces, runner,
and operator/reporting commands.

### Wave 4: Instrument qualification

T18–T20. Harden CI, document isolated/staging operation, and implement the
formal stability campaign.

## Human-operated prerequisites

These are tracked separately because code cannot complete them autonomously.

| ID | Human operation | Needed by |
| --- | --- | --- |
| H01 | Approve public mock UI content as non-confidential | T06 |
| H02 | Create and protect final-evaluation Windows account | T19 |
| H03 | Apply and independently verify NTFS ACLs | T19, T20 |
| H04 | Provision authorized staging URL and least-privilege credentials | T19 |
| H05 | Approve staging `commit_policy=auto` for a bounded trial, if desired | T19 |
| H06 | Supply the second OS runner and retain campaign artifacts | T18, T20 |
| H07 | Perform the five-profile stability audit and sign the report | T20 |

## Definition of done for the first research release

- All T01–T20 acceptance criteria pass.
- H01–H03, H06, and H07 are complete.
- The public benchmark supports 60 development, 30 selection, and 100 final
  episodes per repeat with the declared fingerprints.
- Common Prompt and Tuned tracks are reported separately.
- A fixed candidate completes three final repeats.
- `verify-stability --runs 20` returns `STABLE`; `UNSTABLE` or `INCONCLUSIVE`
  blocks research claims that depend on instrument stability.
- Staging can remain unconfigured; its absence must not weaken or block the
  local benchmark.
