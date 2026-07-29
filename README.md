# AgentBench

AgentBench is a framework-independent research benchmark for AI agents that
turn versioned OCR output into safe, correct EDI operations through a browser
UI. OCR quality itself is evaluated by the sibling OCRBench project; this
repository evaluates the downstream agent.

The first implementation targets deterministic local mock EDI sites. The same
agent-facing browser and credential contracts are designed to support later
staging validation without coupling the benchmark to a specific agent
framework or model provider.

## Status

The architecture and implementation plan are defined, and implementation is
underway. The T01 project scaffold, T02 versioned input contract, T03 runtime
policy, T04 reproducible dataset manifests, T05 deterministic simulator domain
and authentication, T06 known public UI profiles, and T07 private
profile/resilience boundaries are complete. T08 adds the provider-independent,
policy-enforced browser tool contract and adapters. T09 adds scoped opaque
credential handles, direct secret fill, typed human-required authentication,
and artifact redaction. T10 adds strict public agent/model contracts, version
negotiation, complete run identity, and deterministic fake agents. T11 adds the
first real local-model integration: a probed Ollama adapter with strict native
or fallback tool parsing, all four T03 loop budgets, explicit usage
availability, and redacted reproducibility provenance. T12 adds immutable model
and prompt registries, Common/Tuned track validation, and deterministic
candidate selection. T13 adds strict privileged state scoring and the
deterministic failure taxonomy. T14 adds research-grade metrics, Wilson
intervals, explicit generalization and resilience deltas, resource summaries,
and reproducible paired statistical comparisons. T15 adds canonical results,
traces, privacy controls, and crash-safe artifacts. T16 adds the deterministic,
resumable episode/suite runner; T17 adds verified reports and the operator CLI;
T18 adds cross-OS deterministic browser CI and a typed immutable qualification
adapter; and T19 adds execution-safety, isolation, and staging boundaries. Human
and external final-evaluation prerequisites remain pending.

- [Architecture decision](adr/0001-local-edi-agent-benchmark-architecture.md)
- [Input contract compatibility](docs/input-contract-compatibility.md)
- [Dataset manifests and fingerprints](docs/dataset-manifests.md)
- [Known public UI profiles](docs/known-ui-profiles.md)
- [Private profile packages and resilience](docs/profile-packages-and-resilience.md)
- [Browser tool contract and adapters](docs/browser-tool-contract.md)
- [Opaque credentials and safe authentication](docs/credential-provider.md)
- [Results, traces, redaction, and artifacts](docs/results-and-artifacts.md)
- [Agent and model contracts](docs/agent-model-contracts.md)
- [Ollama adapter and bounded tool loop](docs/ollama-adapter.md)
- [Research registries and experiment tracks](docs/research-registries.md)
- [Metrics and statistical comparisons](docs/metrics-and-statistical-comparisons.md)
- [Final-evaluation isolation and staging readiness](docs/final-evaluation-isolation-and-staging.md)
- [Deterministic browser CI and Windows runbook](docs/browser-ci.md)
- [Stability assessment protocol](adr/0002-stability-assessment-protocol.md)
- [Implementation plan](tasks/README.md)

## Core research questions

- Which model performs best under the same prompt, tools, and budget?
- How much can model-specific prompt tuning improve performance?
- How well does an agent generalize from three known EDI profiles to two
  hidden holdout profiles?
- How much does deterministic UI adversity degrade performance?
- Can the benchmark itself remain deterministic, sensitive to real failures,
  safe, and reproducible across supported operating systems?

## Planned quality baseline

The project follows OCRBench's Python and CI conventions: Python 3.14, `uv`,
Hatchling, a `src/` layout, Pydantic, `argparse`, Ruff, strict Mypy, pytest
with at least 80% total coverage, Lefthook, and GitHub Actions.
