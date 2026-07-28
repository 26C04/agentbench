# T10: Framework-Independent Agent and Model Contracts

## Goal

Define an evaluation boundary that can host different agent frameworks and
model providers without changing benchmark logic.

## Scope

- Define `AgentAdapter`, episode context, allowed tool set, budget, and
  structured outcome protocols.
- Define `ModelDescriptor` and generation settings with provider-neutral
  fields plus namespaced extensions.
- Require immutable model digest when available and an explicit
  `digest_unavailable` reason otherwise.
- Add deterministic perfect, known-bad, abstaining, looping, and failing fake
  agents.
- Prevent agents from receiving scenario ground truth, expected action, suite
  visibility, or privileged simulator handles.
- Provide compatibility/version negotiation for adapter and tool contracts.

## Acceptance criteria

- Core runner tests use only protocols and fakes, not a model SDK.
- A new provider can be added without modifying scenario, oracle, metrics, or
  report modules.
- Fakes deterministically exercise success, bad mutation, forbidden action,
  timeout/loop, tool failure, and safe abstention.
- Unsupported contract versions fail before episode mutation.
- Run metadata records adapter, model, settings, prompt, and tool versions.

## Pure-function tests

- Capability and version negotiation.
- Context projection that excludes privileged fields.
- Model descriptor normalization and digest policy.
- Structured outcome validation.
- Fake-agent action planning from public fixtures.

## Out of scope

Provider-specific generation and tool-calling behavior begins with Ollama in
T11.
