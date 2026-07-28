# T11: Ollama Adapter and Bounded Tool Loop

## Goal

Provide the first real local-model implementation without making Ollama a
benchmark dependency outside its adapter.

## Scope

- Probe Ollama availability and model metadata.
- Convert the internal prompt/tool contracts to supported Ollama requests.
- Parse native tool calls or a strictly validated fallback action envelope.
- Execute a bounded observe/decide/tool/result loop.
- Apply T03 time, call, error, and repeated-action limits.
- Capture usage fields when supplied and explicitly mark unavailable fields.
- Record model tag, digest, endpoint identity, settings, and adapter version.
- Mark real-model tests `local_model` and exclude them from default CI.

## Acceptance criteria

- Absence or version incompatibility produces a typed probe failure.
- Malformed or unknown tool calls never reach the browser adapter.
- Loop termination is deterministic for the same mocked response stream.
- Endpoint URLs and response errors are redacted before persistence.
- The adapter cannot access simulator or oracle internals.
- Switching adapters requires configuration, not core-code changes.

## Pure-function tests

- Internal tool schema to Ollama schema conversion.
- Response/tool-call parsing, including malformed and adversarial payloads.
- Stop-reason and usage normalization.
- Repeated-action and consecutive-error termination.
- Model metadata normalization and digest selection.

## Integration tests

- Mock HTTP response streams for success, abstention, malformed calls, time
  exhaustion, and provider errors.
- An opt-in smoke test against a locally installed Ollama model.
