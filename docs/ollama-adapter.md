# Ollama Adapter and Bounded Tool Loop

The Ollama integration is isolated in `agentbench.ollama_adapter`. The
framework-neutral runner continues to depend only on `AgentAdapter`,
`EpisodeContext`, and `BrowserTool`; switching from a fake adapter to Ollama is
therefore configuration and construction work, not a core-code change.

## Compatibility and probe

`probe_ollama` checks three official local API endpoints before an adapter can
be constructed:

1. `GET /api/version` verifies availability and the adapter's minimum supported
   Ollama version, currently `0.3.1`.
2. `GET /api/tags` verifies the exact configured model tag and selects its
   immutable SHA-256 digest.
3. `POST /api/show` validates model metadata and requires the model to
   declare the `tools` capability. Models without it return the typed
   `model_incompatible` probe failure before `/api/chat` is called.

Absence, malformed versions, incompatible versions, missing models, and
malformed metadata produce an `OllamaProbeFailure` with a typed reason. Provider
exception messages and response bodies are never copied into that result. If
Ollama does not expose a valid model digest, the model descriptor explicitly
records `provider_not_exposed` instead of inventing an identity.

The production transport accepts only a loopback HTTP(S) origin. Paths, query
strings, fragments, user information, and non-loopback endpoints fail closed.
Persistent metadata contains only a SHA-256 identity of the canonical endpoint
origin, never the URL.

```python
from agentbench.ollama_adapter import (
    OllamaAdapter,
    OllamaProbeFailure,
    UrllibOllamaTransport,
    probe_ollama,
)

transport = UrllibOllamaTransport("http://localhost:11434")
probe = probe_ollama(transport, model_tag="qwen3:8b")
if isinstance(probe, OllamaProbeFailure):
    raise RuntimeError(probe.reason.value)

adapter = OllamaAdapter(probe=probe, transport=transport)
```

`UrllibOllamaTransport` uses the Python standard library. Ollama is not a
package dependency and no Ollama SDK type crosses the adapter boundary.

## Requests and tool calls

Every allowed `BrowserAction` is converted to an Ollama function schema with
`additionalProperties: false`. The request includes only the public episode
projection, public prompt, exact allowed-tool set, T03 budgets, model tag, and
normalized generation settings. Simulator control handles, oracle state,
ground truth, expected actions, and private profile data are not reachable
through `EpisodeContext`.

The adapter requests non-streaming responses (`stream: false`) for each model
turn. This avoids provider-specific partial tool-call assembly while still
supporting a deterministic multi-turn response sequence.

Native `message.tool_calls` are preferred. The complete call batch is parsed
and validated before the first browser dispatch, so one malformed or unknown
call prevents every call in that response from reaching the browser. A model
without reliable native tool parsing may return exactly one of these fallback
JSON envelopes, with no Markdown or extra keys:

```json
{"type":"tool_call","name":"browser_click","arguments":{"ref":{"page_id":"page-1","snapshot_id":"snapshot-1","element_id":"submit"}}}
```

```json
{"type":"complete"}
```

```json
{"type":"abstain","reason":"human_required"}
```

Unknown tools, disallowed known tools, wrong argument types, missing fields,
extra fields, prose, fenced JSON, and invalid abstention reasons fail closed.

## Loop and budgets

Each successful parse yields a completion, abstention, or one or more typed
browser requests. Browser results are normalized into safe tool messages and
fed into the next turn. The loop has at most `max_tool_calls + 1` model turns
and an adapter hard cap of 64 turns. It applies the T03 source-of-truth
decision function before every browser
dispatch and after every result:

- elapsed-time limit, including model request latency;
- tool-call limit;
- consecutive tool-error limit;
- repeated failed-action limit using the browser contract's value-hiding
  action signature.

At a limit, the adapter returns `BudgetExhaustedOutcome` with the exact T03
reason. A provider failure, malformed model response, or browser boundary
failure returns only stable detail codes; response or exception text is not
persisted.

The clock and JSON transport are injectable. Mocked response sequences use a
fixed clock in tests, making outcome, request payload, usage, and provenance
byte-identical across repeated runs.

## Usage and provenance

For every generated turn, `prompt_eval_count` and `eval_count` are normalized
and accumulated. The total is derived only when both counts are valid. Missing
or malformed fields carry an explicit per-field reason:

- `provider_not_supplied`;
- `provider_value_invalid`;
- `pre_generation_failure`.

`OllamaAdapter.last_run_provenance` is immutable and records:

- adapter version;
- exact model tag and digest disposition;
- hashed endpoint identity;
- Ollama server version and model capabilities;
- generation-settings fingerprint;
- normalized provider done reason when safe;
- model-turn count, terminal reason, and usage.

The framework-neutral `execute_agent` result independently records the T10
adapter, model, prompt, contract, and generation-setting identity.

## Opt-in local smoke test

The real-model smoke test is marked `local_model`, so the default quality job
continues to exclude it. To check a locally installed model explicitly in
PowerShell:

```powershell
$env:AGENTBENCH_OLLAMA_MODEL = "qwen3:8b"
uv run pytest -m local_model tests/test_ollama_adapter.py
```

The test probes the loopback server and configured model. All other Ollama
tests use deterministic in-process transports and remain in the default CI
suite.
