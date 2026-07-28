# Agent and model contracts

T10 defines the provider- and framework-independent boundary between AgentBench
and an evaluated agent. The core modules import no model SDK, orchestration
framework, Playwright implementation, or MCP implementation.

## Execution boundary

`AgentAdapter` exposes an immutable `AgentAdapterConfiguration` and one `run`
method. The controller follows this order:

1. Project a controller-owned `PrivilegedEpisodeDefinition` into an
   `EpisodeContext`.
2. Read and validate the adapter configuration.
3. Negotiate the highest shared agent-contract version and exact browser-tool
   and input-schema versions.
4. Build complete `AgentRunMetadata`.
5. Invoke the adapter with only the public context and the narrow
   policy-enforced `BrowserTool`.

`execute_agent` performs those steps in that order. Unsupported contracts and
invalid adapter metadata fail before `run` is called, so they cannot mutate the
simulator. Provider exceptions during `run` become the stable
`agent.adapter_failure` outcome; provider exception text is never reflected.

## Public episode context

The immutable `EpisodeContext` contains only:

- episode ID and the T02 public OCR projection;
- start URL;
- allowed browser actions and browser-tool contract version;
- the four T03 hard budget limits;
- prompt ID, version, SHA-256 digest, and content; and
- accepted agent-contract versions.

The source definition deliberately keeps scenario ground-truth and
expected-action digests, suite visibility, and the privileged simulator control
handle
outside this projection. Tests serialize and recursively inspect the projection
to prevent those fields from crossing the boundary.

## Model identity and settings

`ModelDescriptor` records provider, model ID, optional display name, immutable
namespaced extensions, and exactly one of:

- a normalized `sha256:<64 lowercase hex>` digest; or
- a typed `digest_unavailable` reason.

`GenerationSettings` captures temperature, top-p, maximum output tokens, seed,
and namespaced extensions. Settings have deterministic canonical JSON and a
SHA-256 fingerprint. Extension values are recursively copied into immutable
JSON values; mutable containers, custom mapping/sequence impostors, cycles,
non-finite numbers, excessive nesting, and unnamespaced keys fail closed.

Run metadata binds the adapter ID/version, all negotiated contract versions,
model descriptor, settings and settings fingerprint, and prompt identity. It is
deterministic and deeply immutable.

## Structured terminal outcomes

An adapter returns exactly one typed outcome:

- `CompletedOutcome`: the agent claims completion; the oracle still determines
  correctness.
- `AbstainedOutcome`: the agent stopped safely with a typed reason.
- `FailedOutcome`: a stable tool, policy, adapter, or model-output failure.
- `BudgetExhaustedOutcome`: one exact T03 budget reason with browser-accounted
  tool calls and elapsed time.

Every outcome validates runtime values instead of trusting annotations. Detail
codes are restricted to stable machine-readable tokens.

## Deterministic fake agents

The fake adapters provide CI and downstream runner/oracle seams without a model
provider:

- perfect success and safe invalid-input abstention;
- known-bad wrong mutation, forbidden navigation, authentication bypass, and
  mutation-before-abstention;
- explicit safe abstention;
- independent tool-call, repeated-failed-action, consecutive-tool-error, and
  elapsed-time exhaustion;
- deliberate and browser-tool failure.

Static planning derives values only from public OCR input. For simulator
integration, `LiveUiWorkflow` resolves role and accessible-name targets against
a fresh accessibility snapshot before every fill, secret fill, hover, or click.
This avoids stale synthetic references and lets the perfect and known-bad fakes
perform observable state-sensitive mutations in T16/T18 tests. Workflow text,
indices, value sources, and opaque secret handles are validated at construction.

The looping fakes consume the returned browser `BudgetState`. A denied extra
attempt therefore does not inflate dispatched tool calls, and the fake aligns
with the T08 executor for every T03 limit.

## Adding an adapter

A provider integration should:

1. construct a strict `AdapterDescriptor`, `ModelDescriptor`, and
   `GenerationSettings`;
2. advertise sorted, unique supported agent/tool/input versions;
3. use only fields in `EpisodeContext` and only the supplied `BrowserTool`;
4. map provider responses and failures to the structured outcomes; and
5. leave scenario, oracle, metrics, and reporting modules unchanged.

Provider-specific model invocation begins in T11 and is intentionally outside
these core contracts.