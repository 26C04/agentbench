# Private profile packages and seeded resilience

T07 keeps final UI implementations replaceable and sealed. The public
repository defines the adapter and deterministic controls; it does not contain
the final D/E labels, templates, fixtures, profile identifiers, or expected
state.

## External package contract

A private Python distribution registers a factory or package object in:

```toml
[project.entry-points."agentbench.profile_packages.v1"]
sealed-ui = "sealed_profiles:build_package"
```

The object implements `ProfilePackage` from `agentbench.profile_packages`.
Its manifest declares:

- profile-package API version;
- simulator protocol version;
- immutable package version;
- privileged visibility; and
- the number of renderers it provides.

Each renderer receives only `AgentPageModel` business data and a
`ProfileRenderDirective`. Neither type contains expected actions, oracle
state, ground truth, dataset labels, or credentials. The package may therefore
move between an isolated local directory and an installed private wheel
without changing simulator, browser, runner, or oracle protocols.

Discovery is deterministic by entry-point and package identity. API,
simulator-version, visibility, count, duplicate package, and duplicate profile
mismatches fail closed with stable codes that do not reflect private values.
Registry enumeration and resolution require the same opaque control authority
used by the simulator. The non-privileged status API exposes only a readiness
boolean.

Tests use synthetic conformance renderers. They are not copies or descriptions
of the final D/E implementations.

## Agent-visible boundary

The browser receives ordinary HTML/accessibility content. Before a private
render is returned, the core rejects benchmark-only vocabulary, private
profile identity, perturbation identity, expected-action metadata, and ground
truth metadata. Agent HTTP failures use ordinary generic states such as
`pending`, `attention_required`, `unavailable`, and the simulator's normal
session-expired outcome.

No public CLI command discovers or lists the private entry-point group.
Detailed package manifests and renderers remain on the privileged runner path.

## Standard and resilience suites

`standard` and `resilience` are separate `SuiteMode` values and produce
separate plans and evidence. Standard mode always has an empty application
list, regardless of seed or installed declarations.

Resilience mode derives selection, trigger occurrence, and parameters from:

```text
SHA-256("agentbench-resilience-v1" || uint64 seed || dimension name)
```

Only declared dimensions can vary:

| Dimension | Internal effect |
| --- | --- |
| delayed update | One deterministic generic pending response |
| interrupting dialog | One seeded render directive for an ordinary dialog |
| label/DOM reorder | Seeded label variant and DOM rotation |
| session expiry | Advance exactly to T05's active-session expiry boundary |
| deterministic first failure | One generic retryable action failure |
| download failure | One generic unavailable download |

Applications are ordered by their declared integer order and then dimension
identity. Multiple due applications are recorded in that order. No
wall-clock, process-global random source, sleep, or network timing affects the
plan.
The default interrupting-dialog declaration is a `PAGE_RENDER` event. When its
seeded occurrence is due, `render_resilient_page` passes
`show_interruption=True` into the external renderer exactly once. Explicit
action-event declarations remain supported by the HTTP adapter as a generic
attention-required response.

T04 supplies the explicit unsigned 64-bit scenario seed. T05 remains the only
owner of sessions and business mutation state: expiry advances its
deterministic clock, and adversity never changes the row-count mutation
semantics.

## Evidence and reset

The agent-facing origin does not mount evidence or reset routes. The separate
control listener adds:

```text
GET  /control/run-evidence
POST /control/reset
```

The evidence response contains the privileged seed, selected dimensions,
parameters, trigger indices, and every application sequence. Reset replays the
immutable T05 fixture and clears all resilience counters and evidence. The
same post-reset interactions reproduce the same fixed-seed effects.

Focused verification:

```console
uv run pytest tests/test_profile_packages.py tests/test_resilience.py
uv run pytest tests/test_resilience_http.py
```
