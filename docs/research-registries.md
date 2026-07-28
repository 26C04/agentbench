# Research registries and experiment tracks

T12 makes model choice, generation settings, prompt choice, and track rules
explicit immutable research variables. Registry and research records use strict
canonical JSON, schema versions, domain-separated SHA-256 content IDs, and
stable non-reflecting error codes.

## Registry storage

A registry root has this layout:

```text
models/objects/<registration-id>.json
prompts/objects/<prompt-version-id>.json
prompts/events/<activation-event-id>.json
prompts/heads/<prompt-id>.json
prompts/.lock
```

Model registrations bind a T10 `ModelDescriptor` to exact
`GenerationSettings`; changing either changes the registration ID. Prompt
versions bind prompt ID, semantic version, content, and content digest. Reusing
one semantic version with different content is rejected.

Object and event files are immutable. An exact second write is idempotent, but
existing different bytes are never overwritten. Reads verify canonical bytes,
record schema, content ID, and the filename/content-ID match. Mutable prompt
heads are replaced atomically while the prompt registry lock is held.

Activation is append-only. `activate` writes a linked, content-addressed event
and then advances the future-facing head. `rollback` finds the nearest prior
distinct prompt version and appends a rollback event; it does not rewrite a
prompt, prior event, run definition, or result. History validation requires
contiguous sequence numbers, an acyclic chain, and every immutable event for
that prompt to be reachable from its head. Repointing a head to an older valid
event therefore fails as registry corruption instead of hiding later history.
Events for other prompt IDs are separate histories.

## CLI

All successful responses and registry validation failures are deterministic
single-line JSON. Prompt listing returns identities and digests without prompt
content; `show` is the explicit content-reading operation.

```console
agentbench model probe --provider local --model-id model-a
agentbench model register --registry .agentbench-registry \
  --provider local --model-id model-a
agentbench model list --registry .agentbench-registry

agentbench prompt add --registry .agentbench-registry \
  --prompt-id common --version 1.0.0 --content prompts/common.txt
agentbench prompt list --registry .agentbench-registry --prompt-id common
agentbench prompt show --registry .agentbench-registry <prompt-version-id>
agentbench prompt activate --registry .agentbench-registry \
  --prompt-id common <prompt-version-id>
agentbench prompt rollback --registry .agentbench-registry --prompt-id common
```

Use `--content -` to read UTF-8 prompt content from standard input. Model
`probe` and `register` run through the narrow `ModelProbe` protocol supplied by
a provider integration. Without one they fail with
`registry.model_probe_unavailable`; provider exceptions are reduced to
`registry.model_probe_failed` and their text is not reflected. The CLI process
wiring for a concrete provider belongs to T11.

## Common Prompt track

An `ExperimentManifest` content-addresses the experiment ID, track, common
prompt version, browser-tool contract version, budget value and budget ID,
dataset fingerprint and schema version, evaluation split, and a sorted unique
candidate set. Each candidate binds a model registration.

The Common Prompt track allows no candidate prompt override and no optimization
evidence. Every candidate therefore runs with the manifest's exact prompt,
tool, budget, and dataset controls. A model-specific override fails with
`research.common_prompt_override`.

## Tuned track and leakage prevention

The Tuned track is evaluated only on the selection split. A candidate may keep
the common prompt, but a model-specific prompt override must:

- differ from the common prompt version;
- declare at least one immutable optimization study;
- declare every evidence source as the development split; and
- use a dataset fingerprint different from the evaluation dataset fingerprint.

Evidence without an override is also rejected. Labeling the selection dataset
as development is insufficient because the fingerprint equality check still
fails. Selection/final evidence and non-blind Tuned evaluation fail with
`research.optimization_leakage`.

Common and Tuned result records are separate strata. Aggregation rejects mixed
tracks even when their metrics otherwise match.

## Deterministic selection

A `SelectionRule` contains one primary criterion followed by explicitly ordered,
unique tie-break criteria. Each criterion declares whether higher or lower is
better. Candidate selection validates that the result records:

- contain exactly one record for every manifest candidate;
- have unique candidate and run-definition IDs;
- bind the same manifest, dataset fingerprint, and track; and
- contain every declared metric for each eligible candidate.

Ineligible candidates are excluded. Eligible candidates are ordered by the
primary criterion, then each tie-breaker in declaration order, and finally by
ascending candidate ID. That final lexical order makes exact ties independent
of input order. The decision records the selected/ranked candidates plus the
content IDs of the manifest, rule, and canonical result-record set, so the
selection is reproducible from those inputs.

## Complete run provenance

`build_run_definition` resolves a manifest candidate and requires the exact
registered model and effective prompt. The content-addressed `RunDefinition`
binds:

- candidate ID, model registration ID/schema, and generation-settings
  fingerprint;
- prompt version ID/schema and browser-tool contract version;
- budget content ID/schema;
- dataset fingerprint/schema; and
- research track plus manifest ID/schema.

Changing any bound value changes the definition ID. Prompt activation and
rollback affect only later resolution; an existing run continues to reference
its original prompt version. A reproducible evaluation retains the canonical
manifest and run-definition bytes, referenced registry objects, candidate
result records, and selection rule.
