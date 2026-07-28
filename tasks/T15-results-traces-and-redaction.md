# T15: Immutable Results, Traces, and Privacy Controls

## Goal

Persist enough evidence to reproduce and audit results while enforcing
environment-specific privacy rules.

## Scope

- Define versioned run, episode, tool-event, artifact, and checkpoint schemas.
- Write artifacts atomically to a configured directory outside the source
  tree by default.
- Benchmark mode: retain permitted full traces and screenshots.
- Staging mode: redact credentials and business values; screenshots on failure
  only.
- Production mode: aggregate-only output by default.
- Add structural redaction before serialization plus defense-in-depth sentinel
  scanning.
- Export anonymized summaries with stable paired IDs that do not reveal
  private scenario/profile identities.
- Record hashes for artifacts and effective run configuration.

## Acceptance criteria

- A crash leaves either the previous valid file or a valid new file, never a
  silently truncated record.
- Raw credentials never reach the serialization boundary.
- Staging business-value fields and screenshots follow the declared policy.
- Production defaults cannot be relaxed by an unrelated debug flag.
- Shared exports cannot be joined back to private identifiers using fields
  present in the export alone.
- Historical artifacts are append-only from normal commands.

## Pure-function tests

- Trace policy decision table by environment, outcome, and artifact type.
- Structural redaction for nested events and adapter extensions.
- Sentinel detection and safe replacement.
- Anonymized stable-ID derivation under a campaign-specific key.
- Artifact hash/manifests and schema-version migration rejection.

## Fault-injection tests

- Interrupted writes, disk-full simulation, and duplicate episode result.
- Exceptions containing credential or business sentinels.
