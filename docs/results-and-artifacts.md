# Results, traces, redaction, and artifact storage

T15 exposes versioned contracts through `agentbench.results` for run and episode
records, normalized browser events, controller-owned artifact metadata,
checkpoints, anonymous aggregate summaries, manifest history, and verified
snapshots. JSON is finite, exact-schema, canonical, size/depth bounded, and
content-addressed. Parsers distinguish unsupported versions, non-canonical
bytes, malformed contracts, and digest mismatches with stable non-reflecting
reason codes.

## Privacy and sanitization

| Environment | Ordinary records/artifacts | Screenshots | Aggregate + manifest |
| --- | --- | --- | --- |
| Benchmark | Credential-safe | Credential-safe or stronger | Credential-safe |
| Staging | Credential + business redaction | Failure only; trusted business-redacted claim | Business-redacted |
| Production | Omit | Omit | Anonymous aggregate only |

`ArtifactSanitizer.sanitize_for` is the construction boundary. A
`SanitizedPayload` profile or digest is not trusted by itself: every final
write, bundle preflight, and manifest re-read re-runs structural sanitization
and requires the value, profile, and digest to match exactly. The final
canonical bytes are also scanned for configured raw and JSON-escaped sentinels.
Credential-like runtime key impostors fail closed. Staging business fields such
as customer, delivery, quantity, company, material, and part identifiers are
redacted structurally.

Production configuration identity is not the raw effective-configuration hash.
`CampaignAnonymizer.configuration_fingerprint(...)` accepts only a canonical
business-redacted payload and derives a domain-separated HMAC fingerprint. Its
generic `anonymize(namespace=..., identifier=...)` adapter uses an explicit
namespace allowlist, so private identifiers are not linkable across campaigns
or namespaces.

`AggregateMetrics` schema v1 is a fixed count/rate DTO. Counts reconcile to the
episode total, rates are deterministically derived, and the summary outcome is
derived with failure taking precedence over incomplete. Production rejects two
summaries with the same anonymous profile/scenario, public model, and
configuration fingerprint. T17 richer exports must use a new schema version and include
explicit research provenance (track, candidate/run definition, dataset split,
suite/stratum, and repeat) rather than hiding those dimensions in a hash.

## Trusted screenshots and generic content

Raw caller-supplied screenshot bytes are never an artifact capability. An
episode-scoped `ControllerScreenshotSource` claims a T08 `ScreenshotResult`
from the same privileged controller session and returns a live
`TrustedScreenshotAttachment`. An evidence-capturing browser wrapper is
expected to claim immediately after the delegate returns a screenshot, retain
the opaque attachment in an episode-local collector, and return only the
original safe result to the agent. Claims bind run, episode, controller artifact
ID, URL digest, exact content hash and size, dimensions, and redaction profile.
Exact retries are idempotent; swapped content, duplicate controller IDs with
different metadata, cross-episode reuse, parsed proofs, duck objects, and raw
bytes are rejected.

PNG validation is deliberately narrow and bounded: signature, first/single
13-byte IHDR, exact bounded dimensions, 8-bit non-interlaced RGB/RGBA, CRCs,
contiguous non-empty IDAT, final empty IEND, no trailing bytes, no ancillary
metadata chunks, and bounded decompression to the exact expected scanline size.
Staging additionally requires the controller's `business_redacted` attestation;
T15 cannot infer pixel-level business redaction from image bytes.

Non-screenshot binary artifacts are denied. Generic content is accepted only as
an `application/json` `SanitizedPayload` whose exact canonical bytes match its
metadata hash and the active privacy decision. Consumers load it with
`ArtifactStore.load_verified_json_artifact(snapshot, record_id)`, which accepts
only a current verified-manifest member and never returns arbitrary bytes.
All reads are bounded before parsing: canonical records are limited to 8 MiB
and content blobs to 64 MiB. Manifest-declared sizes above those caps fail
before the file body is read.

## Bundles, checkpoints, and manifests

Episode bundles preflight every record, reference, business key, payload,
content hash/size, sentinel, PNG, and source claim before the first write. They
then publish content blobs, events and artifact metadata, and the terminal
episode. A predictable validation failure therefore leaves no bundle orphan. A
process or machine crash can still interrupt a multi-file append and leave
immutable unreferenced files; only the atomically published latest manifest is
the visibility boundary, so verified readers ignore those files. Recovery
replays the identical bundle safely; reclamation should quarantine only files
proven unreachable from every retained manifest.

Artifacts are unique by `(run_id, episode_id, artifact_id)`. Events are
contiguous and time-ordered. Checkpoints are contiguous, hash-linked,
monotonic in time, list only episodes completed by their timestamp and visible
through the latest fully verified manifest graph, carry the deterministic
earliest failure, and use exact cumulative completed sets. Hand-placed or
crash-orphaned episode files do not alter checkpoint state.
Successor manifests are time-ordered cumulative supersets. New timestamped
records must be strictly later than the previous manifest, preventing later
backdated evidence from invalidating an older checkpoint.

A manifest contains actual canonical file entries with kind, schema, portable
relative path, digest, size, and run/configuration continuity. Its complete
ancestor chain must be present, ID-matched, time-monotonic, and entry-subset
consistent. Before screenshot publication, the Store persists an immutable,
content-bound authorization receipt derived from the live controller claim.
A first manifest commit normally validates the pending live claim; after a
crash, a new process may instead adopt a fully verified screenshot graph only
when its exact receipt is present. Hand-placed graphs without that receipt are
denied. The receipt relies on the output root ACL trust boundary rather than
claiming cryptographic writer authenticity. After the pointer commit the source
claim is acknowledged; an acknowledgement failure is observable and the
identical manifest can be retried. If the pointer already names that exact
verified manifest, recovery is idempotent even in a new process after the
controller has terminated.

`load_latest_verified_snapshot` independently rechecks the immutable files,
full hash chain, privacy policy, PNG structure, references, and graph. Its
private-marker `VerifiedArtifactSnapshot.graph_verified` means only storage
graph integrity; it does **not** mean the campaign is logically complete. T16
must compare against its frozen run plan and expected episode count before
claiming completion.

T16 serializes each suite under a dedicated cross-process execution lease and
publishes a unique reservation checkpoint before agent invocation. The lease is
held through invoke, result-first publication, and the trailing checkpoint, so a
second runner cannot convert a live attempt into an interrupted one. On restart,
recovery is deterministic: adopt an exact complete bundle named by the
reservation, adopt the sole verified direct manifest successor, then adopt the
sole exact next checkpoint. A remaining unresolved reservation becomes exactly
one `INTERRUPTED` invalid attempt. Partial, foreign, forked, or inconsistent
records fail closed before agent invocation. Results already visible through a
manifest are never replaced by checkpoint repair.

## Filesystem and trust boundary

The platform base is `%LOCALAPPDATA%/AgentBench/artifacts` on Windows and
`$XDG_STATE_HOME/AgentBench/artifacts` (falling back to
`~/.local/state/AgentBench/artifacts`) elsewhere. It is a container for ledgers,
not itself a ledger. A Store root is exactly one run's append-only ledger: it
has one `latest.json` pointer and one invariant manifest history. Normal callers
must use `ArtifactOutputConfig.for_run(...)`, which appends an opaque run-derived
segment below that base. Production callers instead use
`ArtifactOutputConfig.for_production_aggregate(...)` with a public model ID and
typed campaign-keyed configuration fingerprint; that ledger contains no private
run identity. `ArtifactOutputConfig.create(...)` accepts an explicit
non-production ledger root for recovery/tests. Platform-default selection
requires a complete `RunRecord` and applies the same opaque scoping. T16/T17
must never reuse one Store root for a second run, campaign, or frozen
configuration. Separate roots allow their manifests to advance independently.

Source-tree descendants, unsafe relative paths, and symlink escapes are
rejected. POSIX directories must
be mode `0700` and files are created `0600`. Windows deployments must protect
the root with a user/service-only ACL. T15 does not configure or verify Windows
ACLs; that protection is an explicit deployment precondition. Canonical hashes
provide integrity, not writer authenticity, so the externally established
filesystem ACL and controller process are the trust boundary.

Immutable writes use same-directory temporary files, file flush, atomic
no-replace publication, and directory flush. The latest pointer uses atomic
replace only after the immutable manifest is durable. POSIX directory `fsync`
is required. Windows uses `MoveFileExW` with write-through; file flush failures
and directory-handle close failures are fatal, while explicitly classified
unsupported/access-denied directory flush operations are best effort because
Windows does not provide POSIX directory durability semantics. Typed
disk-full/interruption/storage errors never reflect provider or
OS exception text. Cross-process locking gives manifest compare-and-swap a
single winner.