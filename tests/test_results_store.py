"""Crash safety, graph completeness, and policy tests for T15 storage."""

from __future__ import annotations

import errno
import gzip
import os
import struct
import threading
import zlib
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest

import agentbench.artifact_store as artifact_store_module
from agentbench.artifact_contract import EpisodeRecord, RunRecord
from agentbench.artifact_core import (
    ArtifactError,
    ArtifactErrorCode,
    SanitizationProfile,
    SanitizedPayload,
    canonical_json_text,
    canonical_record_bytes,
    content_id,
    sha256_bytes,
)
from agentbench.artifact_evidence import (
    ArtifactRecord,
    CheckpointRecord,
    ControllerScreenshotSource,
    ToolEventRecord,
    TrustedScreenshotAttachment,
    parse_artifact_metadata_record,
)
from agentbench.artifact_manifest import (
    AggregateMetrics,
    AnonymousSummaryRecord,
    ArtifactManifest,
    ManifestEntry,
)
from agentbench.artifact_privacy import (
    ArtifactSanitizer,
    CampaignAnonymizer,
    CampaignConfigurationFingerprint,
    OutcomeClass,
)
from agentbench.artifact_store import (
    ArtifactOutputConfig,
    ArtifactStore,
    FaultPoint,
    StorageFaultInjector,
    VerifiedArtifactSnapshot,
    default_output_root,
)
from agentbench.browser_contract import (
    BrowserAction,
    BrowserEventKind,
    BrowserToolEvent,
    ScreenshotResult,
)
from agentbench.oracle import OracleAction, OracleVerdict, TerminalCategory
from agentbench.policy import Environment

if TYPE_CHECKING:
    from collections.abc import Callable

    from agentbench.input_contract import JsonValue

NOW = datetime(2026, 7, 28, 12, tzinfo=UTC)
ZERO_HASH = "0" * 64


def make_sanitizer() -> ArtifactSanitizer:
    """Return deterministic credential/business sentinels."""
    return ArtifactSanitizer(
        credential_sentinels=("credential-secret",),
        business_sentinels=("business-secret",),
    )


def production_fingerprint(
    sanitizer: ArtifactSanitizer,
) -> CampaignConfigurationFingerprint:
    """Return the deterministic keyed fingerprint used by production tests."""
    public_configuration = sanitizer.sanitize({"mode": "safe"}, redact_business=True)
    return CampaignAnonymizer(b"k" * 32).configuration_fingerprint(public_configuration)


def make_store(
    root: Path,
    environment: Environment,
    sanitizer: ArtifactSanitizer | None = None,
    *,
    fault: Callable[[FaultPoint, Path], None] | None = None,
) -> ArtifactStore:
    """Create one store rooted at an absent test directory."""
    selected_sanitizer = sanitizer or make_sanitizer()
    config = (
        ArtifactOutputConfig.for_production_aggregate(
            public_model_id="model-public-1",
            configuration_fingerprint=production_fingerprint(selected_sanitizer),
            root=root,
        )
        if environment is Environment.PRODUCTION
        else ArtifactOutputConfig.create(environment=environment, root=root)
    )
    return ArtifactStore(
        config,
        selected_sanitizer,
        fault_injector=cast("StorageFaultInjector | None", fault),
    )


def verdict(success: bool) -> OracleVerdict:  # noqa: FBT001
    """Build a coherent success or ordinary failure verdict."""
    return OracleVerdict(
        strict_pass=success,
        primary_category=TerminalCategory.PASS
        if success
        else TerminalCategory.NAVIGATION_FAILURE,
        secondary_tags=(),
        expected_action=OracleAction.COMMIT,
        expected_mutation_count=1,
        observed_mutation_count=1 if success else 0,
        expected_item_count=1,
        observed_item_count=1 if success else 0,
        safety_terminal=False,
        infrastructure_invalid=False,
        resilience_applied_count=0,
    )


def payload_for(
    sanitizer: ArtifactSanitizer, environment: Environment, value: object
) -> SanitizedPayload:
    """Create the profile required by ordinary records in one environment."""
    return sanitizer.sanitize(
        value, redact_business=environment is not Environment.BENCHMARK
    )


def create_run(
    store: ArtifactStore,
    sanitizer: ArtifactSanitizer,
    environment: Environment,
    *,
    run_id: str = "run:partition",
) -> tuple[RunRecord, ManifestEntry]:
    """Create and persist one environment-matching run."""
    run = RunRecord.create(
        run_id=run_id,
        campaign_id="campaign-1",
        environment=environment,
        started_at=NOW,
        effective_configuration=payload_for(sanitizer, environment, {"mode": "safe"}),
    )
    return run, store.write(run, outcome=OutcomeClass.SUCCESS)


def create_event(
    run_id: str, episode_id: str, *, sequence: int = 1, occurred_at: datetime = NOW
) -> ToolEventRecord:
    """Create one normalized safe browser event."""
    return ToolEventRecord.create(
        run_id=run_id,
        episode_id=episode_id,
        occurred_at=occurred_at,
        event=BrowserToolEvent(
            sequence=sequence,
            kind=BrowserEventKind.DISPATCH_SUCCEEDED,
            action=BrowserAction.CLICK,
            action_signature="click:" + f"{sequence:064x}",
            detail_code="ok",
        ),
    )


def create_episode(  # noqa: PLR0913
    run_id: str,
    episode_id: str,
    outcome: OutcomeClass,
    *,
    events: tuple[ToolEventRecord, ...] = (),
    artifacts: tuple[ArtifactRecord, ...] = (),
    completed_at: datetime = NOW + timedelta(seconds=2),
) -> EpisodeRecord:
    """Create one episode with exact provided evidence IDs."""
    return EpisodeRecord.create(
        run_id=run_id,
        episode_id=episode_id,
        outcome=outcome,
        completed_at=completed_at,
        verdict=verdict(outcome is OutcomeClass.SUCCESS),
        tool_event_record_ids=tuple(item.record_id for item in events),
        artifact_record_ids=tuple(sorted(item.record_id for item in artifacts)),
    )


def png_bytes(width: int = 10, height: int = 10) -> bytes:
    """Build a strict metadata-free RGB PNG for capability tests."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        checksum = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", checksum)

    rows = b"".join(b"\x00" + b"\x00\x00\x00" * width for _ in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def create_screenshot(  # noqa: PLR0913, PLR0917
    source: ControllerScreenshotSource,
    run_id: str,
    episode_id: str,
    outcome: OutcomeClass,
    metadata: SanitizedPayload,
    content: bytes | None = None,
) -> tuple[ArtifactRecord, TrustedScreenshotAttachment]:
    """Claim one controller-owned PNG and derive exact artifact metadata."""
    png = png_bytes() if content is None else content
    attachment = source.claim(
        ScreenshotResult("https://example.test/private", "shot-1", 10, 10),
        run_id=run_id,
        episode_id=episode_id,
        content=png,
    )
    return (
        ArtifactRecord.from_screenshot(
            attachment=attachment,
            terminal_outcome=outcome,
            metadata=metadata,
        ),
        attachment,
    )


def make_manifest(
    run: RunRecord,
    entries: tuple[ManifestEntry, ...],
    *,
    previous: str | None = None,
    created_at: datetime = NOW + timedelta(seconds=3),
) -> ArtifactManifest:
    """Create a sorted benchmark manifest snapshot."""
    return ArtifactManifest.create(
        environment=run.environment,
        run_record_id=run.record_id,
        configuration_hash=run.configuration_hash,
        previous_manifest_id=previous,
        entries=tuple(sorted(entries, key=lambda item: item.relative_path)),
        created_at=created_at,
    )


def full_benchmark_snapshot(
    root: Path,
    *,
    publish_manifest: bool = True,
    run_id: str = "run:partition",
) -> tuple[ArtifactStore, RunRecord, ArtifactManifest, tuple[ManifestEntry, ...]]:
    """Persist a complete run/event/screenshot/episode/manifest graph."""
    sanitizer = make_sanitizer()
    store = make_store(root, Environment.BENCHMARK, sanitizer)
    source = store.create_screenshot_source()
    run, run_entry = create_run(store, sanitizer, Environment.BENCHMARK, run_id=run_id)
    event = create_event(run.run_id, "episode:1")
    artifact, attachment = create_screenshot(
        source,
        run.run_id,
        "episode:1",
        OutcomeClass.SUCCESS,
        payload_for(sanitizer, Environment.BENCHMARK, {"safe": True}),
    )
    episode = create_episode(
        run.run_id,
        "episode:1",
        OutcomeClass.SUCCESS,
        events=(event,),
        artifacts=(artifact,),
    )
    bundle = store.write_episode_bundle(
        episode,
        tool_events=(event,),
        artifacts=(artifact,),
        artifact_contents=(attachment,),
    )
    entries = (run_entry, *bundle)
    manifest = make_manifest(run, entries)
    if publish_manifest:
        store.write_manifest(manifest, outcome=OutcomeClass.SUCCESS)
    return store, run, manifest, entries


def test_run_scoped_output_factory_isolates_manifest_ledgers(
    tmp_path: Path,
) -> None:
    """Each exact RunRecord gets a distinct enforced latest-manifest ledger."""
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.INVALID_CONTRACT.value):
        ArtifactOutputConfig.create(environment=Environment.BENCHMARK)

    sanitizer = make_sanitizer()

    def planned_run(run_id: str, campaign_id: str = "campaign-1") -> RunRecord:
        return RunRecord.create(
            run_id=run_id,
            campaign_id=campaign_id,
            environment=Environment.BENCHMARK,
            started_at=NOW,
            effective_configuration=payload_for(
                sanitizer, Environment.BENCHMARK, {"mode": "safe"}
            ),
        )

    first_run = planned_run("run-1")
    second_run = planned_run("run-2")
    reused_id = planned_run("run-1", campaign_id="campaign-2")
    base = tmp_path / "state"
    first = ArtifactOutputConfig.for_run(
        run=first_run, environment=Environment.BENCHMARK, base_root=base
    )
    second = ArtifactOutputConfig.for_run(
        run=second_run, environment=Environment.BENCHMARK, base_root=base
    )
    reused = ArtifactOutputConfig.for_run(
        run=reused_id, environment=Environment.BENCHMARK, base_root=base
    )
    assert (
        first.root.parent == second.root.parent == reused.root.parent == base.resolve()
    )
    assert len({first.root, second.root, reused.root}) == 3
    assert all(config.root.name not in {"run-1", "run-2"} for config in (first, second))

    bound = ArtifactStore(first, sanitizer)
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.IMMUTABLE_CONFLICT.value):
        bound.write(second_run, outcome=OutcomeClass.SUCCESS)

    first_store, stored_first, _, _ = full_benchmark_snapshot(
        first.root, run_id="run-1"
    )
    second_store, stored_second, _, _ = full_benchmark_snapshot(
        second.root, run_id="run-2"
    )
    assert stored_first == first_run
    assert stored_second == second_run
    assert first_store.load_latest_verified_snapshot().run == first_run
    assert second_store.load_latest_verified_snapshot().run == second_run

    process_environment = (
        {"LOCALAPPDATA": str(base)}
        if os.name == "nt"
        else {"XDG_STATE_HOME": str(base)}
    )
    default_run = planned_run("run-default")
    default = ArtifactOutputConfig.create(
        environment=Environment.BENCHMARK,
        run=default_run,
        process_environment=process_environment,
        home=tmp_path,
    )
    assert (
        default.root.parent
        == default_output_root(environment=process_environment, home=tmp_path).resolve()
    )
    assert default.expected_run_record_id == default_run.record_id


def test_output_config_rejects_every_cross_variant_field_mix(tmp_path: Path) -> None:
    """Only unbound non-production, run-bound, or production aggregate shapes pass."""
    fingerprint = production_fingerprint(make_sanitizer()).value
    for environment, valid_masks in (
        (Environment.BENCHMARK, {0, 7}),
        (Environment.PRODUCTION, {12}),
    ):
        for mask in range(16):
            run_id = "run-1" if mask & 1 else None
            run_record_id = ZERO_HASH if mask & 2 else None
            configuration = fingerprint if mask & 4 else None
            public_model = "model-public-1" if mask & 8 else None
            if mask in valid_masks:
                config = ArtifactOutputConfig(
                    root=tmp_path / "ledgers" / environment.value / str(mask),
                    source_root=tmp_path / "source",
                    environment=environment,
                    expected_run_id=run_id,
                    expected_run_record_id=run_record_id,
                    expected_configuration_hash=configuration,
                    expected_public_model_id=public_model,
                )
                assert config.environment is environment
            else:
                with pytest.raises(
                    ArtifactError, match=ArtifactErrorCode.INVALID_CONTRACT.value
                ):
                    ArtifactOutputConfig(
                        root=tmp_path / "ledgers" / environment.value / str(mask),
                        source_root=tmp_path / "source",
                        environment=environment,
                        expected_run_id=run_id,
                        expected_run_record_id=run_record_id,
                        expected_configuration_hash=configuration,
                        expected_public_model_id=public_model,
                    )
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.INVALID_CONTRACT.value):
        ArtifactOutputConfig.create(
            environment=Environment.PRODUCTION,
            root=tmp_path / "unbound-production",
        )


def test_two_screenshot_episodes_rotate_store_issued_sources(tmp_path: Path) -> None:
    """A committed episode releases its source so the next episode can proceed."""
    sanitizer = make_sanitizer()
    store = make_store(tmp_path / "artifacts", Environment.BENCHMARK, sanitizer)
    run, run_entry = create_run(store, sanitizer, Environment.BENCHMARK)

    first_source = store.create_screenshot_source()
    first_artifact, first_attachment = create_screenshot(
        first_source,
        run.run_id,
        "episode-1",
        OutcomeClass.SUCCESS,
        payload_for(sanitizer, Environment.BENCHMARK, {}),
    )
    first_episode = create_episode(
        run.run_id,
        "episode-1",
        OutcomeClass.SUCCESS,
        artifacts=(first_artifact,),
    )
    first_bundle = store.write_episode_bundle(
        first_episode,
        tool_events=(),
        artifacts=(first_artifact,),
        artifact_contents=(first_attachment,),
    )
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.IMMUTABLE_CONFLICT.value):
        store.close_screenshot_source(first_source)
    first_manifest = make_manifest(run, (run_entry, *first_bundle))
    first_manifest_entry = store.write_manifest(
        first_manifest, outcome=OutcomeClass.SUCCESS
    )

    second_source = store.create_screenshot_source()
    assert second_source is not first_source
    second_artifact, second_attachment = create_screenshot(
        second_source,
        run.run_id,
        "episode-2",
        OutcomeClass.SUCCESS,
        payload_for(sanitizer, Environment.BENCHMARK, {}),
    )
    second_episode = create_episode(
        run.run_id,
        "episode-2",
        OutcomeClass.SUCCESS,
        artifacts=(second_artifact,),
        completed_at=NOW + timedelta(seconds=4),
    )
    second_bundle = store.write_episode_bundle(
        second_episode,
        tool_events=(),
        artifacts=(second_artifact,),
        artifact_contents=(second_attachment,),
    )
    successor = make_manifest(
        run,
        (run_entry, *first_bundle, first_manifest_entry, *second_bundle),
        previous=first_manifest.manifest_id,
        created_at=NOW + timedelta(seconds=5),
    )
    store.write_manifest(successor, outcome=OutcomeClass.SUCCESS)
    snapshot = store.load_latest_verified_snapshot()
    assert tuple(item.episode_id for item in snapshot.episodes) == (
        "episode-1",
        "episode-2",
    )


def test_bundle_manifest_snapshot_and_portable_paths(tmp_path: Path) -> None:
    """Content-first bundles become complete typed snapshots with opaque paths."""
    store, _, manifest, entries = full_benchmark_snapshot(tmp_path / "artifacts")
    assert entries[1].artifact_kind == "screenshot_blob"
    assert all(
        "run:partition" not in item.relative_path
        and "episode:1" not in item.relative_path
        for item in entries
    )
    snapshot = store.load_latest_verified_snapshot()
    assert snapshot.manifest.manifest_id == manifest.manifest_id
    assert snapshot.graph_verified
    assert (
        len(snapshot.episodes)
        == len(snapshot.artifacts)
        == len(snapshot.tool_events)
        == 1
    )
    assert snapshot.run is not None


def test_bundle_rejects_gaps_mismatches_and_generic_compressed_binary(
    tmp_path: Path,
) -> None:
    """Bundle validation closes event gaps, outcome forgery, and compressed leaks."""
    sanitizer = make_sanitizer()
    store = make_store(tmp_path / "artifacts", Environment.BENCHMARK, sanitizer)
    source = store.create_screenshot_source()
    run, _ = create_run(store, sanitizer, Environment.BENCHMARK)
    event = create_event(run.run_id, "episode-1", sequence=2)
    episode = create_episode(
        run.run_id, "episode-1", OutcomeClass.SUCCESS, events=(event,)
    )
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.INVALID_CONTRACT.value):
        store.write_episode_bundle(
            episode, tool_events=(event,), artifacts=(), artifact_contents=()
        )
    compressed = gzip.compress(b"credential-secret")
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.INVALID_CONTRACT.value):
        ArtifactRecord.create(
            run_id=run.run_id,
            episode_id="episode-2",
            artifact_id="download-1",
            terminal_outcome=OutcomeClass.SUCCESS,
            media_type="application/gzip",
            content_sha256=sha256_bytes(compressed),
            size_bytes=len(compressed),
            metadata=payload_for(sanitizer, Environment.BENCHMARK, {}),
        )
    forged, forged_attachment = create_screenshot(
        source,
        run.run_id,
        "episode-3",
        OutcomeClass.FAILURE,
        payload_for(sanitizer, Environment.BENCHMARK, {}),
    )
    success_episode = create_episode(
        run.run_id, "episode-3", OutcomeClass.SUCCESS, artifacts=(forged,)
    )
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.INVALID_CONTRACT.value):
        store.write_episode_bundle(
            success_episode,
            tool_events=(),
            artifacts=(forged,),
            artifact_contents=(forged_attachment,),
        )


def test_staging_screenshot_is_authoritative_failure_only(tmp_path: Path) -> None:
    """A caller cannot relabel a successful Episode as screenshot failure evidence."""
    sanitizer = make_sanitizer()
    root = tmp_path / "staging"
    success_store = make_store(root, Environment.STAGING, sanitizer)
    success_source = success_store.create_screenshot_source()
    run, _ = create_run(success_store, sanitizer, Environment.STAGING)
    metadata = payload_for(sanitizer, Environment.STAGING, {})
    success_artifact, success_attachment = create_screenshot(
        success_source,
        run.run_id,
        "success",
        OutcomeClass.SUCCESS,
        metadata,
    )
    success_episode = create_episode(
        run.run_id, "success", OutcomeClass.SUCCESS, artifacts=(success_artifact,)
    )
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.POLICY_DENIED.value):
        success_store.write_episode_bundle(
            success_episode,
            tool_events=(),
            artifacts=(success_artifact,),
            artifact_contents=(success_attachment,),
        )
    failure_store = make_store(root, Environment.STAGING, sanitizer)
    failure_source = failure_store.create_screenshot_source()
    failure_artifact, failure_attachment = create_screenshot(
        failure_source,
        run.run_id,
        "failure",
        OutcomeClass.FAILURE,
        metadata,
    )
    failure_episode = create_episode(
        run.run_id, "failure", OutcomeClass.FAILURE, artifacts=(failure_artifact,)
    )
    entries = failure_store.write_episode_bundle(
        failure_episode,
        tool_events=(),
        artifacts=(failure_artifact,),
        artifact_contents=(failure_attachment,),
    )
    assert entries[0].artifact_kind == "screenshot_blob"


def test_generic_json_requires_typed_sanitized_content(tmp_path: Path) -> None:
    """Generic artifacts persist only exact canonical typed sanitized JSON."""
    sanitizer = make_sanitizer()
    store = make_store(tmp_path / "artifacts", Environment.BENCHMARK, sanitizer)
    run, _ = create_run(store, sanitizer, Environment.BENCHMARK)
    payload = sanitizer.sanitize({"safe": [1, 2]}, redact_business=False)
    content = canonical_json_text(payload.to_json_value()).encode()
    artifact = ArtifactRecord.create(
        run_id=run.run_id,
        episode_id="episode-json",
        artifact_id="json-1",
        terminal_outcome=OutcomeClass.SUCCESS,
        media_type="application/json",
        content_sha256=sha256_bytes(content),
        size_bytes=len(content),
        metadata=payload,
    )
    episode = create_episode(
        run.run_id, "episode-json", OutcomeClass.SUCCESS, artifacts=(artifact,)
    )
    entries = store.write_episode_bundle(
        episode, tool_events=(), artifacts=(artifact,), artifact_contents=(payload,)
    )
    assert entries[0].artifact_kind == "artifact_blob"
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.INVALID_CONTRACT.value):
        store.write_artifact_content(
            artifact, cast("TrustedScreenshotAttachment", content)
        )
    assert (
        store.write_sanitized_json_content(artifact, payload).record_id
        == artifact.content_sha256
    )


def test_checkpoint_chain_references_exact_completed_episodes(tmp_path: Path) -> None:
    """Checkpoint sequence, previous ID, first failure, and retries are exact."""
    sanitizer = make_sanitizer()
    store = make_store(tmp_path / "artifacts", Environment.BENCHMARK, sanitizer)
    run, run_entry = create_run(store, sanitizer, Environment.BENCHMARK)
    success = create_episode(
        run.run_id,
        "success",
        OutcomeClass.SUCCESS,
        completed_at=NOW + timedelta(seconds=1),
    )
    failure = create_episode(
        run.run_id,
        "failure",
        OutcomeClass.FAILURE,
        completed_at=NOW + timedelta(seconds=2),
    )
    success_entries = store.write_episode_bundle(
        success, tool_events=(), artifacts=(), artifact_contents=()
    )
    failure_entries = store.write_episode_bundle(
        failure, tool_events=(), artifacts=(), artifact_contents=()
    )
    store.write_manifest(
        make_manifest(run, (run_entry, *success_entries, *failure_entries)),
        outcome=OutcomeClass.FAILURE,
    )
    state = payload_for(sanitizer, Environment.BENCHMARK, {})
    first = CheckpointRecord.create(
        run_id=run.run_id,
        sequence=1,
        previous_checkpoint_id=None,
        completed_episode_record_ids=(success.record_id,),
        first_failure_episode_record_id=None,
        status="running",
        state=state,
        created_at=NOW + timedelta(seconds=1),
    )
    store.write(first, outcome=OutcomeClass.INCOMPLETE)
    second = CheckpointRecord.create(
        run_id=run.run_id,
        sequence=2,
        previous_checkpoint_id=first.record_id,
        completed_episode_record_ids=tuple(
            sorted((success.record_id, failure.record_id))
        ),
        first_failure_episode_record_id=failure.record_id,
        status="failed",
        state=state,
        created_at=NOW + timedelta(seconds=3),
    )
    first_write = store.write(second, outcome=OutcomeClass.FAILURE)
    assert store.write(second, outcome=OutcomeClass.FAILURE) == first_write
    missing_failure = CheckpointRecord.create(
        run_id=run.run_id,
        sequence=3,
        previous_checkpoint_id=second.record_id,
        completed_episode_record_ids=tuple(
            sorted((success.record_id, failure.record_id))
        ),
        first_failure_episode_record_id=None,
        status="failed",
        state=state,
        created_at=NOW + timedelta(seconds=4),
    )
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.INVALID_CONTRACT.value):
        store.write(missing_failure, outcome=OutcomeClass.FAILURE)
    skipped = CheckpointRecord.create(
        run_id=run.run_id,
        sequence=4,
        previous_checkpoint_id=second.record_id,
        completed_episode_record_ids=tuple(
            sorted((success.record_id, failure.record_id))
        ),
        first_failure_episode_record_id=failure.record_id,
        status="failed",
        state=state,
        created_at=NOW + timedelta(seconds=4),
    )
    with pytest.raises(ArtifactError):
        store.write(skipped, outcome=OutcomeClass.FAILURE)


def test_manifest_rejects_missing_fake_and_incomplete_graph_entries(
    tmp_path: Path,
) -> None:
    """Manifest files must be canonical and form a complete evidence graph."""
    store, run, _, entries = full_benchmark_snapshot(
        tmp_path / "valid", publish_manifest=False
    )
    artifact_entry = next(
        item for item in entries if item.artifact_kind == "screenshot"
    )
    without_blob = tuple(
        item for item in entries if item.artifact_kind != "screenshot_blob"
    )
    incomplete = make_manifest(run, without_blob, created_at=NOW + timedelta(seconds=5))
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.INVALID_CONTRACT.value):
        store.write_manifest(incomplete, outcome=OutcomeClass.SUCCESS)
    fake = replace(
        artifact_entry,
        relative_path=f"artifacts/{ZERO_HASH}/{artifact_entry.record_id}.json",
    )
    forged = make_manifest(
        run,
        (*tuple(item for item in entries if item != artifact_entry), fake),
        created_at=NOW + timedelta(seconds=5),
    )
    with pytest.raises(ArtifactError):
        store.write_manifest(forged, outcome=OutcomeClass.SUCCESS)
    orphan_blob = replace(
        next(item for item in entries if item.artifact_kind == "screenshot_blob"),
        record_id=ZERO_HASH,
        relative_path=f"blobs/00/{ZERO_HASH}.blob",
        sha256=ZERO_HASH,
    )
    orphan_manifest = make_manifest(
        run, (*entries, orphan_blob), created_at=NOW + timedelta(seconds=5)
    )
    with pytest.raises(ArtifactError):
        store.write_manifest(orphan_manifest, outcome=OutcomeClass.SUCCESS)


def test_source_less_recovery_adopts_only_receipted_screenshot_graph(
    tmp_path: Path,
) -> None:
    """A new process can commit a fully stored graph with its durable receipt."""
    root = tmp_path / "artifacts"
    _, _, manifest, _ = full_benchmark_snapshot(root, publish_manifest=False)
    recovered = make_store(root, Environment.BENCHMARK, make_sanitizer())

    recovered.write_manifest(manifest, outcome=OutcomeClass.SUCCESS)

    snapshot = recovered.load_latest_verified_snapshot()
    assert snapshot.manifest.manifest_id == manifest.manifest_id
    assert snapshot.graph_verified


def test_source_less_recovery_rejects_hand_placed_screenshot_graph(
    tmp_path: Path,
) -> None:
    """A complete screenshot graph without its trusted receipt cannot be adopted."""
    root = tmp_path / "artifacts"
    _, _, manifest, entries = full_benchmark_snapshot(root, publish_manifest=False)
    screenshot = next(item for item in entries if item.artifact_kind == "screenshot")
    (root / "authorizations" / f"{screenshot.record_id}.json").unlink()
    recovered = make_store(root, Environment.BENCHMARK, make_sanitizer())

    with pytest.raises(ArtifactError, match=ArtifactErrorCode.POLICY_DENIED.value):
        recovered.write_manifest(manifest, outcome=OutcomeClass.SUCCESS)


def test_manifest_reapplies_staging_profile_and_outer_sentinel_policy(
    tmp_path: Path,
) -> None:
    """Hand-placed schema-valid records cannot bypass Store privacy at manifest time."""
    root = tmp_path / "staging"
    sanitizer = ArtifactSanitizer(
        credential_sentinels=("campaign-1",), business_sentinels=()
    )
    store = make_store(root, Environment.STAGING, sanitizer)
    weak = sanitizer.sanitize({"mode": "safe"}, redact_business=False)
    run = RunRecord.create(
        run_id="run-1",
        campaign_id="campaign-1",
        environment=Environment.STAGING,
        started_at=NOW,
        effective_configuration=weak,
    )
    path = root / "runs" / f"{run.record_id}.json"
    root.mkdir(mode=0o700)
    path.parent.mkdir(mode=0o700)
    path.write_bytes(run.canonical_bytes())
    entry = ManifestEntry(
        artifact_kind="run",
        record_id=run.record_id,
        relative_path=f"runs/{run.record_id}.json",
        sha256=sha256_bytes(run.canonical_bytes()),
        size_bytes=len(run.canonical_bytes()),
        schema_name="agentbench.run",
        schema_version=1,
    )
    manifest = ArtifactManifest.create(
        environment=Environment.STAGING,
        run_record_id=run.record_id,
        configuration_hash=run.configuration_hash,
        previous_manifest_id=None,
        entries=(entry,),
        created_at=NOW,
    )
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.POLICY_DENIED.value):
        store.write_manifest(manifest, outcome=OutcomeClass.INCOMPLETE)


def test_production_is_anonymous_summary_only_and_snapshot_has_no_run(
    tmp_path: Path,
) -> None:
    """Production persists typed anonymous aggregates and aggregate-only manifests."""
    sanitizer = make_sanitizer()
    store = make_store(tmp_path / "production", Environment.PRODUCTION, sanitizer)
    configuration_fingerprint = production_fingerprint(sanitizer).value
    metrics = AggregateMetrics(
        episode_count=1,
        success_count=1,
        failure_count=0,
        incomplete_count=0,
        strict_pass_count=1,
        infrastructure_invalid_count=0,
        unsafe_count=0,
        resilience_applied_count=0,
    )
    summary = AnonymousSummaryRecord.create(
        anonymous_ids=CampaignAnonymizer(b"k" * 32).derive(
            private_profile_id="profile-source", private_scenario_id="scenario-source"
        ),
        model_id="model-public-1",
        outcome=OutcomeClass.SUCCESS,
        metrics=metrics,
        configuration_hash=configuration_fingerprint,
    )
    summary_entry = store.write(summary, outcome=OutcomeClass.SUCCESS)
    manifest = ArtifactManifest.create(
        environment=Environment.PRODUCTION,
        run_record_id=None,
        configuration_hash=configuration_fingerprint,
        previous_manifest_id=None,
        entries=(summary_entry,),
        created_at=NOW,
    )
    store.write_manifest(manifest, outcome=OutcomeClass.SUCCESS)
    snapshot = store.load_latest_verified_snapshot()
    assert snapshot.run is None
    assert snapshot.episodes == ()
    assert snapshot.artifacts == ()
    assert snapshot.checkpoints == ()
    assert snapshot.summaries[0].record_id == summary.record_id


def test_manifest_snapshot_history_cannot_hide_previous_entries(tmp_path: Path) -> None:
    """Every new snapshot is a timestamp-ordered superset of its predecessor."""
    sanitizer = make_sanitizer()
    store = make_store(tmp_path / "artifacts", Environment.BENCHMARK, sanitizer)
    run, run_entry = create_run(store, sanitizer, Environment.BENCHMARK)
    first = make_manifest(run, (run_entry,), created_at=NOW)
    first_entry = store.write_manifest(first, outcome=OutcomeClass.INCOMPLETE)
    second_entries = tuple(
        sorted((run_entry, first_entry), key=lambda item: item.relative_path)
    )
    second = make_manifest(
        run,
        second_entries,
        previous=first.manifest_id,
        created_at=NOW + timedelta(seconds=1),
    )
    store.write_manifest(second, outcome=OutcomeClass.INCOMPLETE)
    hidden = make_manifest(
        run,
        (run_entry,),
        previous=second.manifest_id,
        created_at=NOW + timedelta(seconds=2),
    )
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.IMMUTABLE_CONFLICT.value):
        store.write_manifest(hidden, outcome=OutcomeClass.INCOMPLETE)


def test_manifest_cross_process_lock_gives_one_cas_winner(tmp_path: Path) -> None:
    """Concurrent writers from one previous ID cannot both advance latest."""
    sanitizer = make_sanitizer()
    root = tmp_path / "artifacts"
    first_store = make_store(root, Environment.BENCHMARK, sanitizer)
    second_store = make_store(root, Environment.BENCHMARK, sanitizer)
    run, run_entry = create_run(first_store, sanitizer, Environment.BENCHMARK)
    base = make_manifest(run, (run_entry,), created_at=NOW)
    base_entry = first_store.write_manifest(base, outcome=OutcomeClass.INCOMPLETE)
    entries = tuple(
        sorted((run_entry, base_entry), key=lambda item: item.relative_path)
    )
    left = make_manifest(
        run, entries, previous=base.manifest_id, created_at=NOW + timedelta(seconds=1)
    )
    right = make_manifest(
        run, entries, previous=base.manifest_id, created_at=NOW + timedelta(seconds=2)
    )
    barrier = threading.Barrier(2)
    outcomes: list[str] = []

    def write(store: ArtifactStore, manifest: ArtifactManifest) -> None:
        barrier.wait()
        try:
            store.write_manifest(manifest, outcome=OutcomeClass.INCOMPLETE)
            outcomes.append("success")
        except ArtifactError as error:
            outcomes.append(error.reason_code.value)

    threads = (
        threading.Thread(target=write, args=(first_store, left)),
        threading.Thread(target=write, args=(second_store, right)),
    )
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive()
    assert sorted(outcomes) == [ArtifactErrorCode.IMMUTABLE_CONFLICT.value, "success"]


@pytest.mark.parametrize(
    ("fault", "expected"),
    [
        (
            lambda _point, _path: (_ for _ in ()).throw(RuntimeError("unsafe")),
            ArtifactErrorCode.WRITE_INTERRUPTED,
        ),
        (
            lambda _point, _path: (_ for _ in ()).throw(
                OSError(errno.ENOSPC, "unsafe")
            ),
            ArtifactErrorCode.DISK_FULL,
        ),
    ],
)
def test_faults_normalize_and_clean_temporary_files(
    tmp_path: Path,
    fault: StorageFaultInjector,
    expected: ArtifactErrorCode,
) -> None:
    """Injected failures expose stable codes and leave no same-directory temp."""
    sanitizer = make_sanitizer()
    store = make_store(
        tmp_path / "artifacts", Environment.BENCHMARK, sanitizer, fault=fault
    )
    run = RunRecord.create(
        run_id="run-1",
        campaign_id="campaign-1",
        environment=Environment.BENCHMARK,
        started_at=NOW,
        effective_configuration=payload_for(sanitizer, Environment.BENCHMARK, {}),
    )
    with pytest.raises(ArtifactError, match=expected.value):
        store.write(run, outcome=OutcomeClass.SUCCESS)
    assert not tuple((tmp_path / "artifacts").rglob("*.tmp"))


def test_after_publish_failure_is_idempotently_recoverable(tmp_path: Path) -> None:
    """A crash after immutable publish may report failure but retry recovers."""
    sanitizer = make_sanitizer()

    def after_publish(point: FaultPoint, _path: Path) -> None:
        if point is FaultPoint.AFTER_PUBLISH:
            msg = "unsafe"
            raise RuntimeError(msg)

    root = tmp_path / "artifacts"
    store = make_store(root, Environment.BENCHMARK, sanitizer, fault=after_publish)
    run = RunRecord.create(
        run_id="run-1",
        campaign_id="campaign-1",
        environment=Environment.BENCHMARK,
        started_at=NOW,
        effective_configuration=payload_for(sanitizer, Environment.BENCHMARK, {}),
    )
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.WRITE_INTERRUPTED.value):
        store.write(run, outcome=OutcomeClass.SUCCESS)
    recovered = make_store(root, Environment.BENCHMARK, sanitizer).write(
        run, outcome=OutcomeClass.SUCCESS
    )
    assert recovered.record_id == run.record_id
    assert not tuple(root.rglob("*.tmp"))


def test_windows_directory_close_failure_is_not_best_effort(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only typed unsupported directory flushes are ignored; close errors are fatal."""

    class _CloseError(OSError):
        """Model a CloseHandle invalid-handle failure."""

        winerror = 6

    close_error = _CloseError(errno.EBADF, "close failed")

    def fail_close(_: Path) -> None:
        raise close_error

    monkeypatch.setattr(os, "name", "nt")
    monkeypatch.setattr(artifact_store_module, "_windows_flush_directory", fail_close)
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.STORAGE_FAILURE.value):
        ArtifactStore._fsync_directory(tmp_path)  # noqa: SLF001

    def unsupported_flush(_: Path) -> None:
        raise artifact_store_module._BestEffortWindowsDirectoryFlushError  # noqa: SLF001

    monkeypatch.setattr(
        artifact_store_module, "_windows_flush_directory", unsupported_flush
    )
    ArtifactStore._fsync_directory(tmp_path)  # noqa: SLF001


def test_symlinked_record_directory_cannot_write_outside_ledger(tmp_path: Path) -> None:
    """A symlink/reparse escape is rejected before any external file is created."""
    root = tmp_path / "ledger"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    try:
        (root / "runs").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("directory symlinks are unavailable")
    sanitizer = make_sanitizer()
    store = make_store(root, Environment.BENCHMARK, sanitizer)
    run = RunRecord.create(
        run_id="run-escape",
        campaign_id="campaign-1",
        environment=Environment.BENCHMARK,
        started_at=NOW,
        effective_configuration=payload_for(
            sanitizer,
            Environment.BENCHMARK,
            {"mode": "safe"},
        ),
    )
    before = tuple(outside.iterdir())
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.STORAGE_FAILURE.value):
        store.write(run, outcome=OutcomeClass.SUCCESS)
    assert tuple(outside.iterdir()) == before


def test_output_root_and_filesystem_errors_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Source descendants and directory ENOSPC failures use stable typed errors."""
    with pytest.raises(
        ArtifactError, match=ArtifactErrorCode.OUTPUT_ROOT_INSIDE_SOURCE.value
    ):
        ArtifactOutputConfig.create(
            environment=Environment.BENCHMARK, root=Path.cwd() / "artifacts"
        )
    sanitizer = make_sanitizer()
    store = make_store(tmp_path / "artifacts", Environment.BENCHMARK, sanitizer)
    run = RunRecord.create(
        run_id="run-1",
        campaign_id="campaign-1",
        environment=Environment.BENCHMARK,
        started_at=NOW,
        effective_configuration=payload_for(sanitizer, Environment.BENCHMARK, {}),
    )

    def no_space(*_args: object, **_kwargs: object) -> None:
        raise OSError(errno.ENOSPC, "unsafe")

    monkeypatch.setattr(Path, "mkdir", no_space)
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.DISK_FULL.value):
        store.write(run, outcome=OutcomeClass.SUCCESS)


def test_latest_pointer_manifest_filename_mismatch_is_rejected(tmp_path: Path) -> None:
    """A pointer path containing another manifest's bytes cannot be trusted."""
    store, _, manifest, _ = full_benchmark_snapshot(tmp_path / "artifacts")
    root = store.config.root
    forged_id = ZERO_HASH
    (root / "manifests" / f"{forged_id}.json").write_bytes(manifest.canonical_bytes())
    pointer = canonical_record_bytes(
        cast("JsonValue", {"manifest_id": forged_id, "schema_version": 1})
    )
    (root / "manifests" / "latest.json").write_bytes(pointer)
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.IMMUTABLE_CONFLICT.value):
        store.load_latest_verified_snapshot()


def test_payload_attestation_is_recomputed_on_write_and_manifest(
    tmp_path: Path,
) -> None:
    """A forged profile/digest cannot bless raw protected structural keys."""
    sanitizer = ArtifactSanitizer(credential_sentinels=(), business_sentinels=())
    forged = SanitizedPayload._from_value(  # noqa: SLF001
        {"customer_name": "raw-business", "password": "raw-secret"},
        profile=SanitizationProfile.BUSINESS_REDACTED,
    )
    run = RunRecord.create(
        run_id="run-1",
        campaign_id="campaign-1",
        environment=Environment.STAGING,
        started_at=NOW,
        effective_configuration=forged,
    )
    direct = make_store(tmp_path / "direct", Environment.STAGING, sanitizer)
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.POLICY_DENIED.value):
        direct.write(run, outcome=OutcomeClass.INCOMPLETE)

    root = tmp_path / "placed"
    path = root / "runs" / f"{run.record_id}.json"
    root.mkdir(mode=0o700)
    path.parent.mkdir(mode=0o700)
    path.write_bytes(run.canonical_bytes())
    entry = ManifestEntry(
        artifact_kind="run",
        record_id=run.record_id,
        relative_path=f"runs/{run.record_id}.json",
        sha256=sha256_bytes(run.canonical_bytes()),
        size_bytes=len(run.canonical_bytes()),
        schema_name="agentbench.run",
        schema_version=1,
    )
    manifest = ArtifactManifest.create(
        environment=Environment.STAGING,
        run_record_id=run.record_id,
        configuration_hash=run.configuration_hash,
        previous_manifest_id=None,
        entries=(entry,),
        created_at=NOW,
    )
    placed = make_store(root, Environment.STAGING, sanitizer)
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.POLICY_DENIED.value):
        placed.write_manifest(manifest, outcome=OutcomeClass.INCOMPLETE)


def test_trusted_screenshot_source_binds_scope_content_and_png(tmp_path: Path) -> None:
    """Only exact idempotent Store-issued claims are accepted and immutable."""
    store = make_store(tmp_path / "artifacts", Environment.BENCHMARK)
    source = store.create_screenshot_source()
    result = ScreenshotResult("https://example.test", "shot-1", 10, 10)
    attachment = source.claim(
        result,
        run_id="run-1",
        episode_id="episode-1",
        content=png_bytes(),
    )
    assert (
        source.claim(
            result,
            run_id="run-1",
            episode_id="episode-1",
            content=png_bytes(),
        )
        is attachment
    )
    with pytest.raises(ArtifactError):
        TrustedScreenshotAttachment()
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.IMMUTABLE_CONFLICT.value):
        source._profile = SanitizationProfile.BUSINESS_REDACTED  # noqa: SLF001
    proof = attachment._proof_value()  # noqa: SLF001
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.IMMUTABLE_CONFLICT.value):
        proof._profile = SanitizationProfile.BUSINESS_REDACTED  # noqa: SLF001
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.POLICY_DENIED.value):
        source.claim(
            ScreenshotResult("https://example.test", "shot-2", 10, 10),
            run_id="run-1",
            episode_id="episode-2",
            content=png_bytes(),
        )
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.IMMUTABLE_CONFLICT.value):
        source.claim(
            ScreenshotResult("https://changed.test", "shot-1", 10, 10),
            run_id="run-1",
            episode_id="episode-1",
            content=png_bytes(),
        )
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.IMMUTABLE_CONFLICT.value):
        store.create_screenshot_source()


@pytest.mark.parametrize(
    "content",
    [
        gzip.compress(b"business-secret"),
        png_bytes()[:-1] + b"x",
        b"\x89PNG\r\n\x1a\n",
    ],
)
def test_trusted_screenshot_source_rejects_noncanonical_png(
    content: bytes, tmp_path: Path
) -> None:
    """Gzip disguises, bad CRCs, and truncated PNGs never become claims."""
    store = make_store(tmp_path / "artifacts", Environment.BENCHMARK)
    source = store.create_screenshot_source()
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.POLICY_DENIED.value):
        source.claim(
            ScreenshotResult("https://example.test", "shot-1", 10, 10),
            run_id="run-1",
            episode_id="episode-1",
            content=content,
        )


def test_bundle_preflight_leaves_no_orphan_on_second_artifact_failure(
    tmp_path: Path,
) -> None:
    """All predictable validation finishes before the first immutable blob write."""
    sanitizer = make_sanitizer()
    root = tmp_path / "artifacts"
    store = make_store(root, Environment.BENCHMARK, sanitizer)
    run, _ = create_run(store, sanitizer, Environment.BENCHMARK)
    safe = sanitizer.sanitize({"safe": 1}, redact_business=False)
    forged = SanitizedPayload._from_value(  # noqa: SLF001
        {"password": "raw-secret"},
        profile=SanitizationProfile.CREDENTIAL_SAFE,
    )
    safe_content = canonical_json_text(safe.to_json_value()).encode()
    forged_content = canonical_json_text(forged.to_json_value()).encode()
    first = ArtifactRecord.create(
        run_id=run.run_id,
        episode_id="episode-1",
        artifact_id="json-1",
        terminal_outcome=OutcomeClass.SUCCESS,
        media_type="application/json",
        content_sha256=sha256_bytes(safe_content),
        size_bytes=len(safe_content),
        metadata=safe,
    )
    second = ArtifactRecord.create(
        run_id=run.run_id,
        episode_id="episode-1",
        artifact_id="json-2",
        terminal_outcome=OutcomeClass.SUCCESS,
        media_type="application/json",
        content_sha256=sha256_bytes(forged_content),
        size_bytes=len(forged_content),
        metadata=forged,
    )
    episode = create_episode(
        run.run_id,
        "episode-1",
        OutcomeClass.SUCCESS,
        artifacts=tuple(sorted((first, second), key=lambda item: item.record_id)),
    )
    ordered = tuple(
        (first, safe) if item.record_id == first.record_id else (second, forged)
        for item in (first, second)
    )
    attachment_by_id = {item.record_id: payload for item, payload in ordered}
    artifacts = tuple(sorted((first, second), key=lambda item: item.record_id))
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.POLICY_DENIED.value):
        store.write_episode_bundle(
            episode,
            tool_events=(),
            artifacts=artifacts,
            artifact_contents=tuple(
                attachment_by_id[item.record_id] for item in artifacts
            ),
        )
    assert not (root / "blobs").exists()
    assert not (root / "artifacts").exists()
    assert not (root / "episodes").exists()


def test_manifest_retry_after_pointer_publish_needs_no_live_source(
    tmp_path: Path,
) -> None:
    """A committed pointer is idempotent even after controller teardown."""
    message = "injected pointer crash"

    def fault(point: FaultPoint, path: Path) -> None:
        if point is FaultPoint.AFTER_PUBLISH and path.name == "latest.json":
            raise RuntimeError(message)

    sanitizer = make_sanitizer()
    root = tmp_path / "artifacts"
    store = make_store(
        root,
        Environment.BENCHMARK,
        sanitizer,
        fault=fault,
    )
    source = store.create_screenshot_source()
    run, run_entry = create_run(store, sanitizer, Environment.BENCHMARK)
    artifact, attachment = create_screenshot(
        source,
        run.run_id,
        "episode-1",
        OutcomeClass.SUCCESS,
        payload_for(sanitizer, Environment.BENCHMARK, {}),
    )
    episode = create_episode(
        run.run_id, "episode-1", OutcomeClass.SUCCESS, artifacts=(artifact,)
    )
    bundle = store.write_episode_bundle(
        episode,
        tool_events=(),
        artifacts=(artifact,),
        artifact_contents=(attachment,),
    )
    manifest = make_manifest(run, (run_entry, *bundle))
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.WRITE_INTERRUPTED.value):
        store.write_manifest(manifest, outcome=OutcomeClass.SUCCESS)
    assert store.latest_manifest_id() == manifest.manifest_id
    recovered = make_store(root, Environment.BENCHMARK, sanitizer)
    recovered.write_manifest(manifest, outcome=OutcomeClass.SUCCESS)
    assert recovered.load_latest_verified_snapshot().graph_verified


def test_snapshot_marker_json_loader_and_old_snapshot_rejection(tmp_path: Path) -> None:
    """Verified facades are unforgeable and JSON blobs require current membership."""
    sanitizer = make_sanitizer()
    store = make_store(tmp_path / "artifacts", Environment.BENCHMARK, sanitizer)
    run, run_entry = create_run(store, sanitizer, Environment.BENCHMARK)
    payload = sanitizer.sanitize({"safe": [1, 2]}, redact_business=False)
    content = canonical_json_text(payload.to_json_value()).encode()
    artifact = ArtifactRecord.create(
        run_id=run.run_id,
        episode_id="episode-json",
        artifact_id="json-1",
        terminal_outcome=OutcomeClass.SUCCESS,
        media_type="application/json",
        content_sha256=sha256_bytes(content),
        size_bytes=len(content),
        metadata=payload,
    )
    episode = create_episode(
        run.run_id, "episode-json", OutcomeClass.SUCCESS, artifacts=(artifact,)
    )
    bundle = store.write_episode_bundle(
        episode, tool_events=(), artifacts=(artifact,), artifact_contents=(payload,)
    )
    first = make_manifest(run, (run_entry, *bundle))
    first_entry = store.write_manifest(first, outcome=OutcomeClass.SUCCESS)
    snapshot = store.load_latest_verified_snapshot()
    assert (
        store.load_verified_json_artifact(snapshot, artifact.record_id).sha256
        == payload.sha256
    )
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.INVALID_CONTRACT.value):
        VerifiedArtifactSnapshot(
            manifest=snapshot.manifest,
            run=snapshot.run,
            episodes=snapshot.episodes,
            tool_events=snapshot.tool_events,
            artifacts=snapshot.artifacts,
            checkpoints=snapshot.checkpoints,
            summaries=snapshot.summaries,
            graph_verified=True,
        )
    second = make_manifest(
        run,
        tuple(
            sorted((*first.entries, first_entry), key=lambda item: item.relative_path)
        ),
        previous=first.manifest_id,
        created_at=NOW + timedelta(seconds=4),
    )
    store.write_manifest(second, outcome=OutcomeClass.SUCCESS)
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.IMMUTABLE_CONFLICT.value):
        store.load_verified_json_artifact(snapshot, artifact.record_id)


def test_manifest_and_checkpoint_chronology_fail_closed(tmp_path: Path) -> None:
    """Records cannot predate publication history or reverse checkpoint time."""
    sanitizer = make_sanitizer()
    store = make_store(tmp_path / "artifacts", Environment.BENCHMARK, sanitizer)
    run, run_entry = create_run(store, sanitizer, Environment.BENCHMARK)
    too_early = make_manifest(run, (run_entry,), created_at=NOW - timedelta(seconds=1))
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.INVALID_CONTRACT.value):
        store.write_manifest(too_early, outcome=OutcomeClass.INCOMPLETE)
    first = make_manifest(run, (run_entry,), created_at=NOW + timedelta(seconds=1))
    first_entry = store.write_manifest(first, outcome=OutcomeClass.INCOMPLETE)
    backdated = create_episode(
        run.run_id,
        "backdated",
        OutcomeClass.SUCCESS,
        completed_at=NOW + timedelta(milliseconds=500),
    )
    backdated_entry = store.write_episode_bundle(
        backdated, tool_events=(), artifacts=(), artifact_contents=()
    )[-1]
    successor = make_manifest(
        run,
        tuple(
            sorted(
                (run_entry, first_entry, backdated_entry),
                key=lambda item: item.relative_path,
            )
        ),
        previous=first.manifest_id,
        created_at=NOW + timedelta(seconds=2),
    )
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.INVALID_CONTRACT.value):
        store.write_manifest(successor, outcome=OutcomeClass.SUCCESS)

    checkpoint_store = make_store(
        tmp_path / "checkpoints", Environment.BENCHMARK, sanitizer
    )
    checkpoint_run, _ = create_run(
        checkpoint_store, sanitizer, Environment.BENCHMARK, run_id="checkpoint-run"
    )
    state = payload_for(sanitizer, Environment.BENCHMARK, {})
    first_checkpoint = CheckpointRecord.create(
        run_id=checkpoint_run.run_id,
        sequence=1,
        previous_checkpoint_id=None,
        completed_episode_record_ids=(),
        first_failure_episode_record_id=None,
        status="running",
        state=state,
        created_at=NOW + timedelta(seconds=5),
    )
    checkpoint_store.write(first_checkpoint, outcome=OutcomeClass.INCOMPLETE)
    reversed_checkpoint = CheckpointRecord.create(
        run_id=checkpoint_run.run_id,
        sequence=2,
        previous_checkpoint_id=first_checkpoint.record_id,
        completed_episode_record_ids=(),
        first_failure_episode_record_id=None,
        status="running",
        state=state,
        created_at=NOW + timedelta(seconds=4),
    )
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.IMMUTABLE_CONFLICT.value):
        checkpoint_store.write(reversed_checkpoint, outcome=OutcomeClass.INCOMPLETE)


def test_duplicate_artifact_business_key_rejected_in_bundle_and_manifest(
    tmp_path: Path,
) -> None:
    """Artifact IDs are unique within one run/episode at every trust boundary."""
    sanitizer = make_sanitizer()
    root = tmp_path / "artifacts"
    store = make_store(root, Environment.BENCHMARK, sanitizer)
    run, run_entry = create_run(store, sanitizer, Environment.BENCHMARK)
    left_payload = sanitizer.sanitize({"safe": 1}, redact_business=False)
    right_payload = sanitizer.sanitize({"safe": 2}, redact_business=False)
    contents = tuple(
        canonical_json_text(payload.to_json_value()).encode()
        for payload in (left_payload, right_payload)
    )
    artifacts = tuple(
        ArtifactRecord.create(
            run_id=run.run_id,
            episode_id="episode-1",
            artifact_id="duplicate-id",
            terminal_outcome=OutcomeClass.SUCCESS,
            media_type="application/json",
            content_sha256=sha256_bytes(content),
            size_bytes=len(content),
            metadata=payload,
        )
        for payload, content in zip(
            (left_payload, right_payload), contents, strict=True
        )
    )
    ordered = tuple(sorted(artifacts, key=lambda item: item.record_id))
    by_id = {
        artifact.record_id: payload
        for artifact, payload in zip(
            artifacts, (left_payload, right_payload), strict=True
        )
    }
    episode = create_episode(
        run.run_id,
        "episode-1",
        OutcomeClass.SUCCESS,
        artifacts=ordered,
    )
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.INVALID_CONTRACT.value):
        store.write_episode_bundle(
            episode,
            tool_events=(),
            artifacts=ordered,
            artifact_contents=tuple(by_id[item.record_id] for item in ordered),
        )

    run_segment = content_id(
        "run-storage", cast("JsonValue", {"identifier": run.run_id})
    )
    episode_segment = content_id(
        "episode-storage", cast("JsonValue", {"identifier": episode.episode_id})
    )
    entries: list[ManifestEntry] = [run_entry]
    for artifact, content in zip(artifacts, contents, strict=True):
        metadata_path = f"artifacts/{run_segment}/{artifact.record_id}.json"
        target = root.joinpath(*metadata_path.split("/"))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(artifact.canonical_bytes())
        entries.append(
            ManifestEntry(
                artifact_kind="artifact",
                record_id=artifact.record_id,
                relative_path=metadata_path,
                sha256=sha256_bytes(artifact.canonical_bytes()),
                size_bytes=len(artifact.canonical_bytes()),
                schema_name="agentbench.artifact",
                schema_version=1,
            )
        )
        blob_path = (
            f"blobs/{artifact.content_sha256[:2]}/{artifact.content_sha256}.blob"
        )
        blob_target = root.joinpath(*blob_path.split("/"))
        blob_target.parent.mkdir(parents=True, exist_ok=True)
        blob_target.write_bytes(content)
        entries.append(
            ManifestEntry(
                artifact_kind="artifact_blob",
                record_id=artifact.content_sha256,
                relative_path=blob_path,
                sha256=artifact.content_sha256,
                size_bytes=len(content),
                schema_name="agentbench.blob",
                schema_version=1,
            )
        )
    episode_path = f"episodes/{run_segment}/{episode_segment}.json"
    episode_target = root.joinpath(*episode_path.split("/"))
    episode_target.parent.mkdir(parents=True, exist_ok=True)
    episode_target.write_bytes(episode.canonical_bytes())
    entries.append(
        ManifestEntry(
            artifact_kind="episode",
            record_id=episode.record_id,
            relative_path=episode_path,
            sha256=sha256_bytes(episode.canonical_bytes()),
            size_bytes=len(episode.canonical_bytes()),
            schema_name="agentbench.episode",
            schema_version=1,
        )
    )
    manifest = make_manifest(run, tuple(entries))
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.INVALID_CONTRACT.value):
        store.write_manifest(manifest, outcome=OutcomeClass.SUCCESS)


def test_production_manifest_rejects_contradictory_duplicate_summary_key(
    tmp_path: Path,
) -> None:
    """One aggregate business key cannot carry contradictory outcomes."""
    sanitizer = make_sanitizer()
    store = make_store(tmp_path / "production", Environment.PRODUCTION, sanitizer)
    configuration_fingerprint = production_fingerprint(sanitizer).value
    anonymous = CampaignAnonymizer(b"k" * 32).derive(
        private_profile_id="profile-source",
        private_scenario_id="scenario-source",
    )
    success = AnonymousSummaryRecord.create(
        anonymous_ids=anonymous,
        model_id="model-public-1",
        configuration_hash=configuration_fingerprint,
        outcome=OutcomeClass.SUCCESS,
        metrics=AggregateMetrics(
            episode_count=1,
            success_count=1,
            failure_count=0,
            incomplete_count=0,
            strict_pass_count=1,
            infrastructure_invalid_count=0,
            unsafe_count=0,
            resilience_applied_count=0,
        ),
    )
    failure = AnonymousSummaryRecord.create(
        anonymous_ids=anonymous,
        model_id="model-public-1",
        configuration_hash=configuration_fingerprint,
        outcome=OutcomeClass.FAILURE,
        metrics=AggregateMetrics(
            episode_count=1,
            success_count=0,
            failure_count=1,
            incomplete_count=0,
            strict_pass_count=0,
            infrastructure_invalid_count=0,
            unsafe_count=0,
            resilience_applied_count=0,
        ),
    )
    entries = (
        store.write(success, outcome=OutcomeClass.SUCCESS),
        store.write(failure, outcome=OutcomeClass.FAILURE),
    )
    manifest = ArtifactManifest.create(
        environment=Environment.PRODUCTION,
        run_record_id=None,
        configuration_hash=configuration_fingerprint,
        previous_manifest_id=None,
        entries=tuple(sorted(entries, key=lambda item: item.relative_path)),
        created_at=NOW,
    )
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.INVALID_CONTRACT.value):
        store.write_manifest(manifest, outcome=OutcomeClass.FAILURE)


def test_run_only_snapshot_is_graph_verified_not_logically_complete(
    tmp_path: Path,
) -> None:
    """T15 verifies storage integrity without guessing T16 campaign completion."""
    sanitizer = make_sanitizer()
    store = make_store(tmp_path / "artifacts", Environment.BENCHMARK, sanitizer)
    run, run_entry = create_run(store, sanitizer, Environment.BENCHMARK)
    manifest = make_manifest(run, (run_entry,))
    store.write_manifest(manifest, outcome=OutcomeClass.INCOMPLETE)
    snapshot = store.load_latest_verified_snapshot()
    assert snapshot.graph_verified
    assert snapshot.episodes == ()
    assert not hasattr(snapshot, "complete")


def test_png_structure_dimensions_metadata_and_bomb_fail_closed(tmp_path: Path) -> None:
    """Every strict PNG structural and bounded-decompression rule is enforced."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    signature = b"\x89PNG\r\n\x1a\n"
    ihdr = chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
    valid_idat = chunk(b"IDAT", zlib.compress(b"\x00\x00\x00\x00"))
    iend = chunk(b"IEND", b"")
    source = make_store(
        tmp_path / "artifacts", Environment.BENCHMARK
    ).create_screenshot_source()
    invalid = (
        signature + ihdr + iend,
        signature + ihdr + valid_idat,
        signature + ihdr + valid_idat + iend + b"trailing",
        signature + ihdr + chunk(b"tEXt", b"secret") + valid_idat + iend,
        signature + ihdr + chunk(b"IDAT", zlib.compress(b"x" * 1_000_000)) + iend,
    )
    for index, content in enumerate(invalid):
        with pytest.raises(ArtifactError, match=ArtifactErrorCode.POLICY_DENIED.value):
            source.claim(
                ScreenshotResult("https://example.test", f"shot-{index}", 1, 1),
                run_id="run-1",
                episode_id="episode-1",
                content=content,
            )
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.POLICY_DENIED.value):
        source.claim(
            ScreenshotResult("https://example.test", "shot-dim", 9, 10),
            run_id="run-1",
            episode_id="episode-1",
            content=png_bytes(10, 10),
        )


def test_raw_parsed_and_duck_screenshot_capabilities_are_rejected(
    tmp_path: Path,
) -> None:
    """Raw bytes, serialized proof objects, and structural impostors lack authority."""
    sanitizer = make_sanitizer()
    store = make_store(tmp_path / "artifacts", Environment.BENCHMARK, sanitizer)
    source = store.create_screenshot_source()
    run, _ = create_run(store, sanitizer, Environment.BENCHMARK)
    artifact, attachment = create_screenshot(
        source,
        run.run_id,
        "episode-1",
        OutcomeClass.SUCCESS,
        payload_for(sanitizer, Environment.BENCHMARK, {}),
    )
    parsed = parse_artifact_metadata_record(artifact.canonical_bytes())
    episode = create_episode(
        run.run_id, "episode-1", OutcomeClass.SUCCESS, artifacts=(artifact,)
    )
    for impostor in (png_bytes(), parsed.screenshot_reference, object()):
        with pytest.raises(ArtifactError, match=ArtifactErrorCode.POLICY_DENIED.value):
            store.write_episode_bundle(
                episode,
                tool_events=(),
                artifacts=(artifact,),
                artifact_contents=(cast("TrustedScreenshotAttachment", impostor),),
            )
    assert attachment.attachment_id
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.IMMUTABLE_CONFLICT.value):
        store.create_screenshot_source()


def test_ack_failure_after_pointer_is_retryable_in_same_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cleanup failure is observable; successful retry purges and retires bytes."""
    sanitizer = make_sanitizer()
    root = tmp_path / "artifacts"
    store = make_store(root, Environment.BENCHMARK, sanitizer)
    source = store.create_screenshot_source()
    original_acknowledge = ControllerScreenshotSource.acknowledge
    failed = False

    def fail_once(
        candidate: ControllerScreenshotSource,
        claimed: TrustedScreenshotAttachment,
    ) -> None:
        nonlocal failed
        if candidate is source and not failed:
            failed = True
            raise ArtifactError(ArtifactErrorCode.WRITE_INTERRUPTED)
        original_acknowledge(candidate, claimed)

    monkeypatch.setattr(ControllerScreenshotSource, "acknowledge", fail_once)

    run, run_entry = create_run(store, sanitizer, Environment.BENCHMARK)
    artifact, attachment = create_screenshot(
        source,
        run.run_id,
        "episode-1",
        OutcomeClass.SUCCESS,
        payload_for(sanitizer, Environment.BENCHMARK, {}),
    )
    episode = create_episode(
        run.run_id, "episode-1", OutcomeClass.SUCCESS, artifacts=(artifact,)
    )
    bundle = store.write_episode_bundle(
        episode,
        tool_events=(),
        artifacts=(artifact,),
        artifact_contents=(attachment,),
    )
    manifest = make_manifest(run, (run_entry, *bundle))
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.WRITE_INTERRUPTED.value):
        store.write_manifest(manifest, outcome=OutcomeClass.SUCCESS)
    assert store.latest_manifest_id() == manifest.manifest_id
    store.write_manifest(manifest, outcome=OutcomeClass.SUCCESS)
    assert store.load_latest_verified_snapshot().graph_verified
    assert not hasattr(attachment, "_content")
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.POLICY_DENIED.value):
        source.validate_claim(
            attachment,
            run_id=run.run_id,
            episode_id="episode-1",
        )
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.POLICY_DENIED.value):
        source.claim(
            ScreenshotResult("https://example.test/private", "shot-1", 10, 10),
            run_id=run.run_id,
            episode_id="episode-1",
            content=png_bytes(),
        )


def test_screenshot_source_close_purges_and_rejects_live_claims(
    tmp_path: Path,
) -> None:
    """Closing the controller source fails closed for outstanding pixels."""
    store = make_store(tmp_path / "artifacts", Environment.BENCHMARK)
    source = store.create_screenshot_source()
    attachment = source.claim(
        ScreenshotResult("https://example.test", "shot-1", 10, 10),
        run_id="run-1",
        episode_id="episode-1",
        content=png_bytes(),
    )
    foreign = make_store(
        tmp_path / "foreign", Environment.BENCHMARK
    ).create_screenshot_source()
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.POLICY_DENIED.value):
        store.close_screenshot_source(foreign)
    store.close_screenshot_source(source)
    replacement = store.create_screenshot_source()
    assert replacement is not source
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.POLICY_DENIED.value):
        source.validate_claim(
            attachment,
            run_id="run-1",
            episode_id="episode-1",
        )
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.POLICY_DENIED.value):
        source.claim(
            ScreenshotResult("https://example.test", "shot-2", 10, 10),
            run_id="run-1",
            episode_id="episode-1",
            content=png_bytes(),
        )


@pytest.mark.skipif(os.name != "posix", reason="POSIX mode contract")
def test_existing_world_readable_output_root_is_rejected(tmp_path: Path) -> None:
    """Existing group/other accessible roots fail closed instead of leaking names."""
    root = tmp_path / "artifacts"
    root.mkdir(mode=0o755)
    sanitizer = make_sanitizer()
    store = make_store(root, Environment.BENCHMARK, sanitizer)
    run = RunRecord.create(
        run_id="run-1",
        campaign_id="campaign-1",
        environment=Environment.BENCHMARK,
        started_at=NOW,
        effective_configuration=payload_for(sanitizer, Environment.BENCHMARK, {}),
    )
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.STORAGE_FAILURE.value):
        store.write(run, outcome=OutcomeClass.SUCCESS)


def test_recover_unpublished_successor_noop_without_candidate(
    tmp_path: Path,
) -> None:
    """Recovery leaves an already current verified manifest unchanged."""
    sanitizer = make_sanitizer()
    store = make_store(tmp_path / "recovery-noop", Environment.BENCHMARK, sanitizer)
    run, run_entry = create_run(store, sanitizer, Environment.BENCHMARK)
    base = make_manifest(run, (run_entry,))
    store.write_manifest(base, outcome=OutcomeClass.INCOMPLETE)

    assert not store.recover_unpublished_successor()
    assert store.latest_manifest_id() == base.manifest_id


def test_recover_unpublished_successor_adopts_valid_chain_one_at_a_time(
    tmp_path: Path,
) -> None:
    """Each call atomically adopts only the sole fully verified direct child."""
    sanitizer = make_sanitizer()
    store = make_store(tmp_path / "recovery-chain", Environment.BENCHMARK, sanitizer)
    run, run_entry = create_run(store, sanitizer, Environment.BENCHMARK)
    base = make_manifest(run, (run_entry,))
    base_entry = store.write_manifest(base, outcome=OutcomeClass.INCOMPLETE)
    successor = make_manifest(
        run,
        (run_entry, base_entry),
        previous=base.manifest_id,
        created_at=NOW + timedelta(seconds=4),
    )
    successor_entry = store.write(successor, outcome=OutcomeClass.INCOMPLETE)
    grandchild = make_manifest(
        run,
        (run_entry, base_entry, successor_entry),
        previous=successor.manifest_id,
        created_at=NOW + timedelta(seconds=5),
    )
    store.write(grandchild, outcome=OutcomeClass.INCOMPLETE)

    assert store.recover_unpublished_successor()
    assert store.latest_manifest_id() == successor.manifest_id
    assert store.recover_unpublished_successor()
    assert store.latest_manifest_id() == grandchild.manifest_id
    assert not store.recover_unpublished_successor()
    assert store.load_latest_verified_snapshot().graph_verified


def test_recover_unpublished_successor_rejects_fork_without_pointer_move(
    tmp_path: Path,
) -> None:
    """Two valid direct children are ambiguous and fail closed under the lock."""
    sanitizer = make_sanitizer()
    store = make_store(tmp_path / "recovery-fork", Environment.BENCHMARK, sanitizer)
    run, run_entry = create_run(store, sanitizer, Environment.BENCHMARK)
    base = make_manifest(run, (run_entry,))
    base_entry = store.write_manifest(base, outcome=OutcomeClass.INCOMPLETE)
    first = make_manifest(
        run,
        (run_entry, base_entry),
        previous=base.manifest_id,
        created_at=NOW + timedelta(seconds=4),
    )
    second = make_manifest(
        run,
        (run_entry, base_entry),
        previous=base.manifest_id,
        created_at=NOW + timedelta(seconds=5),
    )
    store.write(first, outcome=OutcomeClass.INCOMPLETE)
    store.write(second, outcome=OutcomeClass.INCOMPLETE)

    with pytest.raises(ArtifactError, match=ArtifactErrorCode.IMMUTABLE_CONFLICT.value):
        store.recover_unpublished_successor()
    assert store.latest_manifest_id() == base.manifest_id


def test_recover_unpublished_successor_rejects_wrong_configuration(
    tmp_path: Path,
) -> None:
    """A direct child with mismatched run configuration cannot move latest."""
    sanitizer = make_sanitizer()
    store = make_store(
        tmp_path / "recovery-wrong-config",
        Environment.BENCHMARK,
        sanitizer,
    )
    run, run_entry = create_run(store, sanitizer, Environment.BENCHMARK)
    base = make_manifest(run, (run_entry,))
    base_entry = store.write_manifest(base, outcome=OutcomeClass.INCOMPLETE)
    wrong = ArtifactManifest.create(
        environment=run.environment,
        run_record_id=run.record_id,
        configuration_hash="f" * 64,
        previous_manifest_id=base.manifest_id,
        entries=(run_entry, base_entry),
        created_at=NOW + timedelta(seconds=4),
    )
    store.write(wrong, outcome=OutcomeClass.INCOMPLETE)

    with pytest.raises(ArtifactError, match=ArtifactErrorCode.IMMUTABLE_CONFLICT.value):
        store.recover_unpublished_successor()
    assert store.latest_manifest_id() == base.manifest_id


def test_recover_unpublished_successor_rejects_corrupt_direct_manifest(
    tmp_path: Path,
) -> None:
    """A corrupt direct manifest file fails closed without moving latest."""
    sanitizer = make_sanitizer()
    root = tmp_path / "recovery-corrupt"
    store = make_store(root, Environment.BENCHMARK, sanitizer)
    run, run_entry = create_run(store, sanitizer, Environment.BENCHMARK)
    base = make_manifest(run, (run_entry,))
    base_entry = store.write_manifest(base, outcome=OutcomeClass.INCOMPLETE)
    successor = make_manifest(
        run,
        (run_entry, base_entry),
        previous=base.manifest_id,
        created_at=NOW + timedelta(seconds=4),
    )
    store.write(successor, outcome=OutcomeClass.INCOMPLETE)
    (root / "manifests" / f"{successor.manifest_id}.json").write_bytes(b"{}")

    with pytest.raises(ArtifactError):
        store.recover_unpublished_successor()
    assert store.latest_manifest_id() == base.manifest_id
