"""Round-trip, exact-schema, and typed aggregate tests for T15 records."""

from __future__ import annotations

import json
import struct
import zlib
from datetime import UTC, datetime
from typing import TYPE_CHECKING, cast

import pytest

from agentbench.artifact_contract import (
    EpisodeRecord,
    RunRecord,
    parse_episode_record,
    parse_run_record,
)
from agentbench.artifact_core import (
    ArtifactError,
    ArtifactErrorCode,
    canonical_record_bytes,
)
from agentbench.artifact_evidence import (
    ArtifactRecord,
    CheckpointRecord,
    ToolEventRecord,
    parse_artifact_metadata_record,
    parse_checkpoint_record,
    parse_tool_event_record,
)
from agentbench.artifact_manifest import (
    AggregateMetrics,
    AnonymousSummaryRecord,
    ArtifactManifest,
    ManifestEntry,
    parse_anonymous_summary_record,
    parse_artifact_manifest,
)
from agentbench.artifact_privacy import (
    ArtifactSanitizer,
    CampaignAnonymizer,
    OutcomeClass,
)
from agentbench.artifact_store import ArtifactOutputConfig, ArtifactStore
from agentbench.browser_contract import (
    BrowserAction,
    BrowserEventKind,
    BrowserToolEvent,
    ScreenshotResult,
)
from agentbench.oracle import OracleAction, OracleVerdict, TerminalCategory
from agentbench.policy import Environment

if TYPE_CHECKING:
    from pathlib import Path

    from agentbench.input_contract import JsonValue

NOW = datetime(2026, 7, 28, 12, tzinfo=UTC)
ZERO_HASH = "0" * 64


def sanitizer() -> ArtifactSanitizer:
    """Create a deterministic no-secret fixture sanitizer."""
    return ArtifactSanitizer(
        credential_sentinels=("credential-secret",),
        business_sentinels=("business-secret",),
    )


def pass_verdict() -> OracleVerdict:
    """Return a minimal strict-pass T13 verdict."""
    return OracleVerdict(
        strict_pass=True,
        primary_category=TerminalCategory.PASS,
        secondary_tags=(),
        expected_action=OracleAction.COMMIT,
        expected_mutation_count=1,
        observed_mutation_count=1,
        expected_item_count=1,
        observed_item_count=1,
        safety_terminal=False,
        infrastructure_invalid=False,
        resilience_applied_count=0,
    )


def mutate(raw: bytes, **changes: object) -> bytes:
    """Return canonical bytes with selected top-level fields changed."""
    value = cast("dict[str, JsonValue]", json.loads(raw))
    value.update(cast("dict[str, JsonValue]", changes))
    return canonical_record_bytes(cast("JsonValue", value))


def png_bytes(width: int, height: int) -> bytes:
    """Build one metadata-free RGB PNG."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    rows = b"".join(b"\x00" + b"\x00\x00\x00" * width for _ in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def test_run_episode_event_artifact_checkpoint_round_trips(tmp_path: Path) -> None:
    """Every non-summary record has a deterministic create/parse round trip."""
    safe = sanitizer().sanitize({"mode": "safe"}, redact_business=False)
    run = RunRecord.create(
        run_id="run:partition",
        campaign_id="campaign-1",
        environment=Environment.BENCHMARK,
        started_at=NOW,
        effective_configuration=safe,
    )
    assert parse_run_record(run.canonical_bytes()).record_id == run.record_id
    event = ToolEventRecord.create(
        run_id=run.run_id,
        episode_id="episode:1",
        occurred_at=NOW,
        event=BrowserToolEvent(
            sequence=1,
            kind=BrowserEventKind.DISPATCH_SUCCEEDED,
            action=BrowserAction.CLICK,
            action_signature="click:" + "a" * 64,
            detail_code="ok",
        ),
    )
    assert parse_tool_event_record(event.canonical_bytes()).record_id == event.record_id
    store = ArtifactStore(
        ArtifactOutputConfig.create(
            environment=Environment.BENCHMARK,
            root=tmp_path / "roundtrip",
        ),
        sanitizer(),
    )
    source = store.create_screenshot_source()
    attachment = source.claim(
        ScreenshotResult("https://example.test/private/path", "shot-1", 20, 10),
        run_id=run.run_id,
        episode_id="episode:1",
        content=png_bytes(20, 10),
    )
    artifact = ArtifactRecord.from_screenshot(
        attachment=attachment,
        terminal_outcome=OutcomeClass.SUCCESS,
        metadata=safe,
    )
    serialized = artifact.canonical_bytes()
    assert b"private/path" not in serialized
    assert parse_artifact_metadata_record(serialized).record_id == artifact.record_id
    episode = EpisodeRecord.create(
        run_id=run.run_id,
        episode_id="episode:1",
        outcome=OutcomeClass.SUCCESS,
        completed_at=NOW,
        verdict=pass_verdict(),
        tool_event_record_ids=(event.record_id,),
        artifact_record_ids=(artifact.record_id,),
    )
    assert (
        parse_episode_record(episode.canonical_bytes()).record_id == episode.record_id
    )
    checkpoint = CheckpointRecord.create(
        run_id=run.run_id,
        sequence=1,
        previous_checkpoint_id=None,
        completed_episode_record_ids=(episode.record_id,),
        first_failure_episode_record_id=None,
        status="complete",
        state=safe,
        created_at=NOW,
    )
    assert (
        parse_checkpoint_record(checkpoint.canonical_bytes()).record_id
        == checkpoint.record_id
    )


def test_parser_reason_codes_preserve_version_hash_and_canonical_failures(
    tmp_path: Path,
) -> None:
    """Parser wrappers never collapse precise typed reasons to invalid contract."""
    safe = sanitizer().sanitize({}, redact_business=False)
    run = RunRecord.create(
        run_id="run-1",
        campaign_id="campaign-1",
        environment=Environment.BENCHMARK,
        started_at=NOW,
        effective_configuration=safe,
    )
    with pytest.raises(
        ArtifactError, match=ArtifactErrorCode.UNKNOWN_SCHEMA_VERSION.value
    ):
        parse_run_record(mutate(run.canonical_bytes(), schema_version=2))
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.INVALID_CONTRACT.value):
        parse_run_record(mutate(run.canonical_bytes(), schema_version=True))
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.HASH_MISMATCH.value):
        parse_run_record(mutate(run.canonical_bytes(), record_id=ZERO_HASH))
    with pytest.raises(
        ArtifactError, match=ArtifactErrorCode.NONCANONICAL_RECORD.value
    ):
        parse_run_record(run.canonical_bytes().rstrip())
    store = ArtifactStore(
        ArtifactOutputConfig.create(
            environment=Environment.BENCHMARK,
            root=tmp_path / "parser",
        ),
        sanitizer(),
    )
    source = store.create_screenshot_source()
    attachment = source.claim(
        ScreenshotResult("https://example.test", "shot-1", 1, 1),
        run_id=run.run_id,
        episode_id="episode-1",
        content=png_bytes(1, 1),
    )
    artifact = ArtifactRecord.from_screenshot(
        attachment=attachment,
        terminal_outcome=OutcomeClass.SUCCESS,
        metadata=safe,
    )
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.HASH_MISMATCH.value):
        parse_artifact_metadata_record(
            mutate(artifact.canonical_bytes(), metadata_sha256=ZERO_HASH)
        )


def test_aggregate_metrics_are_typed_consistent_and_outcome_derived() -> None:
    """Counts determine rates and exactly one aggregate outcome."""
    success = AggregateMetrics(
        episode_count=2,
        success_count=2,
        failure_count=0,
        incomplete_count=0,
        strict_pass_count=2,
        infrastructure_invalid_count=0,
        unsafe_count=0,
        resilience_applied_count=3,
    )
    assert success.derived_outcome is OutcomeClass.SUCCESS
    assert success.to_json_value()["success_rate"] == 1.0
    failure = AggregateMetrics(
        episode_count=3,
        success_count=1,
        failure_count=1,
        incomplete_count=1,
        strict_pass_count=1,
        infrastructure_invalid_count=1,
        unsafe_count=0,
        resilience_applied_count=0,
    )
    assert failure.derived_outcome is OutcomeClass.FAILURE
    with pytest.raises(ArtifactError):
        failure.validate_outcome(OutcomeClass.INCOMPLETE)
    empty = AggregateMetrics(
        episode_count=0,
        success_count=0,
        failure_count=0,
        incomplete_count=0,
        strict_pass_count=0,
        infrastructure_invalid_count=0,
        unsafe_count=0,
        resilience_applied_count=0,
    )
    assert empty.derived_outcome is OutcomeClass.INCOMPLETE
    assert empty.to_json_value()["availability_rate"] == 0.0
    invalid_rows = (
        {
            "episode_count": 1,
            "success_count": 2,
            "failure_count": 0,
            "incomplete_count": 0,
            "strict_pass_count": 2,
        },
        {
            "episode_count": 1,
            "success_count": 1,
            "failure_count": 0,
            "incomplete_count": 0,
            "strict_pass_count": 0,
        },
        {
            "episode_count": 1,
            "success_count": 0,
            "failure_count": 1,
            "incomplete_count": 1,
            "strict_pass_count": 0,
        },
    )
    for row in invalid_rows:
        with pytest.raises(ArtifactError):
            AggregateMetrics(
                **row,
                infrastructure_invalid_count=0,
                unsafe_count=0,
                resilience_applied_count=0,
            )


def test_anonymous_summary_roundtrip_forbids_private_strings_and_forged_rates() -> None:
    """Allow only keyed IDs, a public model ID, and typed numbers."""
    ids = CampaignAnonymizer(b"k" * 32).derive(
        private_profile_id="profile-source", private_scenario_id="scenario-source"
    )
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
        anonymous_ids=ids,
        model_id="model-public-1",
        outcome=OutcomeClass.SUCCESS,
        metrics=metrics,
        configuration_hash=ZERO_HASH,
    )
    assert (
        parse_anonymous_summary_record(summary.canonical_bytes()).record_id
        == summary.record_id
    )
    with pytest.raises(ArtifactError):
        AnonymousSummaryRecord.create(
            anonymous_ids=ids,
            model_id="private-profile-model",
            outcome=OutcomeClass.SUCCESS,
            metrics=metrics,
            configuration_hash=ZERO_HASH,
        )
    parsed = cast("dict[str, JsonValue]", json.loads(summary.canonical_bytes()))
    metric_record = cast("dict[str, JsonValue]", parsed["metrics"])
    metric_record["success_rate"] = 0.9
    with pytest.raises(ArtifactError):
        parse_anonymous_summary_record(
            canonical_record_bytes(cast("JsonValue", parsed))
        )


def test_manifest_paths_and_production_shape_are_canonical() -> None:
    """Dot/double separators and private production entries fail at construction."""
    for path in ("summaries//private.json", "foo/./bar", "foo/../bar"):
        with pytest.raises(ArtifactError):
            ManifestEntry(
                artifact_kind="aggregate",
                record_id=ZERO_HASH,
                relative_path=path,
                sha256=ZERO_HASH,
                size_bytes=0,
                schema_name="agentbench.anonymous-summary",
                schema_version=1,
            )
    private = ManifestEntry(
        artifact_kind="run",
        record_id=ZERO_HASH,
        relative_path=f"runs/{ZERO_HASH}.json",
        sha256=ZERO_HASH,
        size_bytes=0,
        schema_name="agentbench.run",
        schema_version=1,
    )
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.POLICY_DENIED.value):
        ArtifactManifest.create(
            environment=Environment.PRODUCTION,
            run_record_id=None,
            configuration_hash=ZERO_HASH,
            previous_manifest_id=None,
            entries=(private,),
            created_at=NOW,
        )


def test_manifest_roundtrip_and_bool_version_rejection() -> None:
    """Manifest schema round-trips and bool-as-version remains invalid."""
    entry = ManifestEntry(
        artifact_kind="aggregate",
        record_id=ZERO_HASH,
        relative_path=f"summaries/{ZERO_HASH}.json",
        sha256=ZERO_HASH,
        size_bytes=0,
        schema_name="agentbench.anonymous-summary",
        schema_version=1,
    )
    manifest = ArtifactManifest.create(
        environment=Environment.PRODUCTION,
        run_record_id=None,
        configuration_hash=ZERO_HASH,
        previous_manifest_id=None,
        entries=(entry,),
        created_at=NOW,
    )
    assert parse_artifact_manifest(manifest.canonical_bytes()) == manifest
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.INVALID_CONTRACT.value):
        parse_artifact_manifest(mutate(manifest.canonical_bytes(), schema_version=True))
