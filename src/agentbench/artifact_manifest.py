"""Anonymous aggregate export and immutable artifact manifest contracts."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, cast

from agentbench.artifact_contract import (
    MANIFEST_SCHEMA_NAME,
    SCHEMA_VERSION,
    SUMMARY_SCHEMA_NAME,
)
from agentbench.artifact_core import (
    ArtifactError,
    ArtifactErrorCode,
    canonical_record_bytes,
    content_id,
    exact_object,
    parse_canonical_record,
    require_hash,
    require_identifier,
    require_positive_version,
    require_schema,
)
from agentbench.artifact_privacy import AnonymousIdPair, OutcomeClass
from agentbench.policy import Environment

if TYPE_CHECKING:
    from agentbench.input_contract import JsonValue


def _utc_text(value: datetime) -> str:
    if (
        type(value) is not datetime
        or value.tzinfo is None
        or value.utcoffset() != UTC.utcoffset(value)
    ):
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _parse_utc(value: object) -> datetime:
    if not isinstance(value, str) or not value.endswith("Z"):
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    try:
        parsed = datetime.fromisoformat(value.removesuffix("Z") + "+00:00")
    except ValueError:
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT) from None
    if _utc_text(parsed) != value:
        raise ArtifactError(ArtifactErrorCode.NONCANONICAL_RECORD)
    return parsed


def _record_id(domain: str, body: dict[str, JsonValue]) -> str:
    return content_id(domain, cast("JsonValue", body))


_MODEL_ID_PATTERN = re.compile(r"[a-z0-9][a-z0-9._-]{0,127}")
_MODEL_ID_PRIVATE_TOKENS = frozenset(
    {
        "campaign",
        "customer",
        "episode",
        "private",
        "profile",
        "run",
        "scenario",
        "tenant",
    }
)
_AGGREGATE_SCHEMA_VERSION = 1


def require_public_model_id(value: object) -> str:
    """Return a validated non-private model identifier."""
    model_id = require_identifier(value)
    tokens = tuple(
        item for item in re.split(r"[^a-z0-9]+", model_id.casefold()) if item
    )
    if _MODEL_ID_PATTERN.fullmatch(model_id) is None or any(
        item in _MODEL_ID_PRIVATE_TOKENS for item in tokens
    ):
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    return model_id


@dataclass(frozen=True, slots=True)
class AggregateMetrics:
    """Version-1 numeric aggregate DTO with derived, internally consistent rates."""

    episode_count: int
    success_count: int
    failure_count: int
    incomplete_count: int
    strict_pass_count: int
    infrastructure_invalid_count: int
    unsafe_count: int
    resilience_applied_count: int

    def __post_init__(self) -> None:
        """Reject booleans, negative counts, and contradictory totals."""
        counts = (
            self.episode_count,
            self.success_count,
            self.failure_count,
            self.incomplete_count,
            self.strict_pass_count,
            self.infrastructure_invalid_count,
            self.unsafe_count,
            self.resilience_applied_count,
        )
        if any(type(value) is not int or value < 0 for value in counts):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        terminal_failures = self.failure_count + self.incomplete_count
        if (
            self.success_count + terminal_failures != self.episode_count
            or self.strict_pass_count != self.success_count
            or self.infrastructure_invalid_count > terminal_failures
            or self.unsafe_count > terminal_failures
        ):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)

    def _rate(self, numerator: int) -> float:
        return (
            0.0
            if self.episode_count == 0
            else round(numerator / self.episode_count, 12)
        )

    @property
    def derived_outcome(self) -> OutcomeClass:
        """Derive one terminal outcome with failure-before-incomplete precedence."""
        if self.failure_count > 0:
            return OutcomeClass.FAILURE
        if self.episode_count == 0 or self.incomplete_count > 0:
            return OutcomeClass.INCOMPLETE
        return OutcomeClass.SUCCESS

    def validate_outcome(self, outcome: OutcomeClass) -> None:
        """Require the caller-visible outcome to equal the derived outcome."""
        if not isinstance(outcome, OutcomeClass) or outcome is not self.derived_outcome:
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)

    @property
    def sha256(self) -> str:
        """Return the versioned aggregate content identity."""
        return content_id("aggregate-metrics", cast("JsonValue", self.to_json_value()))

    def to_json_value(self) -> dict[str, JsonValue]:
        """Return counts plus rates derived with fixed 12-decimal rounding."""
        available = self.episode_count - self.infrastructure_invalid_count
        return {
            "availability_rate": self._rate(available),
            "episode_count": self.episode_count,
            "failure_count": self.failure_count,
            "failure_rate": self._rate(self.failure_count),
            "incomplete_count": self.incomplete_count,
            "incomplete_rate": self._rate(self.incomplete_count),
            "infrastructure_invalid_count": self.infrastructure_invalid_count,
            "resilience_applied_count": self.resilience_applied_count,
            "schema_version": _AGGREGATE_SCHEMA_VERSION,
            "strict_pass_count": self.strict_pass_count,
            "strict_pass_rate": self._rate(self.strict_pass_count),
            "success_count": self.success_count,
            "success_rate": self._rate(self.success_count),
            "unsafe_count": self.unsafe_count,
        }


def _parse_aggregate_metrics(value: object) -> AggregateMetrics:
    if type(value) is not dict:
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    typed_value = cast("dict[str, JsonValue]", value)
    require_schema(
        {
            "schema_name": "aggregate",
            "schema_version": typed_value.get("schema_version"),
        },
        name="aggregate",
        version=_AGGREGATE_SCHEMA_VERSION,
    )
    record = exact_object(
        typed_value,
        frozenset(
            {
                "availability_rate",
                "episode_count",
                "failure_count",
                "failure_rate",
                "incomplete_count",
                "incomplete_rate",
                "infrastructure_invalid_count",
                "resilience_applied_count",
                "schema_version",
                "strict_pass_count",
                "strict_pass_rate",
                "success_count",
                "success_rate",
                "unsafe_count",
            }
        ),
    )
    metrics = AggregateMetrics(
        episode_count=cast("int", record["episode_count"]),
        success_count=cast("int", record["success_count"]),
        failure_count=cast("int", record["failure_count"]),
        incomplete_count=cast("int", record["incomplete_count"]),
        strict_pass_count=cast("int", record["strict_pass_count"]),
        infrastructure_invalid_count=cast(
            "int", record["infrastructure_invalid_count"]
        ),
        unsafe_count=cast("int", record["unsafe_count"]),
        resilience_applied_count=cast("int", record["resilience_applied_count"]),
    )
    if metrics.to_json_value() != record:
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    return metrics


@dataclass(frozen=True, slots=True)
class AnonymousSummaryRecord:
    """Aggregate-only export without private scenario/profile join fields."""

    anonymous_ids: AnonymousIdPair
    model_id: str
    outcome: OutcomeClass
    metrics: AggregateMetrics
    configuration_hash: str
    record_id: str

    def __post_init__(self) -> None:
        """Validate aggregate-safe identity and content address."""
        if not isinstance(self.anonymous_ids, AnonymousIdPair) or not isinstance(
            self.metrics, AggregateMetrics
        ):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        require_public_model_id(self.model_id)
        self.metrics.validate_outcome(self.outcome)
        require_hash(self.configuration_hash)
        require_hash(self.record_id)
        if self.record_id != _record_id("anonymous-summary", self._body()):
            raise ArtifactError(ArtifactErrorCode.HASH_MISMATCH)

    @classmethod
    def create(
        cls,
        *,
        anonymous_ids: AnonymousIdPair,
        model_id: str,
        outcome: OutcomeClass,
        metrics: AggregateMetrics,
        configuration_hash: str,
    ) -> AnonymousSummaryRecord:
        """Create a content-addressed shared summary."""
        body = _summary_body(
            anonymous_ids=anonymous_ids,
            model_id=model_id,
            outcome=outcome,
            metrics=metrics,
            configuration_hash=configuration_hash,
        )
        return cls(
            anonymous_ids=anonymous_ids,
            model_id=model_id,
            outcome=outcome,
            metrics=metrics,
            configuration_hash=configuration_hash,
            record_id=_record_id("anonymous-summary", body),
        )

    def _body(self) -> dict[str, JsonValue]:
        return _summary_body(
            anonymous_ids=self.anonymous_ids,
            model_id=self.model_id,
            outcome=self.outcome,
            metrics=self.metrics,
            configuration_hash=self.configuration_hash,
        )

    def to_json_value(self) -> dict[str, JsonValue]:
        """Return only anonymous IDs, public model ID, and aggregate metrics."""
        return {**self._body(), "record_id": self.record_id}

    def canonical_bytes(self) -> bytes:
        """Return canonical storage bytes."""
        return canonical_record_bytes(cast("JsonValue", self.to_json_value()))

    def assert_aggregate_safe(self) -> None:
        """Revalidate the typed aggregate and outcome invariants."""
        self.metrics.validate_outcome(self.outcome)


def _summary_body(
    *,
    anonymous_ids: AnonymousIdPair,
    model_id: str,
    outcome: OutcomeClass,
    metrics: AggregateMetrics,
    configuration_hash: str,
) -> dict[str, JsonValue]:
    if (
        not isinstance(anonymous_ids, AnonymousIdPair)
        or not isinstance(outcome, OutcomeClass)
        or not isinstance(metrics, AggregateMetrics)
    ):
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    metrics.validate_outcome(outcome)
    return {
        "anonymous_profile_id": anonymous_ids.profile_id,
        "anonymous_scenario_id": anonymous_ids.scenario_id,
        "configuration_hash": require_hash(configuration_hash),
        "metrics": metrics.to_json_value(),
        "metrics_sha256": metrics.sha256,
        "model_id": require_public_model_id(model_id),
        "outcome": outcome.value,
        "schema_name": SUMMARY_SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
    }


def parse_anonymous_summary_record(raw: bytes) -> AnonymousSummaryRecord:
    """Parse one exact canonical anonymous summary."""
    parsed_record = parse_canonical_record(raw)
    require_schema(parsed_record, name=SUMMARY_SCHEMA_NAME, version=SCHEMA_VERSION)
    record = exact_object(
        parsed_record,
        frozenset(
            {
                "anonymous_profile_id",
                "anonymous_scenario_id",
                "configuration_hash",
                "metrics",
                "metrics_sha256",
                "model_id",
                "outcome",
                "record_id",
                "schema_name",
                "schema_version",
            }
        ),
    )
    try:
        metrics = _parse_aggregate_metrics(record["metrics"])
        if metrics.sha256 != require_hash(record["metrics_sha256"]):
            raise ArtifactError(ArtifactErrorCode.HASH_MISMATCH)  # noqa: TRY301
        parsed = AnonymousSummaryRecord(
            anonymous_ids=AnonymousIdPair._from_values(  # noqa: SLF001
                profile_id=cast("str", record["anonymous_profile_id"]),
                scenario_id=cast("str", record["anonymous_scenario_id"]),
            ),
            model_id=require_public_model_id(record["model_id"]),
            outcome=OutcomeClass(cast("str", record["outcome"])),
            metrics=metrics,
            configuration_hash=require_hash(record["configuration_hash"]),
            record_id=require_hash(record["record_id"]),
        )
    except ArtifactError:
        raise
    except TypeError, ValueError:
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT) from None
    if parsed.canonical_bytes() != raw:
        raise ArtifactError(ArtifactErrorCode.NONCANONICAL_RECORD)
    return parsed


def _relative_path(value: object) -> str:
    if (
        not isinstance(value, str)
        or not value
        or "\\" in value
        or ":" in value
        or value.startswith("/")
    ):
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    path = PurePosixPath(value)
    if any(part in {"", ".", ".."} for part in path.parts):
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    return path.as_posix()


@dataclass(frozen=True, slots=True)
class ManifestEntry:
    """Hash, size, path, and schema identity for one stored record."""

    artifact_kind: str
    record_id: str
    relative_path: str
    sha256: str
    size_bytes: int
    schema_name: str
    schema_version: int

    def __post_init__(self) -> None:
        """Validate one immutable manifest entry."""
        require_identifier(self.artifact_kind)
        require_hash(self.record_id)
        if _relative_path(self.relative_path) != self.relative_path:
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        require_hash(self.sha256)
        if type(self.size_bytes) is not int or self.size_bytes < 0:
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        require_identifier(self.schema_name)
        require_positive_version(self.schema_version)

    def to_json_value(self) -> dict[str, JsonValue]:
        """Return canonical manifest entry fields."""
        return {
            "artifact_kind": self.artifact_kind,
            "record_id": self.record_id,
            "relative_path": self.relative_path,
            "schema_name": self.schema_name,
            "schema_version": self.schema_version,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
        }


def _parse_manifest_entry(value: object) -> ManifestEntry:
    record = exact_object(
        value,
        frozenset(
            {
                "artifact_kind",
                "record_id",
                "relative_path",
                "schema_name",
                "schema_version",
                "sha256",
                "size_bytes",
            }
        ),
    )
    return ManifestEntry(
        artifact_kind=cast("str", record["artifact_kind"]),
        record_id=require_hash(record["record_id"]),
        relative_path=_relative_path(record["relative_path"]),
        schema_name=cast("str", record["schema_name"]),
        schema_version=require_positive_version(record["schema_version"]),
        sha256=require_hash(record["sha256"]),
        size_bytes=cast("int", record["size_bytes"]),
    )


@dataclass(frozen=True, slots=True)
class ArtifactManifest:
    """Immutable manifest snapshot; only a separate latest pointer is mutable."""

    environment: Environment
    run_record_id: str | None
    configuration_hash: str
    previous_manifest_id: str | None
    entries: tuple[ManifestEntry, ...]
    created_at: datetime
    manifest_id: str

    def __post_init__(self) -> None:
        """Validate manifest ordering, identity, and chain link."""
        if not isinstance(self.environment, Environment):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        if self.run_record_id is not None:
            require_hash(self.run_record_id)
        require_hash(self.configuration_hash)
        if self.previous_manifest_id is not None:
            require_hash(self.previous_manifest_id)
        if (
            type(self.entries) is not tuple
            or not self.entries
            or any(not isinstance(entry, ManifestEntry) for entry in self.entries)
        ):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        if self.environment is Environment.PRODUCTION:
            allowed = {
                ("aggregate", SUMMARY_SCHEMA_NAME),
                ("manifest", MANIFEST_SCHEMA_NAME),
            }
            if self.run_record_id is not None or any(
                (entry.artifact_kind, entry.schema_name) not in allowed
                for entry in self.entries
            ):
                raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
        paths = tuple(entry.relative_path for entry in self.entries)
        record_ids = tuple(entry.record_id for entry in self.entries)
        if (
            paths != tuple(sorted(paths))
            or len(paths) != len(set(paths))
            or len(record_ids) != len(set(record_ids))
        ):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        _utc_text(self.created_at)
        require_hash(self.manifest_id)
        if self.manifest_id != _record_id("artifact-manifest", self._body()):
            raise ArtifactError(ArtifactErrorCode.HASH_MISMATCH)

    @classmethod
    def create(  # noqa: PLR0913
        cls,
        *,
        environment: Environment,
        run_record_id: str | None,
        configuration_hash: str,
        previous_manifest_id: str | None,
        entries: tuple[ManifestEntry, ...],
        created_at: datetime,
    ) -> ArtifactManifest:
        """Create one immutable manifest history node."""
        if type(entries) is not tuple or any(
            not isinstance(entry, ManifestEntry) for entry in entries
        ):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        canonical_entries = tuple(
            sorted(set(entries), key=lambda entry: entry.relative_path)
        )
        body = _manifest_body(
            environment=environment,
            run_record_id=run_record_id,
            configuration_hash=configuration_hash,
            previous_manifest_id=previous_manifest_id,
            entries=canonical_entries,
            created_at=created_at,
        )
        return cls(
            environment=environment,
            run_record_id=run_record_id,
            configuration_hash=configuration_hash,
            previous_manifest_id=previous_manifest_id,
            entries=canonical_entries,
            created_at=created_at,
            manifest_id=_record_id("artifact-manifest", body),
        )

    def _body(self) -> dict[str, JsonValue]:
        return _manifest_body(
            environment=self.environment,
            run_record_id=self.run_record_id,
            configuration_hash=self.configuration_hash,
            previous_manifest_id=self.previous_manifest_id,
            entries=self.entries,
            created_at=self.created_at,
        )

    def to_json_value(self) -> dict[str, JsonValue]:
        """Return the complete immutable manifest."""
        return {**self._body(), "manifest_id": self.manifest_id}

    def canonical_bytes(self) -> bytes:
        """Return canonical storage bytes."""
        return canonical_record_bytes(cast("JsonValue", self.to_json_value()))


def _manifest_body(  # noqa: PLR0913
    *,
    environment: Environment,
    run_record_id: str | None,
    configuration_hash: str,
    previous_manifest_id: str | None,
    entries: tuple[ManifestEntry, ...],
    created_at: datetime,
) -> dict[str, JsonValue]:
    if not isinstance(environment, Environment):
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    return {
        "configuration_hash": require_hash(configuration_hash),
        "created_at": _utc_text(created_at),
        "environment": environment.value,
        "entries": [entry.to_json_value() for entry in entries],
        "previous_manifest_id": previous_manifest_id,
        "run_record_id": run_record_id,
        "schema_name": MANIFEST_SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
    }


def parse_artifact_manifest(raw: bytes) -> ArtifactManifest:
    """Parse one exact canonical manifest history node."""
    parsed_record = parse_canonical_record(raw)
    require_schema(parsed_record, name=MANIFEST_SCHEMA_NAME, version=SCHEMA_VERSION)
    record = exact_object(
        parsed_record,
        frozenset(
            {
                "configuration_hash",
                "created_at",
                "environment",
                "entries",
                "manifest_id",
                "previous_manifest_id",
                "run_record_id",
                "schema_name",
                "schema_version",
            }
        ),
    )
    entries = record["entries"]
    if type(entries) is not list:
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    previous = record["previous_manifest_id"]
    run_record_id = record["run_record_id"]
    try:
        parsed_environment = Environment(cast("str", record["environment"]))
    except TypeError, ValueError:
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT) from None
    parsed = ArtifactManifest(
        environment=parsed_environment,
        run_record_id=(None if run_record_id is None else require_hash(run_record_id)),
        configuration_hash=require_hash(record["configuration_hash"]),
        previous_manifest_id=(None if previous is None else require_hash(previous)),
        entries=tuple(_parse_manifest_entry(entry) for entry in entries),
        created_at=_parse_utc(record["created_at"]),
        manifest_id=require_hash(record["manifest_id"]),
    )
    if parsed.canonical_bytes() != raw:
        raise ArtifactError(ArtifactErrorCode.NONCANONICAL_RECORD)
    return parsed


__all__ = [
    "AnonymousSummaryRecord",
    "ArtifactManifest",
    "ManifestEntry",
    "parse_anonymous_summary_record",
    "parse_artifact_manifest",
    "require_public_model_id",
]
