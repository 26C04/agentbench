"""Versioned run, episode, event, artifact, checkpoint, and manifest schemas."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, cast

from agentbench.artifact_core import (
    ArtifactError,
    ArtifactErrorCode,
    SanitizationProfile,
    SanitizedPayload,
    canonical_record_bytes,
    content_id,
    exact_object,
    parse_canonical_record,
    require_hash,
    require_identifier,
    require_schema,
)
from agentbench.artifact_privacy import (
    OutcomeClass,
)
from agentbench.oracle import (
    OracleAction,
    OracleVerdict,
    SecondaryTag,
    TerminalCategory,
)
from agentbench.policy import Environment

if TYPE_CHECKING:
    from agentbench.input_contract import JsonValue


RUN_SCHEMA_NAME = "agentbench.run"
EPISODE_SCHEMA_NAME = "agentbench.episode"
TOOL_EVENT_SCHEMA_NAME = "agentbench.tool-event"
ARTIFACT_SCHEMA_NAME = "agentbench.artifact"
CHECKPOINT_SCHEMA_NAME = "agentbench.checkpoint"
SUMMARY_SCHEMA_NAME = "agentbench.anonymous-summary"
MANIFEST_SCHEMA_NAME = "agentbench.artifact-manifest"
SCHEMA_VERSION = 1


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


def _payload_json(payload: SanitizedPayload) -> JsonValue:
    if not isinstance(payload, SanitizedPayload):
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    return payload.to_json_value()


def _payload_from_record(value: object, digest: object) -> SanitizedPayload:
    expected = require_hash(digest)
    for profile in SanitizationProfile:
        payload = SanitizedPayload._from_value(  # noqa: SLF001
            cast("JsonValue", value),
            profile=profile,
        )
        if payload.sha256 == expected:
            return payload
    raise ArtifactError(ArtifactErrorCode.HASH_MISMATCH)


def _strict_ids(values: object, *, sorted_values: bool) -> tuple[str, ...]:
    if type(values) is not list:
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    identifiers = tuple(require_hash(item) for item in values)
    if len(identifiers) != len(set(identifiers)) or (
        sorted_values and identifiers != tuple(sorted(identifiers))
    ):
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    return identifiers


def _record_id(domain: str, body: dict[str, JsonValue]) -> str:
    return content_id(domain, cast("JsonValue", body))


@dataclass(frozen=True, slots=True)
class RunRecord:
    """One immutable run header with the effective configuration hash."""

    run_id: str
    campaign_id: str
    environment: Environment
    started_at: datetime
    effective_configuration: SanitizedPayload
    configuration_hash: str
    record_id: str

    def __post_init__(self) -> None:
        """Validate complete run identity and its content address."""
        require_identifier(self.run_id)
        require_identifier(self.campaign_id)
        if not isinstance(self.environment, Environment):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        _utc_text(self.started_at)
        if (
            not isinstance(self.effective_configuration, SanitizedPayload)
            or self.configuration_hash != self.effective_configuration.sha256
        ):
            raise ArtifactError(ArtifactErrorCode.HASH_MISMATCH)
        require_hash(self.record_id)
        if self.record_id != _record_id("run-record", self._body()):
            raise ArtifactError(ArtifactErrorCode.HASH_MISMATCH)

    @classmethod
    def create(
        cls,
        *,
        run_id: str,
        campaign_id: str,
        environment: Environment,
        started_at: datetime,
        effective_configuration: SanitizedPayload,
    ) -> RunRecord:
        """Create a content-addressed run record."""
        if not isinstance(effective_configuration, SanitizedPayload):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        body = _run_body(
            run_id=run_id,
            campaign_id=campaign_id,
            environment=environment,
            started_at=started_at,
            effective_configuration=effective_configuration,
        )
        return cls(
            run_id=run_id,
            campaign_id=campaign_id,
            environment=environment,
            started_at=started_at,
            effective_configuration=effective_configuration,
            configuration_hash=effective_configuration.sha256,
            record_id=_record_id("run-record", body),
        )

    def _body(self) -> dict[str, JsonValue]:
        return _run_body(
            run_id=self.run_id,
            campaign_id=self.campaign_id,
            environment=self.environment,
            started_at=self.started_at,
            effective_configuration=self.effective_configuration,
        )

    def to_json_value(self) -> dict[str, JsonValue]:
        """Return the complete versioned run record."""
        return {**self._body(), "record_id": self.record_id}

    def canonical_bytes(self) -> bytes:
        """Return canonical storage bytes."""
        return canonical_record_bytes(cast("JsonValue", self.to_json_value()))


def _run_body(
    *,
    run_id: str,
    campaign_id: str,
    environment: Environment,
    started_at: datetime,
    effective_configuration: SanitizedPayload,
) -> dict[str, JsonValue]:
    require_identifier(run_id)
    require_identifier(campaign_id)
    if not isinstance(environment, Environment):
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    if not isinstance(effective_configuration, SanitizedPayload):
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    return {
        "campaign_id": campaign_id,
        "configuration_hash": effective_configuration.sha256,
        "effective_configuration": _payload_json(effective_configuration),
        "environment": environment.value,
        "run_id": run_id,
        "schema_name": RUN_SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "started_at": _utc_text(started_at),
    }


def parse_run_record(raw: bytes) -> RunRecord:
    """Parse one exact canonical run record."""
    parsed_record = parse_canonical_record(raw)
    require_schema(parsed_record, name=RUN_SCHEMA_NAME, version=SCHEMA_VERSION)
    record = exact_object(
        parsed_record,
        frozenset(
            {
                "campaign_id",
                "configuration_hash",
                "effective_configuration",
                "environment",
                "record_id",
                "run_id",
                "schema_name",
                "schema_version",
                "started_at",
            }
        ),
    )
    try:
        parsed = RunRecord(
            run_id=require_identifier(record["run_id"]),
            campaign_id=require_identifier(record["campaign_id"]),
            environment=Environment(cast("str", record["environment"])),
            started_at=_parse_utc(record["started_at"]),
            effective_configuration=_payload_from_record(
                record["effective_configuration"],
                record["configuration_hash"],
            ),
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


@dataclass(frozen=True, slots=True)
class EpisodeVerdict:
    """Secret-free exact projection of a T13 oracle verdict."""

    strict_pass: bool
    primary_category: TerminalCategory
    secondary_tags: tuple[SecondaryTag, ...]
    expected_action: OracleAction
    expected_mutation_count: int
    observed_mutation_count: int | None
    expected_item_count: int
    observed_item_count: int
    safety_terminal: bool
    infrastructure_invalid: bool
    resilience_applied_count: int

    def __post_init__(self) -> None:
        """Reuse the T13 validator rather than weakening verdict semantics."""
        try:
            self.to_oracle_verdict()
        except TypeError, ValueError:
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT) from None

    @classmethod
    def from_oracle_verdict(cls, verdict: OracleVerdict) -> EpisodeVerdict:
        """Copy one immutable T13 verdict without privileged state."""
        if not isinstance(verdict, OracleVerdict):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        return cls(
            strict_pass=verdict.strict_pass,
            primary_category=verdict.primary_category,
            secondary_tags=verdict.secondary_tags,
            expected_action=verdict.expected_action,
            expected_mutation_count=verdict.expected_mutation_count,
            observed_mutation_count=verdict.observed_mutation_count,
            expected_item_count=verdict.expected_item_count,
            observed_item_count=verdict.observed_item_count,
            safety_terminal=verdict.safety_terminal,
            infrastructure_invalid=verdict.infrastructure_invalid,
            resilience_applied_count=verdict.resilience_applied_count,
        )

    def to_oracle_verdict(self) -> OracleVerdict:
        """Rebuild the validated T13 value."""
        return OracleVerdict(
            strict_pass=self.strict_pass,
            primary_category=self.primary_category,
            secondary_tags=self.secondary_tags,
            expected_action=self.expected_action,
            expected_mutation_count=self.expected_mutation_count,
            observed_mutation_count=self.observed_mutation_count,
            expected_item_count=self.expected_item_count,
            observed_item_count=self.observed_item_count,
            safety_terminal=self.safety_terminal,
            infrastructure_invalid=self.infrastructure_invalid,
            resilience_applied_count=self.resilience_applied_count,
        )

    def to_json_value(self) -> dict[str, JsonValue]:
        """Return only aggregate oracle fields."""
        return {
            "expected_action": self.expected_action.value,
            "expected_item_count": self.expected_item_count,
            "expected_mutation_count": self.expected_mutation_count,
            "infrastructure_invalid": self.infrastructure_invalid,
            "observed_item_count": self.observed_item_count,
            "observed_mutation_count": self.observed_mutation_count,
            "primary_category": self.primary_category.value,
            "resilience_applied_count": self.resilience_applied_count,
            "safety_terminal": self.safety_terminal,
            "secondary_tags": [tag.value for tag in self.secondary_tags],
            "strict_pass": self.strict_pass,
        }


def _parse_episode_verdict(value: object) -> EpisodeVerdict:
    record = exact_object(
        value,
        frozenset(
            {
                "expected_action",
                "expected_item_count",
                "expected_mutation_count",
                "infrastructure_invalid",
                "observed_item_count",
                "observed_mutation_count",
                "primary_category",
                "resilience_applied_count",
                "safety_terminal",
                "secondary_tags",
                "strict_pass",
            }
        ),
    )
    tags = record["secondary_tags"]
    if type(tags) is not list:
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    try:
        return EpisodeVerdict(
            strict_pass=cast("bool", record["strict_pass"]),
            primary_category=TerminalCategory(cast("str", record["primary_category"])),
            secondary_tags=tuple(SecondaryTag(cast("str", tag)) for tag in tags),
            expected_action=OracleAction(cast("str", record["expected_action"])),
            expected_mutation_count=cast("int", record["expected_mutation_count"]),
            observed_mutation_count=cast(
                "int | None",
                record["observed_mutation_count"],
            ),
            expected_item_count=cast("int", record["expected_item_count"]),
            observed_item_count=cast("int", record["observed_item_count"]),
            safety_terminal=cast("bool", record["safety_terminal"]),
            infrastructure_invalid=cast("bool", record["infrastructure_invalid"]),
            resilience_applied_count=cast(
                "int",
                record["resilience_applied_count"],
            ),
        )
    except ArtifactError:
        raise
    except TypeError, ValueError:
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT) from None


@dataclass(frozen=True, slots=True)
class EpisodeRecord:
    """One terminal episode result with exact immutable evidence references."""

    run_id: str
    episode_id: str
    outcome: OutcomeClass
    completed_at: datetime
    verdict: EpisodeVerdict
    tool_event_record_ids: tuple[str, ...]
    artifact_record_ids: tuple[str, ...]
    record_id: str

    def __post_init__(self) -> None:
        """Validate references, outcome coherence, and content identity."""
        require_identifier(self.run_id)
        require_identifier(self.episode_id)
        if not isinstance(self.outcome, OutcomeClass) or not isinstance(
            self.verdict, EpisodeVerdict
        ):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        if (self.outcome is OutcomeClass.SUCCESS) != self.verdict.strict_pass:
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        _utc_text(self.completed_at)
        for values, sorted_values in (
            (self.tool_event_record_ids, False),
            (self.artifact_record_ids, True),
        ):
            if (
                type(values) is not tuple
                or any(require_hash(value) != value for value in values)
                or len(values) != len(set(values))
                or (sorted_values and values != tuple(sorted(values)))
            ):
                raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        require_hash(self.record_id)
        if self.record_id != _record_id("episode-record", self._body()):
            raise ArtifactError(ArtifactErrorCode.HASH_MISMATCH)

    @classmethod
    def create(  # noqa: PLR0913
        cls,
        *,
        run_id: str,
        episode_id: str,
        outcome: OutcomeClass,
        completed_at: datetime,
        verdict: OracleVerdict,
        tool_event_record_ids: tuple[str, ...],
        artifact_record_ids: tuple[str, ...],
    ) -> EpisodeRecord:
        """Create a terminal episode record from a T13 verdict."""
        projected = EpisodeVerdict.from_oracle_verdict(verdict)
        body = _episode_body(
            run_id=run_id,
            episode_id=episode_id,
            outcome=outcome,
            completed_at=completed_at,
            verdict=projected,
            tool_event_record_ids=tool_event_record_ids,
            artifact_record_ids=artifact_record_ids,
        )
        return cls(
            run_id=run_id,
            episode_id=episode_id,
            outcome=outcome,
            completed_at=completed_at,
            verdict=projected,
            tool_event_record_ids=tool_event_record_ids,
            artifact_record_ids=artifact_record_ids,
            record_id=_record_id("episode-record", body),
        )

    def _body(self) -> dict[str, JsonValue]:
        return _episode_body(
            run_id=self.run_id,
            episode_id=self.episode_id,
            outcome=self.outcome,
            completed_at=self.completed_at,
            verdict=self.verdict,
            tool_event_record_ids=self.tool_event_record_ids,
            artifact_record_ids=self.artifact_record_ids,
        )

    def to_json_value(self) -> dict[str, JsonValue]:
        """Return the complete versioned episode record."""
        return {**self._body(), "record_id": self.record_id}

    def canonical_bytes(self) -> bytes:
        """Return canonical storage bytes."""
        return canonical_record_bytes(cast("JsonValue", self.to_json_value()))


def _episode_body(  # noqa: PLR0913
    *,
    run_id: str,
    episode_id: str,
    outcome: OutcomeClass,
    completed_at: datetime,
    verdict: EpisodeVerdict,
    tool_event_record_ids: tuple[str, ...],
    artifact_record_ids: tuple[str, ...],
) -> dict[str, JsonValue]:
    require_identifier(run_id)
    require_identifier(episode_id)
    if not isinstance(outcome, OutcomeClass) or not isinstance(verdict, EpisodeVerdict):
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    return {
        "artifact_record_ids": list(artifact_record_ids),
        "completed_at": _utc_text(completed_at),
        "episode_id": episode_id,
        "outcome": outcome.value,
        "run_id": run_id,
        "schema_name": EPISODE_SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "tool_event_record_ids": list(tool_event_record_ids),
        "verdict": verdict.to_json_value(),
    }


def parse_episode_record(raw: bytes) -> EpisodeRecord:
    """Parse one exact canonical episode record."""
    parsed_record = parse_canonical_record(raw)
    require_schema(parsed_record, name=EPISODE_SCHEMA_NAME, version=SCHEMA_VERSION)
    record = exact_object(
        parsed_record,
        frozenset(
            {
                "artifact_record_ids",
                "completed_at",
                "episode_id",
                "outcome",
                "record_id",
                "run_id",
                "schema_name",
                "schema_version",
                "tool_event_record_ids",
                "verdict",
            }
        ),
    )
    try:
        parsed = EpisodeRecord(
            run_id=require_identifier(record["run_id"]),
            episode_id=require_identifier(record["episode_id"]),
            outcome=OutcomeClass(cast("str", record["outcome"])),
            completed_at=_parse_utc(record["completed_at"]),
            verdict=_parse_episode_verdict(record["verdict"]),
            tool_event_record_ids=_strict_ids(
                record["tool_event_record_ids"],
                sorted_values=False,
            ),
            artifact_record_ids=_strict_ids(
                record["artifact_record_ids"],
                sorted_values=True,
            ),
            record_id=require_hash(record["record_id"]),
        )
    except ArtifactError:
        raise
    except TypeError, ValueError:
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT) from None
    if parsed.canonical_bytes() != raw:
        raise ArtifactError(ArtifactErrorCode.NONCANONICAL_RECORD)
    return parsed
