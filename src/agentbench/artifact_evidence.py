"""Versioned tool-event, artifact, checkpoint, summary, and manifest schemas."""

from __future__ import annotations

import re
import struct
import zlib
from dataclasses import dataclass
from datetime import UTC, datetime
from threading import Lock
from typing import TYPE_CHECKING, cast

from agentbench.artifact_contract import (
    ARTIFACT_SCHEMA_NAME,
    CHECKPOINT_SCHEMA_NAME,
    SCHEMA_VERSION,
    TOOL_EVENT_SCHEMA_NAME,
)
from agentbench.artifact_core import (
    MAX_ARTIFACT_BLOB_BYTES,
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
    require_media_type,
    require_schema,
    sha256_bytes,
)
from agentbench.artifact_privacy import ArtifactKind, OutcomeClass
from agentbench.browser_contract import (
    BrowserAction,
    BrowserEffectKind,
    BrowserEventKind,
    BrowserToolEvent,
    ScreenshotResult,
)

if TYPE_CHECKING:
    from agentbench.input_contract import JsonValue


_STATUS_PATTERN = re.compile(r"[a-z0-9][a-z0-9._-]{0,126}")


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


def _record_id(domain: str, body: dict[str, JsonValue]) -> str:
    return content_id(domain, cast("JsonValue", body))


def _strict_hash_tuple(
    value: object,
    *,
    sorted_values: bool,
) -> tuple[str, ...]:
    if type(value) not in (list, tuple):
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    values = tuple(
        require_hash(item) for item in cast("list[object] | tuple[object, ...]", value)
    )
    if len(values) != len(set(values)) or (
        sorted_values and values != tuple(sorted(values))
    ):
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    return values


@dataclass(frozen=True, slots=True)
class ToolEventRecord:
    """One normalized T08 browser event bound to a run and episode."""

    run_id: str
    episode_id: str
    occurred_at: datetime
    event: BrowserToolEvent
    record_id: str

    def __post_init__(self) -> None:
        """Validate the safe event type and content identity."""
        require_identifier(self.run_id)
        require_identifier(self.episode_id)
        _utc_text(self.occurred_at)
        if not isinstance(self.event, BrowserToolEvent):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        require_hash(self.record_id)
        if self.record_id != _record_id("tool-event-record", self._body()):
            raise ArtifactError(ArtifactErrorCode.HASH_MISMATCH)

    @classmethod
    def create(
        cls,
        *,
        run_id: str,
        episode_id: str,
        occurred_at: datetime,
        event: BrowserToolEvent,
    ) -> ToolEventRecord:
        """Create a record from the existing secret-free browser event type."""
        body = _tool_event_body(
            run_id=run_id,
            episode_id=episode_id,
            occurred_at=occurred_at,
            event=event,
        )
        return cls(
            run_id=run_id,
            episode_id=episode_id,
            occurred_at=occurred_at,
            event=event,
            record_id=_record_id("tool-event-record", body),
        )

    def _body(self) -> dict[str, JsonValue]:
        return _tool_event_body(
            run_id=self.run_id,
            episode_id=self.episode_id,
            occurred_at=self.occurred_at,
            event=self.event,
        )

    def to_json_value(self) -> dict[str, JsonValue]:
        """Return the complete versioned event record."""
        return {**self._body(), "record_id": self.record_id}

    def canonical_bytes(self) -> bytes:
        """Return canonical storage bytes."""
        return canonical_record_bytes(cast("JsonValue", self.to_json_value()))


def _tool_event_body(
    *,
    run_id: str,
    episode_id: str,
    occurred_at: datetime,
    event: BrowserToolEvent,
) -> dict[str, JsonValue]:
    require_identifier(run_id)
    require_identifier(episode_id)
    if not isinstance(event, BrowserToolEvent):
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    return {
        "episode_id": episode_id,
        "event": cast("JsonValue", event.to_safe_dict()),
        "occurred_at": _utc_text(occurred_at),
        "run_id": run_id,
        "schema_name": TOOL_EVENT_SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
    }


def _parse_browser_event(value: object) -> BrowserToolEvent:
    record = exact_object(
        value,
        frozenset(
            {
                "action",
                "action_signature",
                "detail_code",
                "effects",
                "kind",
                "sequence",
            }
        ),
    )
    effects = record["effects"]
    if type(effects) is not list:
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    try:
        return BrowserToolEvent(
            sequence=cast("int", record["sequence"]),
            kind=BrowserEventKind(cast("str", record["kind"])),
            action=BrowserAction(cast("str", record["action"])),
            action_signature=cast("str", record["action_signature"]),
            detail_code=cast("str", record["detail_code"]),
            effects=tuple(BrowserEffectKind(cast("str", effect)) for effect in effects),
        )
    except ArtifactError:
        raise
    except TypeError, ValueError:
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT) from None


def parse_tool_event_record(raw: bytes) -> ToolEventRecord:
    """Parse one exact canonical browser event record."""
    parsed_record = parse_canonical_record(raw)
    require_schema(parsed_record, name=TOOL_EVENT_SCHEMA_NAME, version=SCHEMA_VERSION)
    record = exact_object(
        parsed_record,
        frozenset(
            {
                "episode_id",
                "event",
                "occurred_at",
                "record_id",
                "run_id",
                "schema_name",
                "schema_version",
            }
        ),
    )
    parsed = ToolEventRecord(
        run_id=require_identifier(record["run_id"]),
        episode_id=require_identifier(record["episode_id"]),
        occurred_at=_parse_utc(record["occurred_at"]),
        event=_parse_browser_event(record["event"]),
        record_id=require_hash(record["record_id"]),
    )
    if parsed.canonical_bytes() != raw:
        raise ArtifactError(ArtifactErrorCode.NONCANONICAL_RECORD)
    return parsed


_TRUSTED_SCREENSHOT_MARKER = object()
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_MAX_SCREENSHOT_BYTES = MAX_ARTIFACT_BLOB_BYTES
_MAX_SCREENSHOT_DIMENSION = 16_384
_MAX_SCREENSHOT_PIXELS = 16_777_216
_PNG_CHUNK_OVERHEAD = 12
_PNG_IHDR_SIZE = 13
_PNG_DEPTH = 8
_PNG_RGB = 2
_PNG_MAX_FILTER = 4


def validate_screenshot_png(  # noqa: C901, PLR0912, PLR0915
    content: bytes, *, width: int, height: int
) -> None:
    """Validate a bounded metadata-free RGB/RGBA PNG and its exact dimensions."""
    if (
        not isinstance(content, bytes)
        or not content.startswith(_PNG_SIGNATURE)
        or len(content) > _MAX_SCREENSHOT_BYTES
        or type(width) is not int
        or type(height) is not int
        or not 0 < width <= _MAX_SCREENSHOT_DIMENSION
        or not 0 < height <= _MAX_SCREENSHOT_DIMENSION
        or width * height > _MAX_SCREENSHOT_PIXELS
    ):
        raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
    offset = len(_PNG_SIGNATURE)
    chunk_index = 0
    saw_ihdr = False
    saw_idat = False
    ended_idat = False
    saw_iend = False
    compressed = bytearray()
    channels = 0
    while offset < len(content):
        if len(content) - offset < _PNG_CHUNK_OVERHEAD:
            raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
        length = int.from_bytes(content[offset : offset + 4], "big")
        chunk_type = content[offset + 4 : offset + 8]
        chunk_end = offset + 12 + length
        if chunk_end > len(content):
            raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
        data = content[offset + 8 : offset + 8 + length]
        expected_crc = int.from_bytes(content[offset + 8 + length : chunk_end], "big")
        if zlib.crc32(chunk_type + data) & 0xFFFFFFFF != expected_crc:
            raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
        if chunk_type == b"IHDR":
            if chunk_index != 0 or saw_ihdr or length != _PNG_IHDR_SIZE:
                raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
            (
                png_width,
                png_height,
                depth,
                color,
                compression,
                filter_method,
                interlace,
            ) = struct.unpack(">IIBBBBB", data)
            if (
                png_width != width
                or png_height != height
                or depth != _PNG_DEPTH
                or color not in {2, 6}
                or compression != 0
                or filter_method != 0
                or interlace != 0
            ):
                raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
            channels = 3 if color == _PNG_RGB else 4
            saw_ihdr = True
        elif chunk_type == b"IDAT":
            if not saw_ihdr or ended_idat or saw_iend or length == 0:
                raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
            saw_idat = True
            compressed.extend(data)
        elif chunk_type == b"IEND":
            if not saw_idat or saw_iend or length != 0:
                raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
            saw_iend = True
            offset = chunk_end
            if offset != len(content):
                raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
            break
        else:
            raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
        if saw_idat and chunk_type != b"IDAT":
            ended_idat = True
        offset = chunk_end
        chunk_index += 1
    if not saw_iend:
        raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
    expected_size = (width * channels + 1) * height
    try:
        decompressor = zlib.decompressobj()
        pixels = decompressor.decompress(bytes(compressed), expected_size + 1)
        if len(pixels) > expected_size or decompressor.unconsumed_tail:
            raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
        pixels += decompressor.flush(expected_size + 1 - len(pixels))
    except zlib.error:
        raise ArtifactError(ArtifactErrorCode.POLICY_DENIED) from None
    if (
        len(pixels) != expected_size
        or not decompressor.eof
        or decompressor.unused_data
        or decompressor.unconsumed_tail
        or any(
            pixels[row * (width * channels + 1)] > _PNG_MAX_FILTER
            for row in range(height)
        )
    ):
        raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)


class TrustedScreenshotAttachment:
    """Value-free capability binding one source-owned redacted PNG to an episode."""

    __slots__ = (
        "_attachment_id",
        "_episode_id",
        "_profile",
        "_proof",
        "_run_id",
    )

    _attachment_id: str
    _episode_id: str
    _profile: SanitizationProfile
    _proof: PreRedactedScreenshotProof
    _run_id: str

    def __init__(self, *args: object, **kwargs: object) -> None:
        """Reject public construction; controller sources use the private factory."""
        del args, kwargs
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)

    @classmethod
    def _from_controller(
        cls,
        *,
        run_id: str,
        episode_id: str,
        result: ScreenshotResult,
        content: bytes,
        profile: SanitizationProfile,
        _marker: object,
    ) -> TrustedScreenshotAttachment:
        if (
            _marker is not _TRUSTED_SCREENSHOT_MARKER
            or not isinstance(result, ScreenshotResult)
            or not isinstance(profile, SanitizationProfile)
        ):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        checked_run = require_identifier(run_id)
        checked_episode = require_identifier(episode_id)
        validate_screenshot_png(content, width=result.width, height=result.height)
        attachment = object.__new__(cls)
        proof = PreRedactedScreenshotProof._from_controller(  # noqa: SLF001
            result,
            content_sha256=sha256_bytes(content),
            size_bytes=len(content),
            profile=profile,
        )
        object.__setattr__(attachment, "_run_id", checked_run)
        object.__setattr__(attachment, "_episode_id", checked_episode)
        object.__setattr__(attachment, "_profile", profile)
        object.__setattr__(attachment, "_proof", proof)
        object.__setattr__(
            attachment,
            "_attachment_id",
            content_id(
                "trusted-screenshot-attachment",
                cast(
                    "JsonValue",
                    {
                        "episode_id": checked_episode,
                        "proof": proof.to_json_value(),
                        "run_id": checked_run,
                    },
                ),
            ),
        )
        return attachment

    def __setattr__(self, name: str, value: object) -> None:
        """Keep a claimed capability immutable even through private attributes."""
        del name, value
        raise ArtifactError(ArtifactErrorCode.IMMUTABLE_CONFLICT)

    @property
    def attachment_id(self) -> str:
        """Return a value-free identity for source replay accounting."""
        return self._attachment_id

    @property
    def profile(self) -> SanitizationProfile:
        """Return the source-fixed redaction profile."""
        return self._profile

    def _matches(self, record: ArtifactRecord) -> bool:
        return (
            isinstance(record, ArtifactRecord)
            and self._run_id == record.run_id
            and self._episode_id == record.episode_id
            and self._proof.artifact_id == record.artifact_id
            and self._proof.content_sha256 == record.content_sha256
            and self._proof.size_bytes == record.size_bytes
            and record.screenshot_reference is not None
            and self._proof.to_json_value()
            == record.screenshot_reference.to_json_value()
        )

    def _proof_value(self) -> PreRedactedScreenshotProof:
        return self._proof


_SCREENSHOT_PROOF_MARKER = object()


class PreRedactedScreenshotProof:
    """Safe controller projection binding screenshot metadata and exact content."""

    __slots__ = (
        "_artifact_id",
        "_content_sha256",
        "_height",
        "_profile",
        "_size_bytes",
        "_url_sha256",
        "_width",
    )

    _artifact_id: str
    _content_sha256: str
    _height: int
    _profile: SanitizationProfile
    _size_bytes: int
    _url_sha256: str
    _width: int

    def __init__(  # noqa: PLR0913  # noqa: PLR0913
        self,
        *,
        artifact_id: str,
        url_sha256: str,
        width: int,
        height: int,
        content_sha256: str,
        size_bytes: int,
        profile: SanitizationProfile,
        _marker: object,
    ) -> None:
        """Validate the internal proof projection constructor."""
        if _marker is not _SCREENSHOT_PROOF_MARKER:
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        object.__setattr__(self, "_artifact_id", require_identifier(artifact_id))
        object.__setattr__(self, "_url_sha256", require_hash(url_sha256))
        object.__setattr__(self, "_content_sha256", require_hash(content_sha256))
        if (
            type(width) is not int
            or type(height) is not int
            or not 0 < width <= _MAX_SCREENSHOT_DIMENSION
            or not 0 < height <= _MAX_SCREENSHOT_DIMENSION
            or width * height > _MAX_SCREENSHOT_PIXELS
            or type(size_bytes) is not int
            or not 0 < size_bytes <= _MAX_SCREENSHOT_BYTES
            or not isinstance(profile, SanitizationProfile)
        ):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        object.__setattr__(self, "_width", width)
        object.__setattr__(self, "_height", height)
        object.__setattr__(self, "_size_bytes", size_bytes)
        object.__setattr__(self, "_profile", profile)

    def __setattr__(self, name: str, value: object) -> None:
        """Keep parsed and controller-created proofs immutable."""
        del name, value
        raise ArtifactError(ArtifactErrorCode.IMMUTABLE_CONFLICT)

    @property
    def artifact_id(self) -> str:
        """Return the controller-managed screenshot artifact ID."""
        return self._artifact_id

    @property
    def width(self) -> int:
        """Return the controller-attested image width."""
        return self._width

    @property
    def height(self) -> int:
        """Return the controller-attested image height."""
        return self._height

    @property
    def content_sha256(self) -> str:
        """Return the exact PNG content hash bound by the controller."""
        return self._content_sha256

    @property
    def size_bytes(self) -> int:
        """Return the exact PNG size bound by the controller."""
        return self._size_bytes

    @property
    def profile(self) -> SanitizationProfile:
        """Return the controller-attested screenshot redaction profile."""
        return self._profile

    def to_json_value(self) -> dict[str, JsonValue]:
        """Return the immutable screenshot proof without raw URL or pixels."""
        return {
            "artifact_id": self._artifact_id,
            "content_sha256": self._content_sha256,
            "height": self._height,
            "redaction_profile": self._profile.value,
            "size_bytes": self._size_bytes,
            "url_sha256": self._url_sha256,
            "width": self._width,
        }

    @classmethod
    def _from_controller(
        cls,
        result: ScreenshotResult,
        *,
        content_sha256: str,
        size_bytes: int,
        profile: SanitizationProfile,
    ) -> PreRedactedScreenshotProof:
        if not isinstance(result, ScreenshotResult):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        return cls(
            artifact_id=result.artifact_id,
            url_sha256=content_id(
                "screenshot-url",
                cast("JsonValue", {"url": result.url}),
            ),
            width=result.width,
            height=result.height,
            content_sha256=content_sha256,
            size_bytes=size_bytes,
            profile=profile,
            _marker=_SCREENSHOT_PROOF_MARKER,
        )

    @classmethod
    def _from_record(cls, value: object) -> PreRedactedScreenshotProof:
        record = exact_object(
            value,
            frozenset(
                {
                    "artifact_id",
                    "content_sha256",
                    "height",
                    "redaction_profile",
                    "size_bytes",
                    "url_sha256",
                    "width",
                }
            ),
        )
        try:
            return cls(
                artifact_id=cast("str", record["artifact_id"]),
                url_sha256=cast("str", record["url_sha256"]),
                width=cast("int", record["width"]),
                height=cast("int", record["height"]),
                content_sha256=cast("str", record["content_sha256"]),
                size_bytes=cast("int", record["size_bytes"]),
                profile=SanitizationProfile(cast("str", record["redaction_profile"])),
                _marker=_SCREENSHOT_PROOF_MARKER,
            )
        except ArtifactError:
            raise
        except TypeError, ValueError:
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT) from None


@dataclass(frozen=True, slots=True)
class ArtifactRecord:
    """Metadata for one controller-managed immutable artifact."""

    run_id: str
    episode_id: str
    artifact_id: str
    artifact_kind: ArtifactKind
    terminal_outcome: OutcomeClass
    media_type: str
    content_sha256: str
    size_bytes: int
    metadata: SanitizedPayload
    screenshot_reference: PreRedactedScreenshotProof | None
    record_id: str

    def __post_init__(self) -> None:
        """Require safe metadata and an existing proof for screenshots."""
        require_identifier(self.run_id)
        require_identifier(self.episode_id)
        require_identifier(self.artifact_id)
        if self.artifact_kind not in {
            ArtifactKind.ARTIFACT,
            ArtifactKind.SCREENSHOT,
        }:
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        if not isinstance(self.terminal_outcome, OutcomeClass):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        media_type = require_media_type(self.media_type)
        require_hash(self.content_sha256)
        if (
            type(self.size_bytes) is not int
            or not 0 <= self.size_bytes <= MAX_ARTIFACT_BLOB_BYTES
        ):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        if not isinstance(self.metadata, SanitizedPayload):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        if self.artifact_kind is ArtifactKind.SCREENSHOT:
            if (
                media_type != "image/png"
                or not isinstance(self.screenshot_reference, PreRedactedScreenshotProof)
                or self.screenshot_reference.artifact_id != self.artifact_id
                or self.screenshot_reference.content_sha256 != self.content_sha256
                or self.screenshot_reference.size_bytes != self.size_bytes
            ):
                raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        elif media_type != "application/json" or self.screenshot_reference is not None:
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        require_hash(self.record_id)
        if self.record_id != _record_id("artifact-record", self._body()):
            raise ArtifactError(ArtifactErrorCode.HASH_MISMATCH)

    @classmethod
    def create(  # noqa: PLR0913
        cls,
        *,
        run_id: str,
        episode_id: str,
        artifact_id: str,
        terminal_outcome: OutcomeClass,
        media_type: str,
        content_sha256: str,
        size_bytes: int,
        metadata: SanitizedPayload,
    ) -> ArtifactRecord:
        """Create non-screenshot metadata without accepting raw artifact bytes."""
        return cls._create(
            run_id=run_id,
            episode_id=episode_id,
            artifact_id=artifact_id,
            artifact_kind=ArtifactKind.ARTIFACT,
            terminal_outcome=terminal_outcome,
            media_type=media_type,
            content_sha256=content_sha256,
            size_bytes=size_bytes,
            metadata=metadata,
            screenshot_reference=None,
        )

    @classmethod
    def from_screenshot(
        cls,
        *,
        attachment: TrustedScreenshotAttachment,
        terminal_outcome: OutcomeClass,
        metadata: SanitizedPayload,
    ) -> ArtifactRecord:
        """Create metadata only from a live controller-owned screenshot claim."""
        if not isinstance(attachment, TrustedScreenshotAttachment):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        proof = attachment._proof_value()  # noqa: SLF001
        return cls._create(
            run_id=attachment._run_id,  # noqa: SLF001
            episode_id=attachment._episode_id,  # noqa: SLF001
            artifact_id=proof.artifact_id,
            artifact_kind=ArtifactKind.SCREENSHOT,
            terminal_outcome=terminal_outcome,
            media_type="image/png",
            content_sha256=proof.content_sha256,
            size_bytes=proof.size_bytes,
            metadata=metadata,
            screenshot_reference=proof,
        )

    @classmethod
    def _create(  # noqa: PLR0913
        cls,
        *,
        run_id: str,
        episode_id: str,
        artifact_id: str,
        artifact_kind: ArtifactKind,
        terminal_outcome: OutcomeClass,
        media_type: str,
        content_sha256: str,
        size_bytes: int,
        metadata: SanitizedPayload,
        screenshot_reference: PreRedactedScreenshotProof | None,
    ) -> ArtifactRecord:
        body = _artifact_body(
            run_id=run_id,
            episode_id=episode_id,
            artifact_id=artifact_id,
            artifact_kind=artifact_kind,
            terminal_outcome=terminal_outcome,
            media_type=media_type,
            content_sha256=content_sha256,
            size_bytes=size_bytes,
            metadata=metadata,
            screenshot_reference=screenshot_reference,
        )
        return cls(
            run_id=run_id,
            episode_id=episode_id,
            artifact_id=artifact_id,
            artifact_kind=artifact_kind,
            terminal_outcome=terminal_outcome,
            media_type=media_type,
            content_sha256=content_sha256,
            size_bytes=size_bytes,
            metadata=metadata,
            screenshot_reference=screenshot_reference,
            record_id=_record_id("artifact-record", body),
        )

    def _body(self) -> dict[str, JsonValue]:
        return _artifact_body(
            run_id=self.run_id,
            episode_id=self.episode_id,
            artifact_id=self.artifact_id,
            artifact_kind=self.artifact_kind,
            terminal_outcome=self.terminal_outcome,
            media_type=self.media_type,
            content_sha256=self.content_sha256,
            size_bytes=self.size_bytes,
            metadata=self.metadata,
            screenshot_reference=self.screenshot_reference,
        )

    def to_json_value(self) -> dict[str, JsonValue]:
        """Return the complete versioned artifact metadata record."""
        return {**self._body(), "record_id": self.record_id}

    def canonical_bytes(self) -> bytes:
        """Return canonical storage bytes."""
        return canonical_record_bytes(cast("JsonValue", self.to_json_value()))


_SCREENSHOT_SOURCE_MARKER = object()


class ControllerScreenshotSource:
    """Fixed-profile issuer that owns screenshot bytes until durable acknowledgement."""

    __slots__ = (
        "_acknowledged",
        "_claims",
        "_closed",
        "_content",
        "_lock",
        "_profile",
        "_retired_artifacts",
        "_scope",
    )

    _acknowledged: set[str]
    _claims: dict[str, TrustedScreenshotAttachment]
    _closed: bool
    _content: dict[str, bytes]
    _lock: Lock
    _profile: SanitizationProfile
    _retired_artifacts: set[str]
    _scope: tuple[str, str] | None

    def __init__(self, *args: object, **kwargs: object) -> None:
        """Reject public construction; the controller boundary uses the factory."""
        del args, kwargs
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)

    @classmethod
    def _create(
        cls,
        *,
        profile: SanitizationProfile,
        _marker: object,
    ) -> ControllerScreenshotSource:
        if _marker is not _SCREENSHOT_SOURCE_MARKER or not isinstance(
            profile, SanitizationProfile
        ):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        source = object.__new__(cls)
        object.__setattr__(source, "_claims", {})
        object.__setattr__(source, "_content", {})
        object.__setattr__(source, "_acknowledged", set())
        object.__setattr__(source, "_retired_artifacts", set())
        object.__setattr__(source, "_closed", False)
        object.__setattr__(source, "_lock", Lock())
        object.__setattr__(source, "_profile", profile)
        object.__setattr__(source, "_scope", None)
        return source

    def __setattr__(self, name: str, value: object) -> None:
        """Protect the fixed profile and capability identity from reassignment."""
        del name, value
        raise ArtifactError(ArtifactErrorCode.IMMUTABLE_CONFLICT)

    @property
    def profile(self) -> SanitizationProfile:
        """Return the immutable profile fixed at the controller injection boundary."""
        return self._profile

    def claim(
        self,
        result: ScreenshotResult,
        *,
        run_id: str,
        episode_id: str,
        content: bytes,
    ) -> TrustedScreenshotAttachment:
        """Issue or idempotently return the exact claim for one controller ID."""
        candidate = TrustedScreenshotAttachment._from_controller(  # noqa: SLF001
            run_id=run_id,
            episode_id=episode_id,
            result=result,
            content=content,
            profile=self._profile,
            _marker=_TRUSTED_SCREENSHOT_MARKER,
        )
        checked_content = bytes(content)
        with self._lock:
            if self._closed:
                raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
            scope = (require_identifier(run_id), require_identifier(episode_id))
            if self._scope is None:
                object.__setattr__(self, "_scope", scope)
            elif self._scope != scope:
                raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
            if result.artifact_id in self._retired_artifacts:
                raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
            existing = self._claims.get(result.artifact_id)
            if existing is None:
                self._claims[result.artifact_id] = candidate
                self._content[candidate.attachment_id] = checked_content
                return candidate
            if existing.attachment_id != candidate.attachment_id:
                raise ArtifactError(ArtifactErrorCode.IMMUTABLE_CONFLICT)
            return existing

    def _content_for(
        self,
        attachment: TrustedScreenshotAttachment,
        *,
        run_id: str,
        episode_id: str,
    ) -> bytes:
        """Return source-owned bytes only for one live exact capability."""
        if not isinstance(attachment, TrustedScreenshotAttachment):
            raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
        with self._lock:
            if self._closed or attachment.attachment_id in self._acknowledged:
                raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
            existing = self._claims.get(attachment._proof.artifact_id)  # noqa: SLF001
            content = self._content.get(attachment.attachment_id)
            if (
                existing is not attachment
                or content is None
                or attachment._run_id != run_id  # noqa: SLF001
                or attachment._episode_id != episode_id  # noqa: SLF001
            ):
                raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
        proof = attachment._proof  # noqa: SLF001
        validate_screenshot_png(content, width=proof.width, height=proof.height)
        if (
            sha256_bytes(content) != proof.content_sha256
            or len(content) != proof.size_bytes
        ):
            raise ArtifactError(ArtifactErrorCode.HASH_MISMATCH)
        return content

    def validate_claim(
        self,
        attachment: TrustedScreenshotAttachment,
        *,
        run_id: str,
        episode_id: str,
    ) -> None:
        """Accept exact live retries and reject swapped, foreign, or retired claims."""
        self._content_for(
            attachment,
            run_id=run_id,
            episode_id=episode_id,
        )

    def validate_persisted(self, record: ArtifactRecord) -> None:
        """Authorize a manifest write from the live claim that created its proof."""
        if not isinstance(record, ArtifactRecord):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        with self._lock:
            if self._closed:
                raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
            existing = self._claims.get(record.artifact_id)
            if (
                existing is None
                or existing.attachment_id in self._acknowledged
                or not existing._matches(record)  # noqa: SLF001
            ):
                raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)

    def acknowledge(self, attachment: TrustedScreenshotAttachment) -> None:
        """Purge pixels and retire the claim after a verified manifest commit."""
        if not isinstance(attachment, TrustedScreenshotAttachment):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        with self._lock:
            if attachment.attachment_id in self._acknowledged:
                return
            if self._closed:
                raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
            artifact_id = attachment._proof.artifact_id  # noqa: SLF001
            existing = self._claims.get(artifact_id)
            if existing is not attachment:
                raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
            self._claims.pop(artifact_id)
            self._content.pop(attachment.attachment_id, None)
            self._acknowledged.add(attachment.attachment_id)
            self._retired_artifacts.add(artifact_id)

    def close(self) -> None:
        """Fail closed and purge every unacknowledged screenshot byte buffer."""
        with self._lock:
            self._content.clear()
            self._claims.clear()
            object.__setattr__(self, "_closed", True)


def _create_controller_screenshot_source(
    *, profile: SanitizationProfile
) -> ControllerScreenshotSource:
    """Create a source only for the environment-bound ArtifactStore."""
    return ControllerScreenshotSource._create(  # noqa: SLF001
        profile=profile,
        _marker=_SCREENSHOT_SOURCE_MARKER,
    )


def _screenshot_json(
    screenshot: PreRedactedScreenshotProof | None,
) -> dict[str, JsonValue] | None:
    if screenshot is None:
        return None
    if not isinstance(screenshot, PreRedactedScreenshotProof):
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    return screenshot.to_json_value()


def _artifact_body(  # noqa: PLR0913
    *,
    run_id: str,
    episode_id: str,
    artifact_id: str,
    artifact_kind: ArtifactKind,
    terminal_outcome: OutcomeClass,
    media_type: str,
    content_sha256: str,
    size_bytes: int,
    metadata: SanitizedPayload,
    screenshot_reference: PreRedactedScreenshotProof | None,
) -> dict[str, JsonValue]:
    require_identifier(run_id)
    require_identifier(episode_id)
    require_identifier(artifact_id)
    if not isinstance(artifact_kind, ArtifactKind) or not isinstance(
        terminal_outcome, OutcomeClass
    ):
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    if type(size_bytes) is not int or size_bytes < 0:
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    return {
        "artifact_id": artifact_id,
        "artifact_kind": artifact_kind.value,
        "content_sha256": require_hash(content_sha256),
        "episode_id": episode_id,
        "media_type": require_media_type(media_type),
        "metadata": _payload_json(metadata),
        "metadata_sha256": metadata.sha256,
        "run_id": run_id,
        "schema_name": ARTIFACT_SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "screenshot_reference": _screenshot_json(screenshot_reference),
        "size_bytes": size_bytes,
        "terminal_outcome": terminal_outcome.value,
    }


def _parse_screenshot(value: object) -> PreRedactedScreenshotProof | None:
    if value is None:
        return None
    return PreRedactedScreenshotProof._from_record(value)  # noqa: SLF001


def parse_artifact_metadata_record(raw: bytes) -> ArtifactRecord:
    """Parse one exact canonical artifact metadata record."""
    parsed_record = parse_canonical_record(raw)
    require_schema(parsed_record, name=ARTIFACT_SCHEMA_NAME, version=SCHEMA_VERSION)
    record = exact_object(
        parsed_record,
        frozenset(
            {
                "artifact_id",
                "artifact_kind",
                "terminal_outcome",
                "content_sha256",
                "episode_id",
                "media_type",
                "metadata",
                "metadata_sha256",
                "record_id",
                "run_id",
                "schema_name",
                "schema_version",
                "screenshot_reference",
                "size_bytes",
            }
        ),
    )
    try:
        parsed = ArtifactRecord(
            run_id=require_identifier(record["run_id"]),
            episode_id=require_identifier(record["episode_id"]),
            artifact_id=require_identifier(record["artifact_id"]),
            artifact_kind=ArtifactKind(cast("str", record["artifact_kind"])),
            terminal_outcome=OutcomeClass(cast("str", record["terminal_outcome"])),
            media_type=require_media_type(record["media_type"]),
            content_sha256=require_hash(record["content_sha256"]),
            size_bytes=cast("int", record["size_bytes"]),
            metadata=_payload_from_record(
                record["metadata"],
                record["metadata_sha256"],
            ),
            screenshot_reference=_parse_screenshot(record["screenshot_reference"]),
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
class CheckpointRecord:
    """Append-only resumable run checkpoint."""

    run_id: str
    sequence: int
    previous_checkpoint_id: str | None
    completed_episode_record_ids: tuple[str, ...]
    first_failure_episode_record_id: str | None
    status: str
    state: SanitizedPayload
    created_at: datetime
    record_id: str

    def __post_init__(self) -> None:  # noqa: C901
        """Validate the checkpoint chain and immutable state."""
        require_identifier(self.run_id)
        if type(self.sequence) is not int or self.sequence <= 0:
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        if (self.sequence == 1) != (self.previous_checkpoint_id is None):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        if self.previous_checkpoint_id is not None:
            require_hash(self.previous_checkpoint_id)
        if (
            type(self.completed_episode_record_ids) is not tuple
            or self.completed_episode_record_ids
            != tuple(sorted(self.completed_episode_record_ids))
            or len(self.completed_episode_record_ids)
            != len(set(self.completed_episode_record_ids))
        ):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        for episode_record_id in self.completed_episode_record_ids:
            require_hash(episode_record_id)
        if self.first_failure_episode_record_id is not None:
            require_hash(self.first_failure_episode_record_id)
            if (
                self.first_failure_episode_record_id
                not in self.completed_episode_record_ids
            ):
                raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        if (
            not isinstance(self.status, str)
            or _STATUS_PATTERN.fullmatch(self.status) is None
        ):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        if not isinstance(self.state, SanitizedPayload):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        _utc_text(self.created_at)
        require_hash(self.record_id)
        if self.record_id != _record_id("checkpoint-record", self._body()):
            raise ArtifactError(ArtifactErrorCode.HASH_MISMATCH)

    @classmethod
    def create(  # noqa: PLR0913
        cls,
        *,
        run_id: str,
        sequence: int,
        previous_checkpoint_id: str | None,
        completed_episode_record_ids: tuple[str, ...],
        first_failure_episode_record_id: str | None,
        status: str,
        state: SanitizedPayload,
        created_at: datetime,
    ) -> CheckpointRecord:
        """Create a content-addressed checkpoint."""
        body = _checkpoint_body(
            run_id=run_id,
            sequence=sequence,
            previous_checkpoint_id=previous_checkpoint_id,
            completed_episode_record_ids=completed_episode_record_ids,
            first_failure_episode_record_id=first_failure_episode_record_id,
            status=status,
            state=state,
            created_at=created_at,
        )
        return cls(
            run_id=run_id,
            sequence=sequence,
            previous_checkpoint_id=previous_checkpoint_id,
            completed_episode_record_ids=completed_episode_record_ids,
            first_failure_episode_record_id=first_failure_episode_record_id,
            status=status,
            state=state,
            created_at=created_at,
            record_id=_record_id("checkpoint-record", body),
        )

    def _body(self) -> dict[str, JsonValue]:
        return _checkpoint_body(
            run_id=self.run_id,
            sequence=self.sequence,
            previous_checkpoint_id=self.previous_checkpoint_id,
            completed_episode_record_ids=self.completed_episode_record_ids,
            first_failure_episode_record_id=self.first_failure_episode_record_id,
            status=self.status,
            state=self.state,
            created_at=self.created_at,
        )

    def to_json_value(self) -> dict[str, JsonValue]:
        """Return the complete versioned checkpoint."""
        return {**self._body(), "record_id": self.record_id}

    def canonical_bytes(self) -> bytes:
        """Return canonical storage bytes."""
        return canonical_record_bytes(cast("JsonValue", self.to_json_value()))


def _checkpoint_body(  # noqa: PLR0913
    *,
    run_id: str,
    sequence: int,
    previous_checkpoint_id: str | None,
    completed_episode_record_ids: tuple[str, ...],
    first_failure_episode_record_id: str | None,
    status: str,
    state: SanitizedPayload,
    created_at: datetime,
) -> dict[str, JsonValue]:
    require_identifier(run_id)
    return {
        "completed_episode_record_ids": list(completed_episode_record_ids),
        "created_at": _utc_text(created_at),
        "first_failure_episode_record_id": first_failure_episode_record_id,
        "previous_checkpoint_id": previous_checkpoint_id,
        "run_id": run_id,
        "schema_name": CHECKPOINT_SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "sequence": sequence,
        "state": _payload_json(state),
        "state_sha256": state.sha256,
        "status": status,
    }


def parse_checkpoint_record(raw: bytes) -> CheckpointRecord:
    """Parse one exact canonical checkpoint."""
    parsed_record = parse_canonical_record(raw)
    require_schema(parsed_record, name=CHECKPOINT_SCHEMA_NAME, version=SCHEMA_VERSION)
    record = exact_object(
        parsed_record,
        frozenset(
            {
                "completed_episode_record_ids",
                "created_at",
                "first_failure_episode_record_id",
                "previous_checkpoint_id",
                "record_id",
                "run_id",
                "schema_name",
                "schema_version",
                "sequence",
                "state",
                "state_sha256",
                "status",
            }
        ),
    )
    first_failure = record["first_failure_episode_record_id"]
    previous = record["previous_checkpoint_id"]
    parsed = CheckpointRecord(
        run_id=require_identifier(record["run_id"]),
        sequence=cast("int", record["sequence"]),
        previous_checkpoint_id=(None if previous is None else require_hash(previous)),
        completed_episode_record_ids=_strict_hash_tuple(
            record["completed_episode_record_ids"],
            sorted_values=True,
        ),
        first_failure_episode_record_id=(
            None if first_failure is None else require_hash(first_failure)
        ),
        status=cast("str", record["status"]),
        state=_payload_from_record(record["state"], record["state_sha256"]),
        created_at=_parse_utc(record["created_at"]),
        record_id=require_hash(record["record_id"]),
    )
    if parsed.canonical_bytes() != raw:
        raise ArtifactError(ArtifactErrorCode.NONCANONICAL_RECORD)
    return parsed
