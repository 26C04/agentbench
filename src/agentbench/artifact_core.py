"""Strict, non-reflecting primitives for versioned T15 artifacts."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from agentbench.input_contract import JsonValue


MAX_ARTIFACT_RECORD_BYTES = 8 * 1024 * 1024
MAX_ARTIFACT_BLOB_BYTES = 64 * 1024 * 1024
MAX_JSON_DEPTH = 64
CONTENT_HASH_PATTERN = re.compile(r"[0-9a-f]{64}")
IDENTIFIER_PATTERN = re.compile(r"[a-z0-9][a-z0-9._:-]{0,255}")
MEDIA_TYPE_PATTERN = re.compile(
    r"[a-z0-9][a-z0-9!#$&^_.+-]*/[a-z0-9][a-z0-9!#$&^_.+-]*"
)


class SanitizationProfile(StrEnum):
    """Typed proof of the structural sanitization applied to a payload."""

    CREDENTIAL_SAFE = "credential_safe"
    BUSINESS_REDACTED = "business_redacted"


class ArtifactErrorCode(StrEnum):
    """Stable artifact-contract, privacy, and storage failures."""

    INVALID_CONTRACT = "artifact.invalid_contract"
    UNKNOWN_SCHEMA_VERSION = "artifact.unknown_schema_version"
    NONCANONICAL_RECORD = "artifact.noncanonical_record"
    HASH_MISMATCH = "artifact.hash_mismatch"
    POLICY_DENIED = "artifact.policy_denied"
    SENTINEL_DETECTED = "artifact.sentinel_detected"
    OUTPUT_ROOT_INSIDE_SOURCE = "artifact.output_root_inside_source"
    IMMUTABLE_CONFLICT = "artifact.immutable_conflict"
    ARTIFACT_NOT_FOUND = "artifact.not_found"
    STORAGE_FAILURE = "artifact.storage_failure"
    DISK_FULL = "artifact.disk_full"
    WRITE_INTERRUPTED = "artifact.write_interrupted"


@dataclass(slots=True)
class ArtifactError(ValueError):
    """A stable failure that never reflects unsafe input or exception text."""

    reason_code: ArtifactErrorCode

    def __str__(self) -> str:
        """Return only the stable reason code."""
        return self.reason_code.value


def require_identifier(value: object) -> str:
    """Return a strict stable identifier."""
    if not isinstance(value, str) or IDENTIFIER_PATTERN.fullmatch(value) is None:
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    return value


def require_hash(value: object) -> str:
    """Return one lowercase SHA-256 hex digest."""
    if not isinstance(value, str) or CONTENT_HASH_PATTERN.fullmatch(value) is None:
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    return value


def require_positive_version(value: object) -> int:
    """Return one strict positive schema version."""
    if type(value) is not int or value <= 0:
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    return value


def require_media_type(value: object) -> str:
    """Return a normalized MIME media type without parameters."""
    if not isinstance(value, str) or MEDIA_TYPE_PATTERN.fullmatch(value) is None:
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    return value


def _reject_constant(_: str) -> object:
    raise ValueError


def _reject_duplicate_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    output: dict[str, object] = {}
    for key, value in pairs:
        if key in output:
            raise ValueError
        output[key] = value
    return output


def parse_json_text(text: str) -> JsonValue:
    """Parse strict finite JSON without duplicate object keys."""
    if not isinstance(text, str):
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    try:
        encoded = text.encode()
    except UnicodeError:
        raise ArtifactError(ArtifactErrorCode.NONCANONICAL_RECORD) from None
    if len(encoded) > MAX_ARTIFACT_RECORD_BYTES:
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    try:
        value = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_pairs,
            parse_constant=_reject_constant,
        )
    except RecursionError, TypeError, ValueError:
        raise ArtifactError(ArtifactErrorCode.NONCANONICAL_RECORD) from None
    if not _finite_json(value):
        raise ArtifactError(ArtifactErrorCode.NONCANONICAL_RECORD)
    return cast("JsonValue", value)


def canonical_json_text(value: JsonValue) -> str:
    """Serialize a finite JSON value in the sole artifact canonical form."""
    if not _finite_json(value):
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    try:
        return json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )
    except RecursionError, TypeError, ValueError, UnicodeError:
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT) from None


def canonical_record_bytes(value: JsonValue) -> bytes:
    """Serialize a canonical artifact record with one final newline."""
    try:
        encoded = (canonical_json_text(value) + "\n").encode()
    except UnicodeError:
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT) from None
    if len(encoded) > MAX_ARTIFACT_RECORD_BYTES:
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    return encoded


def parse_canonical_record(raw: bytes) -> dict[str, JsonValue]:
    """Parse a canonical JSON object and reject alternative byte encodings."""
    if not isinstance(raw, bytes) or len(raw) > MAX_ARTIFACT_RECORD_BYTES:
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    try:
        text = raw.decode()
    except UnicodeError:
        raise ArtifactError(ArtifactErrorCode.NONCANONICAL_RECORD) from None
    value = parse_json_text(text.removesuffix("\n"))
    if type(value) is not dict or canonical_record_bytes(value) != raw:
        raise ArtifactError(ArtifactErrorCode.NONCANONICAL_RECORD)
    return value


def exact_object(
    value: object,
    fields: frozenset[str],
) -> dict[str, JsonValue]:
    """Return an exact built-in JSON object with precisely the named fields."""
    if type(value) is not dict or set(value) != fields:
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    return value


def require_schema(
    record: dict[str, JsonValue],
    *,
    name: str,
    version: int,
) -> None:
    """Verify an exact schema name and reject unknown versions distinctly."""
    if record.get("schema_name") != name:
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    actual_version = record.get("schema_version")
    if type(actual_version) is not int:
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    if actual_version != version:
        raise ArtifactError(ArtifactErrorCode.UNKNOWN_SCHEMA_VERSION)


def sha256_bytes(value: bytes) -> str:
    """Return a lowercase SHA-256 digest."""
    if not isinstance(value, bytes):
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    return hashlib.sha256(value).hexdigest()


def content_id(domain: str, value: JsonValue) -> str:
    """Hash one canonical value with a type-specific domain separator."""
    require_identifier(domain)
    digest = hashlib.sha256()
    digest.update(b"agentbench-artifact-v1\0")
    digest.update(domain.encode())
    digest.update(b"\0")
    digest.update(canonical_record_bytes(value))
    return digest.hexdigest()


def _finite_json(value: object, *, depth: int = 0) -> bool:  # noqa: PLR0911
    if depth > MAX_JSON_DEPTH:
        return False
    if value is None or type(value) in (bool, int):
        return True
    if type(value) is str:
        try:
            value.encode()
        except UnicodeError:
            return False
        return True
    if type(value) is float:
        return math.isfinite(value)
    if type(value) is list:
        return all(_finite_json(item, depth=depth + 1) for item in value)
    if type(value) is dict:
        return all(
            type(key) is str and _finite_json(item, depth=depth + 1)
            for key, item in value.items()
        )
    return False


_SANITIZED_MARKER = object()


class SanitizedPayload:
    """Canonical JSON proven to have crossed the T15 sanitization boundary."""

    __slots__ = ("_json_text", "_profile", "_sha256")

    _json_text: str
    _profile: SanitizationProfile
    _sha256: str

    def __init__(
        self,
        json_text: str,
        sha256: str,
        profile: SanitizationProfile,
        *,
        _marker: object,
    ) -> None:
        """Construct only through the sanitizer-owned marker path."""
        if _marker is not _SANITIZED_MARKER:
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        value = parse_json_text(json_text)
        if not isinstance(profile, SanitizationProfile):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        expected = content_id(
            "sanitized-payload",
            cast("JsonValue", {"profile": profile.value, "value": value}),
        )
        if (
            not _finite_json(value)
            or canonical_json_text(value) != json_text
            or require_hash(sha256) != expected
        ):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        object.__setattr__(self, "_json_text", json_text)
        object.__setattr__(self, "_profile", profile)
        object.__setattr__(self, "_sha256", sha256)

    def __setattr__(self, name: str, value: object) -> None:
        """Reject mutation of the content-addressed payload attestation."""
        del name, value
        raise ArtifactError(ArtifactErrorCode.IMMUTABLE_CONFLICT)

    def __eq__(self, other: object) -> bool:
        """Compare immutable payload identity rather than object identity."""
        return (
            isinstance(other, SanitizedPayload)
            and self._json_text == other._json_text
            and self._profile is other._profile
            and self._sha256 == other._sha256
        )

    def __hash__(self) -> int:
        """Hash the same immutable fields used by equality."""
        return hash((self._json_text, self._profile, self._sha256))

    def __repr__(self) -> str:
        """Render identity only, never payload values."""
        return f"SanitizedPayload(sha256={self._sha256!r})"

    @property
    def profile(self) -> SanitizationProfile:
        """Return the content-addressed sanitization attestation."""
        return self._profile

    @property
    def sha256(self) -> str:
        """Return the canonical payload digest."""
        return self._sha256

    def to_json_value(self) -> JsonValue:
        """Return a fresh parsed JSON value."""
        return parse_json_text(self._json_text)

    @classmethod
    def _from_value(
        cls,
        value: JsonValue,
        *,
        profile: SanitizationProfile,
    ) -> SanitizedPayload:
        if not _finite_json(value) or not isinstance(profile, SanitizationProfile):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        text = canonical_json_text(value)
        digest = content_id(
            "sanitized-payload",
            cast("JsonValue", {"profile": profile.value, "value": value}),
        )
        return cls(
            text,
            digest,
            profile,
            _marker=_SANITIZED_MARKER,
        )


__all__ = [
    "CONTENT_HASH_PATTERN",
    "MAX_ARTIFACT_BLOB_BYTES",
    "MAX_ARTIFACT_RECORD_BYTES",
    "ArtifactError",
    "ArtifactErrorCode",
    "SanitizationProfile",
    "SanitizedPayload",
    "canonical_json_text",
    "canonical_record_bytes",
    "content_id",
    "exact_object",
    "parse_canonical_record",
    "parse_json_text",
    "require_hash",
    "require_identifier",
    "require_media_type",
    "require_positive_version",
    "require_schema",
    "sha256_bytes",
]
