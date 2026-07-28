"""Strict content-addressed storage primitives for research registries."""

from __future__ import annotations

import hashlib
import json
import os
import re
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from agentbench.input_contract import JsonValue


MAX_RECORD_BYTES = 4 * 1024 * 1024
CONTENT_ID_PATTERN = re.compile(r"[0-9a-f]{64}")
IDENTIFIER_PATTERN = re.compile(r"[a-z0-9][a-z0-9._-]*")
MAX_IDENTIFIER_LENGTH = 256


class RegistryErrorCode(StrEnum):
    """Stable model/prompt registry failure reasons."""

    INVALID_INPUT = "registry.invalid_input"
    INVALID_RECORD = "registry.invalid_record"
    CONTENT_ID_MISMATCH = "registry.content_id_mismatch"
    IMMUTABLE_CONFLICT = "registry.immutable_conflict"
    REGISTRY_CORRUPT = "registry.corrupt"
    REGISTRY_LOCKED = "registry.locked"
    MODEL_NOT_FOUND = "registry.model_not_found"
    MODEL_PROBE_UNAVAILABLE = "registry.model_probe_unavailable"
    MODEL_PROBE_FAILED = "registry.model_probe_failed"
    MODEL_PROBE_MISMATCH = "registry.model_probe_mismatch"
    PROMPT_NOT_FOUND = "registry.prompt_not_found"
    PROMPT_NOT_ACTIVE = "registry.prompt_not_active"
    NO_ROLLBACK_TARGET = "registry.no_rollback_target"


@dataclass(slots=True)
class RegistryError(ValueError):
    """A non-reflecting registry boundary failure."""

    reason_code: RegistryErrorCode

    def __str__(self) -> str:
        """Return only the stable machine-readable reason."""
        return self.reason_code.value


def valid_identifier(value: object) -> bool:
    """Return whether a value is a canonical registry identifier."""
    return (
        isinstance(value, str)
        and len(value) <= MAX_IDENTIFIER_LENGTH
        and IDENTIFIER_PATTERN.fullmatch(value) is not None
    )


def require_content_id(value: object) -> str:
    """Return a valid SHA-256 content ID or raise a stable input error."""
    if not isinstance(value, str) or CONTENT_ID_PATTERN.fullmatch(value) is None:
        raise RegistryError(RegistryErrorCode.INVALID_INPUT)
    return value


def canonical_bytes(value: JsonValue) -> bytes:
    """Serialize JSON in one byte-stable canonical registry form."""
    return (
        json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    ).encode()


def content_id(domain: str, value: JsonValue) -> str:
    """Hash a canonical value with a type-specific domain separator."""
    if not valid_identifier(domain):
        raise RegistryError(RegistryErrorCode.INVALID_INPUT)
    digest = hashlib.sha256()
    digest.update(f"agentbench:{domain}:v1\0".encode())
    digest.update(canonical_bytes(value))
    return digest.hexdigest()


class _DuplicateKeyError(ValueError):
    """Internal strict-JSON duplicate-key marker."""


def _reject_duplicate_keys(
    pairs: list[tuple[str, object]],
) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKeyError
        result[key] = value
    return result


def _reject_json_constant(_value: str) -> object:
    raise ValueError


def parse_json_bytes(raw: bytes) -> dict[str, object]:
    """Parse bounded strict JSON without duplicate keys or NaN values."""
    if not isinstance(raw, bytes) or len(raw) > MAX_RECORD_BYTES:
        raise RegistryError(RegistryErrorCode.REGISTRY_CORRUPT)
    try:
        decoded = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_json_constant,
        )
    except UnicodeError, json.JSONDecodeError, ValueError:
        raise RegistryError(RegistryErrorCode.REGISTRY_CORRUPT) from None
    if type(decoded) is not dict:
        raise RegistryError(RegistryErrorCode.REGISTRY_CORRUPT)
    return cast("dict[str, object]", decoded)


def exact_object(
    value: object,
    fields: frozenset[str],
) -> dict[str, object]:
    """Require a built-in object with exactly the declared fields."""
    if type(value) is not dict or set(value) != fields:
        raise RegistryError(RegistryErrorCode.INVALID_RECORD)
    return cast("dict[str, object]", value)


def write_immutable(path: Path, raw: bytes) -> None:
    """Create immutable bytes idempotently and never replace prior bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(
            path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
        )
    except FileExistsError:
        if path.is_symlink() or path.read_bytes() != raw:
            raise RegistryError(RegistryErrorCode.IMMUTABLE_CONFLICT) from None
        return
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(raw)
            output.flush()
            os.fsync(output.fileno())
    except BaseException:
        with suppress(OSError):
            path.unlink()
        raise


def write_mutable_atomic(path: Path, raw: bytes, nonce: str) -> None:
    """Atomically replace a mutable pointer using deterministic content."""
    require_content_id(nonce)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{nonce}.tmp")
    try:
        write_immutable(temporary, raw)
        temporary.replace(path)
    finally:
        with suppress(FileNotFoundError):
            temporary.unlink()


@contextmanager
def registry_lock(path: Path) -> Iterator[None]:
    """Fail fast on concurrent mutation of prompt history/index state."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(
            path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
        )
    except FileExistsError:
        raise RegistryError(RegistryErrorCode.REGISTRY_LOCKED) from None
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(b"agentbench-registry-lock\n")
            output.flush()
            os.fsync(output.fileno())
        yield
    finally:
        with suppress(FileNotFoundError):
            path.unlink()


__all__ = [
    "CONTENT_ID_PATTERN",
    "RegistryError",
    "RegistryErrorCode",
    "canonical_bytes",
    "content_id",
    "exact_object",
    "parse_json_bytes",
    "registry_lock",
    "require_content_id",
    "valid_identifier",
    "write_immutable",
    "write_mutable_atomic",
]
