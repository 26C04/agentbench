"""Provider-neutral model identity and generation-setting contracts."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Mapping

    from agentbench.input_contract import JsonValue


class ModelContractErrorCode(StrEnum):
    """Stable reasons for rejecting model metadata."""

    INVALID_IDENTIFIER = "model.invalid_identifier"
    INVALID_DIGEST = "model.invalid_digest"
    INVALID_DIGEST_POLICY = "model.invalid_digest_policy"
    INVALID_GENERATION_SETTINGS = "model.invalid_generation_settings"
    INVALID_EXTENSION = "model.invalid_extension"
    CYCLIC_EXTENSION = "model.cyclic_extension"


@dataclass(frozen=True, slots=True)
class ModelContractError(ValueError):
    """A stable model-boundary validation failure."""

    reason_code: ModelContractErrorCode

    def __str__(self) -> str:
        """Return a non-reflecting machine-readable reason."""
        return self.reason_code.value


class DigestAlgorithm(StrEnum):
    """Supported immutable content digest algorithms."""

    SHA256 = "sha256"


class DigestUnavailableReason(StrEnum):
    """Why an immutable provider digest cannot be recorded."""

    PROVIDER_NOT_EXPOSED = "provider_not_exposed"
    REMOTE_MUTABLE_ALIAS = "remote_mutable_alias"
    NOT_APPLICABLE = "not_applicable"


_IDENTIFIER_PATTERN = re.compile(r"[a-z0-9][a-z0-9._-]*")
_EXTENSION_PATTERN = re.compile(r"[a-z0-9][a-z0-9_-]*(?:\.[a-z0-9][a-z0-9_-]*)+")
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_MAX_IDENTIFIER_LENGTH = 256
_MAX_DISPLAY_NAME_LENGTH = 1_024
_MAX_STOP_SEQUENCES = 32
_MAX_STOP_SEQUENCE_LENGTH = 256
_MAX_EXTENSION_DEPTH = 20
_MAX_EXTENSION_KEY_LENGTH = 256
_MAX_EXTENSION_STRING_LENGTH = 65_536
_FROZEN_ITEM_LENGTH = 2
_MAX_TEMPERATURE = 2.0


@dataclass(frozen=True, slots=True)
class FrozenJsonObject:
    """A deterministic deeply immutable JSON object."""

    items: tuple[tuple[str, FrozenJsonValue], ...] = ()

    def __post_init__(self) -> None:
        """Reject malformed entries before unpacking their tuple shape."""
        if type(self.items) is not tuple or any(
            type(item) is not tuple or len(item) != _FROZEN_ITEM_LENGTH
            for item in self.items
        ):
            raise ModelContractError(ModelContractErrorCode.INVALID_EXTENSION)
        if any(
            not _valid_extension_key(item[0]) or not _is_frozen_json(item[1])
            for item in self.items
        ):
            raise ModelContractError(ModelContractErrorCode.INVALID_EXTENSION)
        keys = tuple(item[0] for item in self.items)
        if keys != tuple(sorted(keys)) or len(keys) != len(set(keys)):
            raise ModelContractError(ModelContractErrorCode.INVALID_EXTENSION)

    def to_json_value(self) -> dict[str, JsonValue]:
        """Return a fresh JSON-ready object without exposing mutable state."""
        return {key: _thaw_json(value) for key, value in self.items}


type FrozenJsonScalar = str | int | float | bool | None
type FrozenJsonValue = FrozenJsonScalar | tuple[FrozenJsonValue, ...] | FrozenJsonObject


def _valid_extension_key(value: object) -> bool:
    return (
        isinstance(value, str)
        and bool(value)
        and len(value) <= _MAX_EXTENSION_KEY_LENGTH
        and not any(character in value for character in "\x00\r\n")
    )


def _is_frozen_json(value: object) -> bool:
    if value is None or isinstance(value, bool):
        return True
    if isinstance(value, str):
        return len(value) <= _MAX_EXTENSION_STRING_LENGTH and not any(
            character in value for character in "\x00\r\n"
        )
    if isinstance(value, int):
        return not isinstance(value, bool)
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, FrozenJsonObject):
        return True
    return type(value) is tuple and all(_is_frozen_json(item) for item in value)


def _freeze_json(  # noqa: C901, PLR0912
    value: object,
    *,
    seen: frozenset[int],
    depth: int,
) -> FrozenJsonValue:
    if depth > _MAX_EXTENSION_DEPTH:
        raise ModelContractError(ModelContractErrorCode.INVALID_EXTENSION)
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        if not _is_frozen_json(value):
            raise ModelContractError(ModelContractErrorCode.INVALID_EXTENSION)
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ModelContractError(ModelContractErrorCode.INVALID_EXTENSION)
        return value
    if type(value) is dict:
        identity = id(value)
        if identity in seen:
            raise ModelContractError(ModelContractErrorCode.CYCLIC_EXTENSION)
        next_seen = seen | {identity}
        items: list[tuple[str, FrozenJsonValue]] = []
        for key, child in value.items():
            if not _valid_extension_key(key):
                raise ModelContractError(ModelContractErrorCode.INVALID_EXTENSION)
            items.append(
                (
                    key,
                    _freeze_json(child, seen=next_seen, depth=depth + 1),
                )
            )
        return FrozenJsonObject(tuple(sorted(items)))
    if type(value) in {list, tuple}:
        sequence = cast("list[object] | tuple[object, ...]", value)
        identity = id(sequence)
        if identity in seen:
            raise ModelContractError(ModelContractErrorCode.CYCLIC_EXTENSION)
        next_seen = seen | {identity}
        return tuple(
            _freeze_json(item, seen=next_seen, depth=depth + 1) for item in sequence
        )
    raise ModelContractError(ModelContractErrorCode.INVALID_EXTENSION)


def _thaw_json(value: FrozenJsonValue) -> JsonValue:
    if isinstance(value, FrozenJsonObject):
        return value.to_json_value()
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


def freeze_extensions(extensions: Mapping[str, object]) -> FrozenJsonObject:
    """Validate namespaced extension keys and deeply freeze their JSON values."""
    if type(extensions) is not dict:
        raise ModelContractError(ModelContractErrorCode.INVALID_EXTENSION)
    frozen = _freeze_json(extensions, seen=frozenset(), depth=0)
    if not isinstance(frozen, FrozenJsonObject):
        raise ModelContractError(ModelContractErrorCode.INVALID_EXTENSION)
    if any(_EXTENSION_PATTERN.fullmatch(key) is None for key, _ in frozen.items):
        raise ModelContractError(ModelContractErrorCode.INVALID_EXTENSION)
    return frozen


@dataclass(frozen=True, slots=True)
class ModelDigest:
    """An immutable model-content digest."""

    algorithm: DigestAlgorithm
    value: str

    def __post_init__(self) -> None:
        """Require a canonical SHA-256 digest."""
        if (
            self.algorithm is not DigestAlgorithm.SHA256
            or not isinstance(self.value, str)
            or _SHA256_PATTERN.fullmatch(self.value) is None
        ):
            raise ModelContractError(ModelContractErrorCode.INVALID_DIGEST)

    @property
    def serialized(self) -> str:
        """Return the canonical algorithm-prefixed form."""
        return f"{self.algorithm.value}:{self.value}"


@dataclass(frozen=True, slots=True)
class ModelDescriptor:
    """Provider-neutral model identity with explicit digest availability."""

    provider: str
    model_id: str
    display_name: str
    digest: ModelDigest | None
    digest_unavailable: DigestUnavailableReason | None
    extensions: FrozenJsonObject = FrozenJsonObject()

    def __post_init__(self) -> None:
        """Enforce canonical identifiers and exactly one digest disposition."""
        if (
            not isinstance(self.provider, str)
            or _IDENTIFIER_PATTERN.fullmatch(self.provider) is None
            or len(self.provider) > _MAX_IDENTIFIER_LENGTH
            or not isinstance(self.model_id, str)
            or not self.model_id
            or self.model_id != self.model_id.strip()
            or len(self.model_id) > _MAX_IDENTIFIER_LENGTH
            or any(character in self.model_id for character in "\x00\r\n")
            or not isinstance(self.display_name, str)
            or not self.display_name.strip()
            or self.display_name != self.display_name.strip()
            or len(self.display_name) > _MAX_DISPLAY_NAME_LENGTH
            or any(character in self.display_name for character in "\x00\r\n")
            or not isinstance(self.extensions, FrozenJsonObject)
        ):
            raise ModelContractError(ModelContractErrorCode.INVALID_IDENTIFIER)
        if (self.digest is None) == (self.digest_unavailable is None):
            raise ModelContractError(ModelContractErrorCode.INVALID_DIGEST_POLICY)
        if self.digest is not None and not isinstance(self.digest, ModelDigest):
            raise ModelContractError(ModelContractErrorCode.INVALID_DIGEST)
        if self.digest_unavailable is not None and not isinstance(
            self.digest_unavailable, DigestUnavailableReason
        ):
            raise ModelContractError(ModelContractErrorCode.INVALID_DIGEST_POLICY)

    @classmethod
    def normalize(  # noqa: PLR0913
        cls,
        *,
        provider: str,
        model_id: str,
        display_name: str | None = None,
        digest: str | None = None,
        digest_unavailable: DigestUnavailableReason | None = None,
        extensions: Mapping[str, object] | None = None,
    ) -> ModelDescriptor:
        """Normalize external strings into the strict provider-neutral form."""
        if (
            not isinstance(provider, str)
            or not isinstance(model_id, str)
            or (display_name is not None and not isinstance(display_name, str))
            or (
                isinstance(display_name, str)
                and any(character in display_name for character in "\x00\r\n")
            )
        ):
            raise ModelContractError(ModelContractErrorCode.INVALID_IDENTIFIER)
        canonical_provider = provider.strip().lower()
        canonical_model_id = model_id.strip()
        canonical_display_name = (
            canonical_model_id if display_name is None else display_name.strip()
        )
        parsed_digest: ModelDigest | None
        if digest is None:
            parsed_digest = None
        else:
            if not isinstance(digest, str):
                raise ModelContractError(ModelContractErrorCode.INVALID_DIGEST)
            prefix, separator, value = digest.strip().lower().partition(":")
            if separator != ":" or prefix != DigestAlgorithm.SHA256.value:
                raise ModelContractError(ModelContractErrorCode.INVALID_DIGEST)
            parsed_digest = ModelDigest(DigestAlgorithm.SHA256, value)
        return cls(
            provider=canonical_provider,
            model_id=canonical_model_id,
            display_name=canonical_display_name,
            digest=parsed_digest,
            digest_unavailable=digest_unavailable,
            extensions=freeze_extensions({} if extensions is None else extensions),
        )

    def to_public_dict(self) -> dict[str, JsonValue]:
        """Return stable model metadata suitable for run records."""
        return {
            "digest": None if self.digest is None else self.digest.serialized,
            "digest_unavailable": (
                None
                if self.digest_unavailable is None
                else self.digest_unavailable.value
            ),
            "display_name": self.display_name,
            "extensions": self.extensions.to_json_value(),
            "model_id": self.model_id,
            "provider": self.provider,
        }


@dataclass(frozen=True, slots=True)
class GenerationSettings:
    """Provider-neutral generation controls plus namespaced extensions."""

    temperature: float = 0.0
    top_p: float = 1.0
    max_output_tokens: int = 1_024
    seed: int | None = None
    stop_sequences: tuple[str, ...] = ()
    extensions: FrozenJsonObject = FrozenJsonObject()

    def __post_init__(self) -> None:
        """Fail closed on coercible, non-finite, mutable, or ambiguous values."""
        if (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, (int, float))
            or not math.isfinite(self.temperature)
            or not 0 <= self.temperature <= _MAX_TEMPERATURE
            or isinstance(self.top_p, bool)
            or not isinstance(self.top_p, (int, float))
            or not math.isfinite(self.top_p)
            or not 0 < self.top_p <= 1
            or isinstance(self.max_output_tokens, bool)
            or not isinstance(self.max_output_tokens, int)
            or self.max_output_tokens <= 0
            or (
                self.seed is not None
                and (isinstance(self.seed, bool) or not isinstance(self.seed, int))
            )
            or not isinstance(self.stop_sequences, tuple)
            or len(self.stop_sequences) > _MAX_STOP_SEQUENCES
            or any(
                not isinstance(value, str)
                or not value
                or len(value) > _MAX_STOP_SEQUENCE_LENGTH
                or any(character in value for character in "\x00\r\n")
                for value in self.stop_sequences
            )
            or len(self.stop_sequences) != len(set(self.stop_sequences))
            or not isinstance(self.extensions, FrozenJsonObject)
        ):
            raise ModelContractError(ModelContractErrorCode.INVALID_GENERATION_SETTINGS)

    @classmethod
    def create(  # noqa: PLR0913
        cls,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_output_tokens: int = 1_024,
        seed: int | None = None,
        stop_sequences: tuple[str, ...] = (),
        extensions: Mapping[str, object] | None = None,
    ) -> GenerationSettings:
        """Create settings while deeply freezing provider extensions."""
        return cls(
            temperature=temperature,
            top_p=top_p,
            max_output_tokens=max_output_tokens,
            seed=seed,
            stop_sequences=stop_sequences,
            extensions=freeze_extensions({} if extensions is None else extensions),
        )

    def to_json_value(self) -> dict[str, JsonValue]:
        """Return deterministic JSON-ready settings."""
        return {
            "extensions": self.extensions.to_json_value(),
            "max_output_tokens": self.max_output_tokens,
            "seed": self.seed,
            "stop_sequences": list(self.stop_sequences),
            "temperature": float(self.temperature),
            "top_p": float(self.top_p),
        }

    def to_canonical_json(self) -> str:
        """Serialize settings for immutable run metadata."""
        return json.dumps(
            self.to_json_value(),
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )

    @property
    def fingerprint(self) -> str:
        """Return the SHA-256 identity of normalized settings."""
        return hashlib.sha256(self.to_canonical_json().encode("utf-8")).hexdigest()


__all__ = [
    "DigestAlgorithm",
    "DigestUnavailableReason",
    "FrozenJsonObject",
    "FrozenJsonValue",
    "GenerationSettings",
    "ModelContractError",
    "ModelContractErrorCode",
    "ModelDescriptor",
    "ModelDigest",
    "freeze_extensions",
]
