"""Immutable provider-neutral model registration and probe services."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

from agentbench.model_contract import (
    DigestUnavailableReason,
    GenerationSettings,
    ModelContractError,
    ModelDescriptor,
)
from agentbench.registry_storage import (
    CONTENT_ID_PATTERN,
    RegistryError,
    RegistryErrorCode,
    canonical_bytes,
    content_id,
    exact_object,
    parse_json_bytes,
    require_content_id,
    valid_identifier,
    write_immutable,
)

if TYPE_CHECKING:
    from agentbench.input_contract import JsonValue


MODEL_REGISTRATION_SCHEMA_VERSION = 1


def _model_body(
    descriptor: ModelDescriptor,
    settings: GenerationSettings,
) -> dict[str, JsonValue]:
    return {
        "descriptor": descriptor.to_public_dict(),
        "generation_settings": settings.to_json_value(),
        "schema_version": MODEL_REGISTRATION_SCHEMA_VERSION,
    }


@dataclass(frozen=True, slots=True)
class ModelRegistration:
    """An immutable descriptor/settings snapshot addressed by its content."""

    descriptor: ModelDescriptor
    generation_settings: GenerationSettings
    registration_id: str
    schema_version: int = MODEL_REGISTRATION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        """Require exact types and a matching content address."""
        if (
            not isinstance(self.descriptor, ModelDescriptor)
            or not isinstance(self.generation_settings, GenerationSettings)
            or type(self.schema_version) is not int
            or self.schema_version != MODEL_REGISTRATION_SCHEMA_VERSION
            or not isinstance(self.registration_id, str)
            or CONTENT_ID_PATTERN.fullmatch(self.registration_id) is None
        ):
            raise RegistryError(RegistryErrorCode.INVALID_RECORD)
        expected = content_id(
            "model-registration",
            cast(
                "JsonValue",
                _model_body(self.descriptor, self.generation_settings),
            ),
        )
        if self.registration_id != expected:
            raise RegistryError(RegistryErrorCode.CONTENT_ID_MISMATCH)

    @classmethod
    def create(
        cls,
        descriptor: ModelDescriptor,
        generation_settings: GenerationSettings,
    ) -> ModelRegistration:
        """Create a content-addressed immutable model snapshot."""
        if not isinstance(descriptor, ModelDescriptor) or not isinstance(
            generation_settings, GenerationSettings
        ):
            raise RegistryError(RegistryErrorCode.INVALID_INPUT)
        body = _model_body(descriptor, generation_settings)
        return cls(
            descriptor=descriptor,
            generation_settings=generation_settings,
            registration_id=content_id(
                "model-registration",
                cast("JsonValue", body),
            ),
        )

    def to_json_value(self) -> dict[str, JsonValue]:
        """Return the complete canonical registry record."""
        return {
            **_model_body(self.descriptor, self.generation_settings),
            "registration_id": self.registration_id,
        }

    def canonical_bytes(self) -> bytes:
        """Return byte-stable storage content."""
        return canonical_bytes(cast("JsonValue", self.to_json_value()))


def _parse_model_descriptor(value: object) -> ModelDescriptor:
    record = exact_object(
        value,
        frozenset(
            {
                "digest",
                "digest_unavailable",
                "display_name",
                "extensions",
                "model_id",
                "provider",
            }
        ),
    )
    digest = record["digest"]
    unavailable = record["digest_unavailable"]
    extensions = record["extensions"]
    if (
        (digest is not None and not isinstance(digest, str))
        or (unavailable is not None and not isinstance(unavailable, str))
        or type(extensions) is not dict
    ):
        raise RegistryError(RegistryErrorCode.INVALID_RECORD)
    try:
        unavailable_reason = (
            None if unavailable is None else DigestUnavailableReason(unavailable)
        )
        return ModelDescriptor.normalize(
            provider=cast("str", record["provider"]),
            model_id=cast("str", record["model_id"]),
            display_name=cast("str", record["display_name"]),
            digest=digest,
            digest_unavailable=unavailable_reason,
            extensions=cast("dict[str, object]", extensions),
        )
    except ModelContractError, ValueError, TypeError:
        raise RegistryError(RegistryErrorCode.INVALID_RECORD) from None


def _parse_generation_settings(value: object) -> GenerationSettings:
    record = exact_object(
        value,
        frozenset(
            {
                "extensions",
                "max_output_tokens",
                "seed",
                "stop_sequences",
                "temperature",
                "top_p",
            }
        ),
    )
    stop_sequences = record["stop_sequences"]
    extensions = record["extensions"]
    if (
        type(stop_sequences) is not list
        or any(not isinstance(item, str) for item in stop_sequences)
        or type(extensions) is not dict
    ):
        raise RegistryError(RegistryErrorCode.INVALID_RECORD)
    try:
        return GenerationSettings.create(
            temperature=cast("float", record["temperature"]),
            top_p=cast("float", record["top_p"]),
            max_output_tokens=cast("int", record["max_output_tokens"]),
            seed=cast("int | None", record["seed"]),
            stop_sequences=tuple(cast("list[str]", stop_sequences)),
            extensions=cast("dict[str, object]", extensions),
        )
    except ModelContractError, ValueError, TypeError:
        raise RegistryError(RegistryErrorCode.INVALID_RECORD) from None


def parse_model_registration(raw: bytes) -> ModelRegistration:
    """Parse and verify one canonical stored model registration."""
    exact = exact_object(
        parse_json_bytes(raw),
        frozenset(
            {
                "descriptor",
                "generation_settings",
                "registration_id",
                "schema_version",
            }
        ),
    )
    try:
        registration = ModelRegistration(
            descriptor=_parse_model_descriptor(exact["descriptor"]),
            generation_settings=_parse_generation_settings(
                exact["generation_settings"]
            ),
            registration_id=cast("str", exact["registration_id"]),
            schema_version=cast("int", exact["schema_version"]),
        )
    except RegistryError:
        raise
    except TypeError, ValueError:
        raise RegistryError(RegistryErrorCode.INVALID_RECORD) from None
    if registration.canonical_bytes() != raw:
        raise RegistryError(RegistryErrorCode.REGISTRY_CORRUPT)
    return registration


@dataclass(frozen=True, slots=True)
class ModelProbeResult:
    """Provider-neutral output of a model availability probe."""

    descriptor: ModelDescriptor
    generation_settings: GenerationSettings

    def __post_init__(self) -> None:
        """Reject provider SDK objects at the service boundary."""
        if not isinstance(self.descriptor, ModelDescriptor) or not isinstance(
            self.generation_settings, GenerationSettings
        ):
            raise RegistryError(RegistryErrorCode.INVALID_RECORD)


class ModelProbe(Protocol):
    """Narrow provider seam used by model probe/register services."""

    def probe(self, provider: str, model_id: str) -> ModelProbeResult:
        """Return immutable identity and default generation settings."""
        ...


def probe_model(
    probe: ModelProbe | None,
    *,
    provider: str,
    model_id: str,
) -> ModelRegistration:
    """Probe a provider without leaking its exceptions into registry output."""
    if probe is None:
        raise RegistryError(RegistryErrorCode.MODEL_PROBE_UNAVAILABLE)
    if (
        not isinstance(provider, str)
        or not valid_identifier(provider)
        or not isinstance(model_id, str)
        or not model_id
        or model_id != model_id.strip()
        or any(character in model_id for character in "\x00\r\n")
    ):
        raise RegistryError(RegistryErrorCode.INVALID_INPUT)
    try:
        result = probe.probe(provider, model_id)
    except Exception as error:  # noqa: BLE001
        del error
        raise RegistryError(RegistryErrorCode.MODEL_PROBE_FAILED) from None
    if (
        not isinstance(result, ModelProbeResult)
        or result.descriptor.provider != provider
        or result.descriptor.model_id != model_id
    ):
        raise RegistryError(RegistryErrorCode.MODEL_PROBE_MISMATCH)
    return ModelRegistration.create(
        result.descriptor,
        result.generation_settings,
    )


class ModelRegistry:
    """Filesystem-backed immutable model registration store."""

    def __init__(self, root: Path) -> None:
        """Bind a registry root without creating it during construction."""
        if not isinstance(root, Path):
            raise RegistryError(RegistryErrorCode.INVALID_INPUT)
        self._root = root

    @property
    def root(self) -> Path:
        """Return the configured storage root."""
        return self._root

    def _path(self, registration_id: str) -> Path:
        return self._root / "models" / "objects" / f"{registration_id}.json"

    def register(self, registration: ModelRegistration) -> ModelRegistration:
        """Persist one record idempotently without overwriting prior bytes."""
        if not isinstance(registration, ModelRegistration):
            raise RegistryError(RegistryErrorCode.INVALID_INPUT)
        write_immutable(
            self._path(registration.registration_id),
            registration.canonical_bytes(),
        )
        return registration

    def probe_and_register(
        self,
        probe: ModelProbe | None,
        *,
        provider: str,
        model_id: str,
    ) -> ModelRegistration:
        """Probe and atomically add the immutable result."""
        return self.register(
            probe_model(
                probe,
                provider=provider,
                model_id=model_id,
            )
        )

    def get(self, registration_id: str) -> ModelRegistration:
        """Load one registration and verify its filename/content address."""
        identifier = require_content_id(registration_id)
        try:
            raw = self._path(identifier).read_bytes()
        except FileNotFoundError:
            raise RegistryError(RegistryErrorCode.MODEL_NOT_FOUND) from None
        registration = parse_model_registration(raw)
        if registration.registration_id != identifier:
            raise RegistryError(RegistryErrorCode.CONTENT_ID_MISMATCH)
        return registration

    def list(self) -> tuple[ModelRegistration, ...]:
        """Return every verified record in deterministic ID order."""
        directory = self._root / "models" / "objects"
        if not directory.exists():
            return ()
        registrations: list[ModelRegistration] = []
        for path in sorted(directory.glob("*.json"), key=lambda item: item.name):
            identifier = path.stem
            if CONTENT_ID_PATTERN.fullmatch(identifier) is None:
                raise RegistryError(RegistryErrorCode.REGISTRY_CORRUPT)
            registration = parse_model_registration(path.read_bytes())
            if registration.registration_id != identifier:
                raise RegistryError(RegistryErrorCode.CONTENT_ID_MISMATCH)
            registrations.append(registration)
        return tuple(registrations)


__all__ = [
    "MODEL_REGISTRATION_SCHEMA_VERSION",
    "ModelProbe",
    "ModelProbeResult",
    "ModelRegistration",
    "ModelRegistry",
    "parse_model_registration",
    "probe_model",
]
