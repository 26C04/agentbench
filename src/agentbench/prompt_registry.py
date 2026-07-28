"""Content-addressed prompt versions and append-only activation history."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, cast

from agentbench.agent_contract import AgentContractError, PublicPrompt
from agentbench.registry_storage import (
    CONTENT_ID_PATTERN,
    RegistryError,
    RegistryErrorCode,
    canonical_bytes,
    content_id,
    exact_object,
    parse_json_bytes,
    registry_lock,
    require_content_id,
    valid_identifier,
    write_immutable,
    write_mutable_atomic,
)

if TYPE_CHECKING:
    from agentbench.input_contract import JsonValue


PROMPT_VERSION_SCHEMA_VERSION = 1
PROMPT_ACTIVATION_SCHEMA_VERSION = 1


def _prompt_body(prompt: PublicPrompt) -> dict[str, JsonValue]:
    return {
        "prompt": {
            "content": prompt.content,
            "id": prompt.descriptor.prompt_id,
            "sha256": prompt.descriptor.sha256,
            "version": prompt.descriptor.version,
        },
        "schema_version": PROMPT_VERSION_SCHEMA_VERSION,
    }


@dataclass(frozen=True, slots=True)
class PromptVersion:
    """One immutable, content-addressed prompt version."""

    prompt: PublicPrompt
    prompt_version_id: str
    schema_version: int = PROMPT_VERSION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        """Verify the prompt record's exact content identity."""
        if (
            not isinstance(self.prompt, PublicPrompt)
            or type(self.schema_version) is not int
            or self.schema_version != PROMPT_VERSION_SCHEMA_VERSION
            or not isinstance(self.prompt_version_id, str)
            or CONTENT_ID_PATTERN.fullmatch(self.prompt_version_id) is None
        ):
            raise RegistryError(RegistryErrorCode.INVALID_RECORD)
        expected = content_id(
            "prompt-version",
            cast("JsonValue", _prompt_body(self.prompt)),
        )
        if self.prompt_version_id != expected:
            raise RegistryError(RegistryErrorCode.CONTENT_ID_MISMATCH)

    @classmethod
    def create(cls, prompt: PublicPrompt) -> PromptVersion:
        """Address a T10 public prompt by its complete canonical record."""
        if not isinstance(prompt, PublicPrompt):
            raise RegistryError(RegistryErrorCode.INVALID_INPUT)
        return cls(
            prompt=prompt,
            prompt_version_id=content_id(
                "prompt-version",
                cast("JsonValue", _prompt_body(prompt)),
            ),
        )

    def to_json_value(self) -> dict[str, JsonValue]:
        """Return canonical prompt storage data."""
        return {
            **_prompt_body(self.prompt),
            "prompt_version_id": self.prompt_version_id,
        }

    def to_summary(self) -> dict[str, JsonValue]:
        """Return prompt identity without rendering its content."""
        return {
            "prompt_id": self.prompt.descriptor.prompt_id,
            "prompt_version": self.prompt.descriptor.version,
            "prompt_version_id": self.prompt_version_id,
            "sha256": self.prompt.descriptor.sha256,
        }

    def canonical_bytes(self) -> bytes:
        """Return byte-stable storage content."""
        return canonical_bytes(cast("JsonValue", self.to_json_value()))


def parse_prompt_version(raw: bytes) -> PromptVersion:
    """Parse and verify one canonical stored prompt version."""
    record = exact_object(
        parse_json_bytes(raw),
        frozenset({"prompt", "prompt_version_id", "schema_version"}),
    )
    prompt_record = exact_object(
        record["prompt"],
        frozenset({"content", "id", "sha256", "version"}),
    )
    try:
        prompt = PublicPrompt.create(
            prompt_id=cast("str", prompt_record["id"]),
            version=cast("str", prompt_record["version"]),
            content=cast("str", prompt_record["content"]),
        )
    except AgentContractError, TypeError, ValueError:
        raise RegistryError(RegistryErrorCode.INVALID_RECORD) from None
    if prompt.descriptor.sha256 != prompt_record["sha256"]:
        raise RegistryError(RegistryErrorCode.INVALID_RECORD)
    try:
        version = PromptVersion(
            prompt=prompt,
            prompt_version_id=cast("str", record["prompt_version_id"]),
            schema_version=cast("int", record["schema_version"]),
        )
    except RegistryError:
        raise
    except TypeError, ValueError:
        raise RegistryError(RegistryErrorCode.INVALID_RECORD) from None
    if version.canonical_bytes() != raw:
        raise RegistryError(RegistryErrorCode.REGISTRY_CORRUPT)
    return version


class ActivationAction(StrEnum):
    """Append-only prompt activation event actions."""

    ACTIVATE = "activate"
    ROLLBACK = "rollback"


def _activation_body(
    *,
    prompt_id: str,
    prompt_version_id: str,
    action: ActivationAction,
    sequence: int,
    previous_event_id: str | None,
) -> dict[str, JsonValue]:
    return {
        "action": action.value,
        "previous_event_id": previous_event_id,
        "prompt_id": prompt_id,
        "prompt_version_id": prompt_version_id,
        "schema_version": PROMPT_ACTIVATION_SCHEMA_VERSION,
        "sequence": sequence,
    }


@dataclass(frozen=True, slots=True)
class PromptActivation:
    """One immutable event in a prompt's activation history."""

    prompt_id: str
    prompt_version_id: str
    action: ActivationAction
    sequence: int
    previous_event_id: str | None
    event_id: str
    schema_version: int = PROMPT_ACTIVATION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        """Verify the chain link, sequence, action, and content address."""
        if (
            not valid_identifier(self.prompt_id)
            or not isinstance(self.prompt_version_id, str)
            or CONTENT_ID_PATTERN.fullmatch(self.prompt_version_id) is None
            or not isinstance(self.action, ActivationAction)
            or type(self.sequence) is not int
            or self.sequence <= 0
            or (
                self.previous_event_id is not None
                and (
                    not isinstance(self.previous_event_id, str)
                    or CONTENT_ID_PATTERN.fullmatch(self.previous_event_id) is None
                )
            )
            or not isinstance(self.event_id, str)
            or CONTENT_ID_PATTERN.fullmatch(self.event_id) is None
            or type(self.schema_version) is not int
            or self.schema_version != PROMPT_ACTIVATION_SCHEMA_VERSION
        ):
            raise RegistryError(RegistryErrorCode.INVALID_RECORD)
        expected = content_id(
            "prompt-activation",
            cast(
                "JsonValue",
                _activation_body(
                    prompt_id=self.prompt_id,
                    prompt_version_id=self.prompt_version_id,
                    action=self.action,
                    sequence=self.sequence,
                    previous_event_id=self.previous_event_id,
                ),
            ),
        )
        if self.event_id != expected:
            raise RegistryError(RegistryErrorCode.CONTENT_ID_MISMATCH)

    @classmethod
    def create(
        cls,
        *,
        prompt_id: str,
        prompt_version_id: str,
        action: ActivationAction,
        sequence: int,
        previous_event_id: str | None,
    ) -> PromptActivation:
        """Create a linked content-addressed history event."""
        if (
            not valid_identifier(prompt_id)
            or not isinstance(prompt_version_id, str)
            or CONTENT_ID_PATTERN.fullmatch(prompt_version_id) is None
            or not isinstance(action, ActivationAction)
            or type(sequence) is not int
            or sequence <= 0
            or (
                previous_event_id is not None
                and (
                    not isinstance(previous_event_id, str)
                    or CONTENT_ID_PATTERN.fullmatch(previous_event_id) is None
                )
            )
        ):
            raise RegistryError(RegistryErrorCode.INVALID_INPUT)
        body = _activation_body(
            prompt_id=prompt_id,
            prompt_version_id=prompt_version_id,
            action=action,
            sequence=sequence,
            previous_event_id=previous_event_id,
        )
        return cls(
            prompt_id=prompt_id,
            prompt_version_id=prompt_version_id,
            action=action,
            sequence=sequence,
            previous_event_id=previous_event_id,
            event_id=content_id(
                "prompt-activation",
                cast("JsonValue", body),
            ),
        )

    def to_json_value(self) -> dict[str, JsonValue]:
        """Return the complete canonical history event."""
        return {
            **_activation_body(
                prompt_id=self.prompt_id,
                prompt_version_id=self.prompt_version_id,
                action=self.action,
                sequence=self.sequence,
                previous_event_id=self.previous_event_id,
            ),
            "event_id": self.event_id,
        }

    def canonical_bytes(self) -> bytes:
        """Return byte-stable event storage content."""
        return canonical_bytes(cast("JsonValue", self.to_json_value()))


def parse_prompt_activation(raw: bytes) -> PromptActivation:
    """Parse and verify one canonical activation event."""
    record = exact_object(
        parse_json_bytes(raw),
        frozenset(
            {
                "action",
                "event_id",
                "previous_event_id",
                "prompt_id",
                "prompt_version_id",
                "schema_version",
                "sequence",
            }
        ),
    )
    try:
        action = ActivationAction(cast("str", record["action"]))
        activation = PromptActivation(
            prompt_id=cast("str", record["prompt_id"]),
            prompt_version_id=cast("str", record["prompt_version_id"]),
            action=action,
            sequence=cast("int", record["sequence"]),
            previous_event_id=cast("str | None", record["previous_event_id"]),
            event_id=cast("str", record["event_id"]),
            schema_version=cast("int", record["schema_version"]),
        )
    except RegistryError:
        raise
    except TypeError, ValueError:
        raise RegistryError(RegistryErrorCode.INVALID_RECORD) from None
    if activation.canonical_bytes() != raw:
        raise RegistryError(RegistryErrorCode.REGISTRY_CORRUPT)
    return activation


class PromptRegistry:
    """Content-addressed prompt store with append-only activation history."""

    def __init__(self, root: Path) -> None:
        """Bind a registry root without mutating it."""
        if not isinstance(root, Path):
            raise RegistryError(RegistryErrorCode.INVALID_INPUT)
        self._root = root

    @property
    def root(self) -> Path:
        """Return the configured storage root."""
        return self._root

    @property
    def _lock_path(self) -> Path:
        return self._root / "prompts" / ".lock"

    def _version_path(self, prompt_version_id: str) -> Path:
        return self._root / "prompts" / "objects" / f"{prompt_version_id}.json"

    def _event_path(self, event_id: str) -> Path:
        return self._root / "prompts" / "events" / f"{event_id}.json"

    def _head_path(self, prompt_id: str) -> Path:
        return self._root / "prompts" / "heads" / f"{prompt_id}.json"

    def add(self, prompt: PublicPrompt) -> PromptVersion:
        """Add an immutable version, rejecting semantic-version reuse."""
        if not isinstance(prompt, PublicPrompt):
            raise RegistryError(RegistryErrorCode.INVALID_INPUT)
        version = PromptVersion.create(prompt)
        with registry_lock(self._lock_path):
            for existing in self.list(prompt.descriptor.prompt_id):
                if (
                    existing.prompt.descriptor.version == prompt.descriptor.version
                    and existing.prompt_version_id != version.prompt_version_id
                ):
                    raise RegistryError(RegistryErrorCode.IMMUTABLE_CONFLICT)
            write_immutable(
                self._version_path(version.prompt_version_id),
                version.canonical_bytes(),
            )
        return version

    def get(self, prompt_version_id: str) -> PromptVersion:
        """Load one prompt and verify filename/content identity."""
        identifier = require_content_id(prompt_version_id)
        try:
            raw = self._version_path(identifier).read_bytes()
        except FileNotFoundError:
            raise RegistryError(RegistryErrorCode.PROMPT_NOT_FOUND) from None
        version = parse_prompt_version(raw)
        if version.prompt_version_id != identifier:
            raise RegistryError(RegistryErrorCode.CONTENT_ID_MISMATCH)
        return version

    def list(self, prompt_id: str | None = None) -> tuple[PromptVersion, ...]:
        """Return verified prompt versions in deterministic order."""
        if prompt_id is not None and not valid_identifier(prompt_id):
            raise RegistryError(RegistryErrorCode.INVALID_INPUT)
        directory = self._root / "prompts" / "objects"
        if not directory.exists():
            return ()
        versions: list[PromptVersion] = []
        for path in directory.glob("*.json"):
            identifier = path.stem
            if CONTENT_ID_PATTERN.fullmatch(identifier) is None:
                raise RegistryError(RegistryErrorCode.REGISTRY_CORRUPT)
            version = parse_prompt_version(path.read_bytes())
            if version.prompt_version_id != identifier:
                raise RegistryError(RegistryErrorCode.CONTENT_ID_MISMATCH)
            if prompt_id is None or version.prompt.descriptor.prompt_id == prompt_id:
                versions.append(version)
        return tuple(
            sorted(
                versions,
                key=lambda item: (
                    item.prompt.descriptor.prompt_id,
                    item.prompt.descriptor.version,
                    item.prompt_version_id,
                ),
            )
        )

    def _get_event(self, event_id: str) -> PromptActivation:
        identifier = require_content_id(event_id)
        try:
            raw = self._event_path(identifier).read_bytes()
        except FileNotFoundError:
            raise RegistryError(RegistryErrorCode.REGISTRY_CORRUPT) from None
        event = parse_prompt_activation(raw)
        if event.event_id != identifier:
            raise RegistryError(RegistryErrorCode.CONTENT_ID_MISMATCH)
        return event

    def _event_ids_for_prompt(self, prompt_id: str) -> set[str]:
        """Return every verified immutable event belonging to one prompt."""
        directory = self._root / "prompts" / "events"
        if not directory.exists():
            return set()
        event_ids: set[str] = set()
        for path in directory.glob("*.json"):
            identifier = path.stem
            if CONTENT_ID_PATTERN.fullmatch(identifier) is None:
                raise RegistryError(RegistryErrorCode.REGISTRY_CORRUPT)
            event = parse_prompt_activation(path.read_bytes())
            if event.event_id != identifier:
                raise RegistryError(RegistryErrorCode.CONTENT_ID_MISMATCH)
            if event.prompt_id == prompt_id:
                event_ids.add(identifier)
        return event_ids

    def _head_event_id(
        self,
        prompt_id: str,
        *,
        required: bool,
    ) -> str | None:
        if not valid_identifier(prompt_id):
            raise RegistryError(RegistryErrorCode.INVALID_INPUT)
        path = self._head_path(prompt_id)
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            if required:
                raise RegistryError(RegistryErrorCode.PROMPT_NOT_ACTIVE) from None
            return None
        record = exact_object(parse_json_bytes(raw), frozenset({"event_id"}))
        event_id = require_content_id(record["event_id"])
        expected = canonical_bytes(cast("JsonValue", {"event_id": event_id}))
        if expected != raw:
            raise RegistryError(RegistryErrorCode.REGISTRY_CORRUPT)
        return event_id

    def _append_activation(
        self,
        *,
        prompt_id: str,
        prompt_version_id: str,
        action: ActivationAction,
    ) -> PromptActivation:
        version = self.get(prompt_version_id)
        if version.prompt.descriptor.prompt_id != prompt_id:
            raise RegistryError(RegistryErrorCode.INVALID_INPUT)
        history = self.history(prompt_id)
        previous = None if not history else history[-1]
        previous_id = None if previous is None else previous.event_id
        event = PromptActivation.create(
            prompt_id=prompt_id,
            prompt_version_id=prompt_version_id,
            action=action,
            sequence=1 if previous is None else previous.sequence + 1,
            previous_event_id=previous_id,
        )
        write_immutable(self._event_path(event.event_id), event.canonical_bytes())
        write_mutable_atomic(
            self._head_path(prompt_id),
            canonical_bytes(cast("JsonValue", {"event_id": event.event_id})),
            event.event_id,
        )
        return event

    def activate(
        self,
        prompt_id: str,
        prompt_version_id: str,
    ) -> PromptActivation:
        """Append an activation and update only the future-facing head."""
        if not valid_identifier(prompt_id):
            raise RegistryError(RegistryErrorCode.INVALID_INPUT)
        with registry_lock(self._lock_path):
            return self._append_activation(
                prompt_id=prompt_id,
                prompt_version_id=prompt_version_id,
                action=ActivationAction.ACTIVATE,
            )

    def active(self, prompt_id: str) -> PromptVersion:
        """Resolve the current activation after verifying its complete history."""
        history = self.history(prompt_id)
        if not history:
            raise RegistryError(RegistryErrorCode.PROMPT_NOT_ACTIVE)
        return self.get(history[-1].prompt_version_id)

    def history(self, prompt_id: str) -> tuple[PromptActivation, ...]:
        """Traverse and verify one append-only activation chain."""
        event_ids = self._event_ids_for_prompt(prompt_id)
        event_id = self._head_event_id(prompt_id, required=False)
        if event_id is None:
            if event_ids:
                raise RegistryError(RegistryErrorCode.REGISTRY_CORRUPT)
            return ()
        reversed_history: list[PromptActivation] = []
        seen: set[str] = set()
        while event_id is not None:
            if event_id in seen:
                raise RegistryError(RegistryErrorCode.REGISTRY_CORRUPT)
            seen.add(event_id)
            event = self._get_event(event_id)
            if event.prompt_id != prompt_id:
                raise RegistryError(RegistryErrorCode.REGISTRY_CORRUPT)
            reversed_history.append(event)
            event_id = event.previous_event_id
        history = tuple(reversed(reversed_history))
        if (
            tuple(event.sequence for event in history)
            != tuple(range(1, len(history) + 1))
            or seen != event_ids
        ):
            raise RegistryError(RegistryErrorCode.REGISTRY_CORRUPT)
        return history

    def rollback(self, prompt_id: str) -> PromptActivation:
        """Append a new activation for the nearest prior distinct version."""
        if not valid_identifier(prompt_id):
            raise RegistryError(RegistryErrorCode.INVALID_INPUT)
        with registry_lock(self._lock_path):
            history = self.history(prompt_id)
            if not history:
                raise RegistryError(RegistryErrorCode.PROMPT_NOT_ACTIVE)
            current_id = history[-1].prompt_version_id
            target = next(
                (
                    event.prompt_version_id
                    for event in reversed(history[:-1])
                    if event.prompt_version_id != current_id
                ),
                None,
            )
            if target is None:
                raise RegistryError(RegistryErrorCode.NO_ROLLBACK_TARGET)
            return self._append_activation(
                prompt_id=prompt_id,
                prompt_version_id=target,
                action=ActivationAction.ROLLBACK,
            )


__all__ = [
    "PROMPT_ACTIVATION_SCHEMA_VERSION",
    "PROMPT_VERSION_SCHEMA_VERSION",
    "ActivationAction",
    "PromptActivation",
    "PromptRegistry",
    "PromptVersion",
    "parse_prompt_activation",
    "parse_prompt_version",
]
