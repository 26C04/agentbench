"""Content-addressed model and prompt registry tests."""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError, replace
from typing import TYPE_CHECKING, cast

import pytest

from agentbench.agent_contract import PublicPrompt
from agentbench.model_contract import GenerationSettings, ModelDescriptor
from agentbench.model_registry import (
    ModelProbeResult,
    ModelRegistration,
    ModelRegistry,
    parse_model_registration,
    probe_model,
)
from agentbench.prompt_registry import (
    ActivationAction,
    PromptRegistry,
    PromptVersion,
    parse_prompt_activation,
    parse_prompt_version,
)
from agentbench.registry_storage import RegistryError, RegistryErrorCode

if TYPE_CHECKING:
    from pathlib import Path


MODEL_DIGEST = "a" * 64
RUNTIME_TRUE: object = True
TRUE_AS_INT = cast("int", RUNTIME_TRUE)


def make_registration(
    *,
    model_id: str = "model-a",
    seed: int = 7,
) -> ModelRegistration:
    """Build one deterministic immutable model record."""
    return ModelRegistration.create(
        ModelDescriptor.normalize(
            provider="local",
            model_id=model_id,
            display_name=model_id.upper(),
            digest=f"sha256:{MODEL_DIGEST}",
            extensions={"local.runtime": "test"},
        ),
        GenerationSettings.create(
            seed=seed,
            extensions={"local.mode": "deterministic"},
        ),
    )


def make_prompt(
    version: str,
    content: str,
    *,
    prompt_id: str = "common",
) -> PublicPrompt:
    """Build one T10 digest-bound public prompt."""
    return PublicPrompt.create(
        prompt_id=prompt_id,
        version=version,
        content=content,
    )


class FakeProbe:
    """Provider-free model probe used by service and CLI tests."""

    def __init__(self, registration: ModelRegistration) -> None:
        """Store the expected provider-neutral probe output."""
        self.registration = registration
        self.calls: list[tuple[str, str]] = []

    def probe(self, provider: str, model_id: str) -> ModelProbeResult:
        """Record one call and return immutable model metadata."""
        self.calls.append((provider, model_id))
        return ModelProbeResult(
            self.registration.descriptor,
            self.registration.generation_settings,
        )


class ExplodingProbe:
    """Probe whose provider exception must never be reflected."""

    def probe(self, provider: str, model_id: str) -> ModelProbeResult:
        """Raise provider-specific text at the seam."""
        del provider, model_id
        message = "provider-secret-failure"
        raise RuntimeError(message)


class WrongIdentityProbe:
    """Probe that returns valid metadata for a different requested model."""

    def probe(self, provider: str, model_id: str) -> ModelProbeResult:
        """Return a mismatched record."""
        del provider, model_id
        registration = make_registration(model_id="different")
        return ModelProbeResult(
            registration.descriptor,
            registration.generation_settings,
        )


def test_model_registration_is_content_addressed_and_settings_sensitive() -> None:
    """Equivalent records match while one setting change changes identity."""
    first = make_registration()
    second = make_registration()
    changed = make_registration(seed=8)

    assert first == second
    assert first.registration_id == second.registration_id
    assert first.canonical_bytes() == second.canonical_bytes()
    assert changed.registration_id != first.registration_id
    assert parse_model_registration(first.canonical_bytes()) == first
    with pytest.raises(FrozenInstanceError):
        first.registration_id = "b" * 64  # type: ignore[misc]


def test_model_probe_normalizes_failure_and_checks_requested_identity() -> None:
    """The service accepts exact results and hides provider exceptions."""
    registration = make_registration()
    probe = FakeProbe(registration)

    assert probe_model(probe, provider="local", model_id="model-a") == registration
    assert probe.calls == [("local", "model-a")]

    with pytest.raises(RegistryError) as unavailable:
        probe_model(None, provider="local", model_id="model-a")
    assert unavailable.value.reason_code is RegistryErrorCode.MODEL_PROBE_UNAVAILABLE

    with pytest.raises(RegistryError) as failed:
        probe_model(ExplodingProbe(), provider="local", model_id="model-a")
    assert failed.value.reason_code is RegistryErrorCode.MODEL_PROBE_FAILED
    assert "provider-secret" not in str(failed.value)

    with pytest.raises(RegistryError) as mismatch:
        probe_model(WrongIdentityProbe(), provider="local", model_id="model-a")
    assert mismatch.value.reason_code is RegistryErrorCode.MODEL_PROBE_MISMATCH


@pytest.mark.parametrize(
    ("provider", "model_id"),
    [
        ("Bad Provider", "model-a"),
        ("local", " model-a"),
        ("local", "bad\nmodel"),
        (cast("str", 1), "model-a"),
    ],
)
def test_probe_rejects_invalid_runtime_identity(
    provider: str,
    model_id: str,
) -> None:
    """Invalid requests fail before a provider is invoked."""
    probe = FakeProbe(make_registration())
    with pytest.raises(RegistryError) as raised:
        probe_model(probe, provider=provider, model_id=model_id)
    assert raised.value.reason_code is RegistryErrorCode.INVALID_INPUT
    assert not probe.calls


def test_model_registry_is_idempotent_deterministic_and_detects_corruption(
    tmp_path: Path,
) -> None:
    """Registration never overwrites bytes and list/get verify addresses."""
    registry = ModelRegistry(tmp_path)
    second = make_registration(model_id="model-b")
    first = make_registration()

    assert registry.list() == ()
    assert registry.register(first) == first
    assert registry.register(first) == first
    registry.register(second)
    assert registry.get(first.registration_id) == first
    assert tuple(item.registration_id for item in registry.list()) == tuple(
        sorted((first.registration_id, second.registration_id))
    )

    path = tmp_path / "models" / "objects" / f"{first.registration_id}.json"
    path.write_bytes(b"{}\n")
    with pytest.raises(RegistryError) as raised:
        registry.register(first)
    assert raised.value.reason_code is RegistryErrorCode.IMMUTABLE_CONFLICT


def test_model_record_parser_rejects_noncanonical_and_forged_records() -> None:
    """Stored bytes must be strict canonical JSON with a valid content ID."""
    registration = make_registration()
    noncanonical = json.dumps(registration.to_json_value()).encode()
    with pytest.raises(RegistryError) as noncanonical_error:
        parse_model_registration(noncanonical)
    assert noncanonical_error.value.reason_code is RegistryErrorCode.REGISTRY_CORRUPT

    forged = registration.canonical_bytes().replace(
        registration.registration_id.encode(),
        ("b" * 64).encode(),
    )
    with pytest.raises(RegistryError) as forged_error:
        parse_model_registration(forged)
    assert forged_error.value.reason_code is RegistryErrorCode.CONTENT_ID_MISMATCH

    duplicate = b'{"schema_version":1,"schema_version":1}\n'
    with pytest.raises(RegistryError) as duplicate_error:
        parse_model_registration(duplicate)
    assert duplicate_error.value.reason_code is RegistryErrorCode.REGISTRY_CORRUPT


def test_prompt_versions_are_content_addressed_and_semver_is_immutable(
    tmp_path: Path,
) -> None:
    """Prompt add is idempotent but semantic-version reuse cannot fork."""
    registry = PromptRegistry(tmp_path)
    first = registry.add(make_prompt("1.0.0", "first"))
    same = registry.add(make_prompt("1.0.0", "first"))
    second = registry.add(make_prompt("1.0.1", "second"))

    assert first == same
    assert first.prompt_version_id != second.prompt_version_id
    assert registry.get(first.prompt_version_id) == first
    assert registry.list("common") == (first, second)
    assert all("content" not in summary for summary in [first.to_summary()])

    with pytest.raises(RegistryError) as conflict:
        registry.add(make_prompt("1.0.0", "different"))
    assert conflict.value.reason_code is RegistryErrorCode.IMMUTABLE_CONFLICT


def test_activation_and_rollback_append_history_without_mutating_records(
    tmp_path: Path,
) -> None:
    """Rollback changes only the future-facing head and preserves provenance."""
    registry = PromptRegistry(tmp_path)
    first = registry.add(make_prompt("1.0.0", "first"))
    second = registry.add(make_prompt("1.0.1", "second"))
    first_path = tmp_path / "prompts" / "objects" / f"{first.prompt_version_id}.json"
    first_bytes = first_path.read_bytes()

    activated_first = registry.activate("common", first.prompt_version_id)
    activated_second = registry.activate("common", second.prompt_version_id)
    rolled_back = registry.rollback("common")

    assert activated_first.sequence == 1
    assert activated_second.previous_event_id == activated_first.event_id
    assert rolled_back.action is ActivationAction.ROLLBACK
    assert rolled_back.sequence == 3
    assert rolled_back.prompt_version_id == first.prompt_version_id
    assert registry.active("common") == first
    assert registry.history("common") == (
        activated_first,
        activated_second,
        rolled_back,
    )
    assert first_path.read_bytes() == first_bytes
    assert parse_prompt_activation(rolled_back.canonical_bytes()) == rolled_back


def test_activation_rejects_cross_prompt_and_missing_rollback_target(
    tmp_path: Path,
) -> None:
    """Prompt heads cannot point across IDs and rollback needs a prior version."""
    registry = PromptRegistry(tmp_path)
    common = registry.add(make_prompt("1.0.0", "common"))
    other = registry.add(make_prompt("1.0.0", "other", prompt_id="other"))

    with pytest.raises(RegistryError) as cross_prompt:
        registry.activate("common", other.prompt_version_id)
    assert cross_prompt.value.reason_code is RegistryErrorCode.INVALID_INPUT

    registry.activate("common", common.prompt_version_id)
    with pytest.raises(RegistryError) as rollback:
        registry.rollback("common")
    assert rollback.value.reason_code is RegistryErrorCode.NO_ROLLBACK_TARGET

    with pytest.raises(RegistryError) as inactive:
        registry.active("other")
    assert inactive.value.reason_code is RegistryErrorCode.PROMPT_NOT_ACTIVE


def test_prompt_storage_lock_and_corrupt_head_fail_closed(tmp_path: Path) -> None:
    """Concurrent mutation and noncanonical mutable pointers are rejected."""
    registry = PromptRegistry(tmp_path)
    lock_path = tmp_path / "prompts" / ".lock"
    lock_path.parent.mkdir(parents=True)
    lock_path.write_text("held", encoding="utf-8")
    with pytest.raises(RegistryError) as locked:
        registry.add(make_prompt("1.0.0", "first"))
    assert locked.value.reason_code is RegistryErrorCode.REGISTRY_LOCKED
    lock_path.unlink()

    version = registry.add(make_prompt("1.0.0", "first"))
    registry.activate("common", version.prompt_version_id)
    head = tmp_path / "prompts" / "heads" / "common.json"
    head.write_text(json.dumps({"event_id": registry.history("common")[-1].event_id}))
    with pytest.raises(RegistryError) as corrupt:
        registry.active("common")
    assert corrupt.value.reason_code is RegistryErrorCode.REGISTRY_CORRUPT


def test_prompt_parsers_reject_forged_and_runtime_impostor_records() -> None:
    """Prompt records and activation IDs are verified before use."""
    version = PromptVersion.create(make_prompt("1.0.0", "first"))
    assert parse_prompt_version(version.canonical_bytes()) == version

    with pytest.raises(RegistryError) as forged:
        PromptVersion(
            version.prompt,
            "b" * 64,
        )
    assert forged.value.reason_code is RegistryErrorCode.CONTENT_ID_MISMATCH

    with pytest.raises(RegistryError) as invalid:
        replace(version, schema_version=TRUE_AS_INT)
    assert invalid.value.reason_code is RegistryErrorCode.INVALID_RECORD


def test_prompt_history_rejects_valid_old_head_with_orphaned_new_event(
    tmp_path: Path,
) -> None:
    """Repointing a head to an old event cannot hide later immutable history."""
    registry = PromptRegistry(tmp_path)
    first = registry.add(make_prompt("1.0.0", "first"))
    second = registry.add(make_prompt("1.0.1", "second"))
    other = registry.add(make_prompt("1.0.0", "other", prompt_id="other"))
    activated_first = registry.activate("common", first.prompt_version_id)
    registry.activate("common", second.prompt_version_id)
    registry.activate("other", other.prompt_version_id)
    assert len(registry.history("common")) == 2

    head = tmp_path / "prompts" / "heads" / "common.json"
    head.write_bytes(f'{{"event_id":"{activated_first.event_id}"}}\n'.encode())

    with pytest.raises(RegistryError) as active:
        registry.active("common")
    assert active.value.reason_code is RegistryErrorCode.REGISTRY_CORRUPT
    with pytest.raises(RegistryError) as truncated:
        registry.history("common")
    assert truncated.value.reason_code is RegistryErrorCode.REGISTRY_CORRUPT
