"""Strict model identity, digest, settings, and extension contract tests."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from typing import cast

import pytest

from agentbench.model_contract import (
    DigestAlgorithm,
    DigestUnavailableReason,
    FrozenJsonObject,
    FrozenJsonValue,
    GenerationSettings,
    ModelContractError,
    ModelContractErrorCode,
    ModelDescriptor,
    ModelDigest,
    freeze_extensions,
)

DIGEST = "a" * 64
RUNTIME_TRUE: object = True
TRUE_AS_INT = cast("int", RUNTIME_TRUE)
TRUE_AS_FLOAT = cast("float", RUNTIME_TRUE)
TRUE_AS_OPTIONAL_INT = cast("int | None", RUNTIME_TRUE)


def test_model_descriptor_normalizes_identity_digest_and_extensions() -> None:
    """External strings normalize once and nested inputs are deeply copied."""
    extensions: dict[str, object] = {
        "ollama.runtime": {
            "devices": ["cpu"],
            "options": {"num_ctx": 4096},
        }
    }
    descriptor = ModelDescriptor.normalize(
        provider=" OLLAMA ",
        model_id=" qwen3:8b ",
        display_name=" Qwen 3 ",
        digest=f"SHA256:{DIGEST.upper()}",
        extensions=extensions,
    )
    cast(
        "list[str]", cast("dict[str, object]", extensions["ollama.runtime"])["devices"]
    )[0] = "gpu"

    assert descriptor.provider == "ollama"
    assert descriptor.model_id == "qwen3:8b"
    assert descriptor.display_name == "Qwen 3"
    assert descriptor.digest == ModelDigest(DigestAlgorithm.SHA256, DIGEST)
    assert descriptor.digest_unavailable is None
    assert descriptor.extensions.to_json_value() == {
        "ollama.runtime": {
            "devices": ["cpu"],
            "options": {"num_ctx": 4096},
        }
    }
    assert descriptor.to_public_dict()["digest"] == f"sha256:{DIGEST}"


def test_digest_unavailable_is_explicit_and_serialized() -> None:
    """A missing immutable digest always carries a typed reason."""
    descriptor = ModelDescriptor.normalize(
        provider="remote",
        model_id="mutable-alias",
        digest_unavailable=DigestUnavailableReason.REMOTE_MUTABLE_ALIAS,
    )

    assert descriptor.digest is None
    assert descriptor.to_public_dict()["digest_unavailable"] == "remote_mutable_alias"


@pytest.mark.parametrize(
    ("digest", "unavailable"),
    [
        (None, None),
        (
            ModelDigest(DigestAlgorithm.SHA256, DIGEST),
            DigestUnavailableReason.NOT_APPLICABLE,
        ),
    ],
)
def test_descriptor_requires_exactly_one_digest_disposition(
    digest: ModelDigest | None,
    unavailable: DigestUnavailableReason | None,
) -> None:
    """Both absent and both present fail with one stable policy code."""
    with pytest.raises(ModelContractError) as raised:
        ModelDescriptor(
            provider="provider",
            model_id="model",
            display_name="Model",
            digest=digest,
            digest_unavailable=unavailable,
        )
    assert raised.value.reason_code is ModelContractErrorCode.INVALID_DIGEST_POLICY


@pytest.mark.parametrize(
    "digest",
    [
        "",
        DIGEST,
        f"md5:{DIGEST}",
        "sha256:ABC",
        "sha256:" + ("0" * 63),
        cast("str", 42),
    ],
)
def test_normalize_rejects_noncanonical_digest_without_raw_exceptions(
    digest: str,
) -> None:
    """Every malformed digest becomes the same stable boundary error."""
    with pytest.raises(ModelContractError) as raised:
        ModelDescriptor.normalize(
            provider="provider",
            model_id="model",
            digest=digest,
        )
    assert raised.value.reason_code is ModelContractErrorCode.INVALID_DIGEST


@pytest.mark.parametrize(
    ("provider", "model_id", "display_name"),
    [
        ("Bad Provider", "model", "Model"),
        ("provider", "", "Model"),
        ("provider", "model\nid", "Model"),
        (cast("str", 1), "model", "Model"),
        ("provider", cast("str", []), "Model"),
        ("provider", "model", cast("str | None", [])),
        ("provider", "model", " "),
        ("provider", "model", "bad\rname"),
        ("provider", "model", "bad\x00name"),
        ("provider", "model", "x" * 1_025),
    ],
)
def test_model_identity_runtime_inputs_fail_stably(
    provider: str,
    model_id: str,
    display_name: str | None,
) -> None:
    """Runtime annotation impostors never leak AttributeError from normalize."""
    with pytest.raises(ModelContractError) as raised:
        ModelDescriptor.normalize(
            provider=provider,
            model_id=model_id,
            display_name=display_name,
            digest=f"sha256:{DIGEST}",
        )
    assert raised.value.reason_code is ModelContractErrorCode.INVALID_IDENTIFIER


def test_generation_settings_are_canonical_and_fingerprinted() -> None:
    """Equivalent provider settings serialize and hash deterministically."""
    first = GenerationSettings.create(
        temperature=0.25,
        top_p=0.9,
        max_output_tokens=512,
        seed=7,
        stop_sequences=("END",),
        extensions={
            "ollama.options": {"num_ctx": 8192},
            "provider.mode": "deterministic",
        },
    )
    second = GenerationSettings.create(
        temperature=0.25,
        top_p=0.9,
        max_output_tokens=512,
        seed=7,
        stop_sequences=("END",),
        extensions={
            "provider.mode": "deterministic",
            "ollama.options": {"num_ctx": 8192},
        },
    )

    assert first == second
    assert first.to_canonical_json() == second.to_canonical_json()
    assert first.fingerprint == second.fingerprint
    assert json.loads(first.to_canonical_json())["extensions"] == {
        "ollama.options": {"num_ctx": 8192},
        "provider.mode": "deterministic",
    }


@pytest.mark.parametrize(
    "settings",
    [
        {"temperature": -0.1},
        {"temperature": 2.1},
        {"temperature": float("nan")},
        {"temperature": TRUE_AS_FLOAT},
        {"top_p": 0},
        {"top_p": float("inf")},
        {"max_output_tokens": 0},
        {"max_output_tokens": TRUE_AS_INT},
        {"seed": TRUE_AS_OPTIONAL_INT},
        {"stop_sequences": cast("tuple[str, ...]", ["END"])},
        {"stop_sequences": ("END", "END")},
        {"stop_sequences": ("bad\nstop",)},
        {"extensions": cast("FrozenJsonObject", {})},
    ],
)
def test_generation_settings_reject_invalid_runtime_values(
    settings: dict[str, object],
) -> None:
    """Provider settings never coerce booleans, containers, or non-finite values."""
    with pytest.raises(ModelContractError) as raised:
        GenerationSettings(**settings)  # type: ignore[arg-type]
    assert (
        raised.value.reason_code is ModelContractErrorCode.INVALID_GENERATION_SETTINGS
    )


@pytest.mark.parametrize(
    "extensions",
    [
        {"not_namespaced": 1},
        {"bad.\nkey": 1},
        {f"a.{'b' * 300}": 1},
        {cast("str", 1): "value"},
        {"provider.value": float("nan")},
        {"provider.value": object()},
        {"provider.value": "bad\nvalue"},
        {"provider.value": "x" * 65_537},
        {"provider.value": {cast("str", 1): "nested"}},
        {"provider.value": {"nested\nkey": "value"}},
    ],
)
def test_extension_keys_and_values_fail_closed(
    extensions: dict[str, object],
) -> None:
    """Top-level namespaces and all nested JSON strings are bounded and safe."""
    with pytest.raises(ModelContractError) as raised:
        freeze_extensions(extensions)
    assert raised.value.reason_code is ModelContractErrorCode.INVALID_EXTENSION


def test_cyclic_and_excessively_deep_extensions_have_stable_errors() -> None:
    """Recursive attacker-controlled inputs cannot recurse indefinitely."""
    cyclic_dict: dict[str, object] = {}
    cyclic_dict["provider.value"] = cyclic_dict
    with pytest.raises(ModelContractError) as cyclic:
        freeze_extensions(cyclic_dict)
    assert cyclic.value.reason_code is ModelContractErrorCode.CYCLIC_EXTENSION

    nested: object = "leaf"
    for _ in range(22):
        nested = [nested]
    with pytest.raises(ModelContractError) as deep:
        freeze_extensions({"provider.value": nested})
    assert deep.value.reason_code is ModelContractErrorCode.INVALID_EXTENSION


class MaliciousMapping(Mapping[str, object]):
    """A mapping impostor whose methods must never be invoked."""

    def __getitem__(self, key: str) -> object:
        """Fail if the boundary invokes attacker-controlled lookup."""
        raise AssertionError(key)

    def __iter__(self) -> Iterator[str]:
        """Fail if the boundary invokes attacker-controlled iteration."""
        raise AssertionError

    def __len__(self) -> int:
        """Report empty without exposing an iterator."""
        return 0


class ListImpostor(list[object]):
    """A list subclass rejected before attacker-controlled iteration."""

    def __iter__(self) -> Iterator[object]:
        """Fail if a subclass is accepted as a built-in list."""
        raise AssertionError


@pytest.mark.parametrize(
    "extensions",
    [
        MaliciousMapping(),
        {"provider.value": ListImpostor()},
    ],
)
def test_custom_runtime_containers_are_rejected_without_invocation(
    extensions: Mapping[str, object],
) -> None:
    """Only copied built-in dict/list/tuple containers cross the boundary."""
    with pytest.raises(ModelContractError) as raised:
        freeze_extensions(extensions)
    assert raised.value.reason_code is ModelContractErrorCode.INVALID_EXTENSION


@pytest.mark.parametrize(
    "items",
    [
        cast("tuple[tuple[str, object], ...]", ((),)),
        cast("tuple[tuple[str, object], ...]", (("a",),)),
        cast("tuple[tuple[str, object], ...]", ((1, "value"),)),
        cast("tuple[tuple[str, object], ...]", (("b", 1), ("a", 2))),
        cast("tuple[tuple[str, object], ...]", (("a", 1), ("a", 2))),
        cast("tuple[tuple[str, object], ...]", (("a", object()),)),
        cast("tuple[tuple[str, object], ...]", [["a", 1]]),
    ],
)
def test_frozen_json_object_checks_shape_before_unpacking(
    items: tuple[tuple[str, object], ...],
) -> None:
    """Malformed runtime tuples become stable errors rather than raw unpacking."""
    with pytest.raises(ModelContractError) as raised:
        FrozenJsonObject(cast("tuple[tuple[str, FrozenJsonValue], ...]", items))
    assert raised.value.reason_code is ModelContractErrorCode.INVALID_EXTENSION


def test_thawed_extension_results_do_not_mutate_frozen_state() -> None:
    """Every public JSON projection is a fresh mutable copy."""
    frozen = freeze_extensions({"provider.value": {"nested": ["original"]}})
    first = frozen.to_json_value()
    nested = cast("dict[str, object]", first["provider.value"])
    cast("list[str]", nested["nested"])[0] = "changed"

    assert frozen.to_json_value() == {"provider.value": {"nested": ["original"]}}


@pytest.mark.parametrize(
    "display_name",
    [
        "noncanonical ",
        "bad\nname",
        "bad\rname",
        "bad\x00name",
        "x" * 1_025,
    ],
)
def test_direct_model_descriptor_requires_bounded_canonical_display_name(
    display_name: str,
) -> None:
    """Direct construction enforces the same stored display-name invariant."""
    with pytest.raises(ModelContractError) as raised:
        ModelDescriptor(
            provider="provider",
            model_id="model",
            display_name=display_name,
            digest=ModelDigest(DigestAlgorithm.SHA256, DIGEST),
            digest_unavailable=None,
        )
    assert raised.value.reason_code is ModelContractErrorCode.INVALID_IDENTIFIER
