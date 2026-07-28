"""Adversarial sentinel and redaction tests for credential artifacts."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from dataclasses import FrozenInstanceError
from datetime import UTC, datetime
from typing import cast

import pytest

from agentbench.credentials import RedactedArtifact, SecretRedactor

SENTINELS = (
    "T09-company-sentinel",
    "T09-user-sentinel",
    "T09-password-sentinel",
)


class HostileMapping(Mapping[str, object]):
    """Mapping whose iteration must not escape the redaction boundary."""

    def __getitem__(self, key: str) -> object:
        """Refuse all reads."""
        raise RuntimeError(SENTINELS[2])

    def __iter__(self) -> Iterator[str]:
        """Leak-like failure during structural traversal."""
        raise RuntimeError(SENTINELS[2])

    def __len__(self) -> int:
        """Expose a nominal mapping length."""
        return 1


class HostileObject:
    """Unknown object whose repr must never be called."""

    def __repr__(self) -> str:
        """Fail if a serializer tries to reflect the object."""
        raise RuntimeError(SENTINELS[2])


def _assert_no_sentinels(serialized: str) -> None:
    for sentinel in SENTINELS:
        assert sentinel not in serialized


def test_structural_and_value_redaction_covers_all_artifact_classes() -> None:
    """Prompts, events, screenshot metadata, reports, and exports are all safe."""
    company, username, password = SENTINELS
    artifact_source = {
        "prompt": f"login {company} as {username} using {password}",
        "tool_events": [
            {
                "action": "fill_secret",
                "secretHandle": password,
                "detail": f"password={password}",
            }
        ],
        "screenshot_metadata": {
            "page": "login",
            "accessToken": username,
            "x-api-key": company,
        },
        "exception": {
            "clientSecret": password,
            "message": f"provider failed: {password}",
        },
        "report": {
            "user.password": password,
            "nested": [{"cookie": company}, {"authorization": username}],
        },
        "exported_summary": {
            "credential": {"company": company, "username": username},
            "note": f"{company}/{username}/{password}",
        },
    }
    artifact = SecretRedactor(SENTINELS).redact_artifact(artifact_source)
    parsed = json.loads(artifact.to_json())

    _assert_no_sentinels(artifact.to_json())
    assert parsed["tool_events"][0]["secretHandle"] == "[REDACTED]"
    assert parsed["screenshot_metadata"]["accessToken"] == "[REDACTED]"
    assert parsed["screenshot_metadata"]["x-api-key"] == "[REDACTED]"
    assert parsed["exception"]["clientSecret"] == "[REDACTED]"
    assert parsed["report"]["user.password"] == "[REDACTED]"
    assert parsed["exported_summary"]["credential"] == "[REDACTED]"


@pytest.mark.parametrize(
    "key",
    [
        "accessToken",
        "clientSecret",
        "x-api-key",
        "user.password",
        "auth.cookie",
        "refresh-token",
        "SECRET_VALUE",
        "captcha response",
    ],
)
def test_structural_key_variants_are_redacted_without_known_values(key: str) -> None:
    """Case and separator variants are structurally sensitive."""
    artifact = SecretRedactor(()).redact_artifact({key: "unknown-sensitive-value"})

    assert json.loads(artifact.to_json())[key] == "[REDACTED]"
    assert "unknown-sensitive-value" not in artifact.to_json()


def test_binary_nonfinite_and_unknown_values_have_stable_safe_placeholders() -> None:
    """Unsafe JSON values never trigger value reflection or an exception leak."""
    redactor = SecretRedactor(SENTINELS)
    artifact = redactor.redact_artifact(
        {
            "binary": SENTINELS[2].encode(),
            "nan": float("nan"),
            "positive_infinity": float("inf"),
            "object": HostileObject(),
        }
    )

    _assert_no_sentinels(artifact.to_json())
    assert json.loads(artifact.to_json()) == {
        "binary": "[REDACTED_BINARY]",
        "nan": "[UNSERIALIZABLE]",
        "object": "[UNSERIALIZABLE]",
        "positive_infinity": "[UNSERIALIZABLE]",
    }


def test_hostile_mapping_and_exception_fail_to_constant_artifacts() -> None:
    """Traversal and provider errors collapse without repr or message access."""
    redactor = SecretRedactor(SENTINELS)
    hostile = redactor.redact_artifact(cast("Mapping[str, object]", HostileMapping()))
    exception = redactor.redact_exception(RuntimeError(SENTINELS[2]))

    assert hostile.to_json() == '"[UNSERIALIZABLE]"'
    _assert_no_sentinels(exception.to_json())
    assert json.loads(exception.to_json()) == {
        "error_type": "provider_failure",
        "message": "[REDACTED]",
    }
    _assert_no_sentinels(repr(redactor))


def test_non_string_mapping_keys_fail_without_reflecting_them() -> None:
    """Untrusted mapping keys are never coerced through str or repr."""
    artifact = SecretRedactor(SENTINELS).redact_artifact(
        cast("Mapping[str, object]", {HostileObject(): SENTINELS[2]})
    )

    assert artifact.to_json() == '"[UNSERIALIZABLE]"'
    _assert_no_sentinels(artifact.to_json())


def test_redacted_artifact_requires_canonical_json_and_is_frozen() -> None:
    """Artifacts have one deterministic serialization and immutable storage."""
    artifact = RedactedArtifact('{"a":1,"b":2}')

    with pytest.raises(ValueError, match=r"credential\.invalid_contract"):
        RedactedArtifact('{"b":2, "a":1}')
    with pytest.raises(FrozenInstanceError):
        artifact.json_text = "{}"  # type: ignore[misc]

    assert artifact.to_json() == '{"a":1,"b":2}'


def test_sentinel_scan_over_combined_exported_artifacts_and_errors() -> None:
    """A final aggregate scan catches secret reappearance across output paths."""
    redactor = SecretRedactor(SENTINELS)
    artifacts = (
        redactor.redact_artifact({"prompt": SENTINELS[0]}),
        redactor.redact_artifact({"events": [SENTINELS[1]]}),
        redactor.redact_artifact({"screenshot": {"token": SENTINELS[2]}}),
        redactor.redact_exception(ValueError("/".join(SENTINELS))),
        redactor.redact_artifact({"report": f"password={SENTINELS[2]}"}),
        redactor.redact_artifact({"summary": list(SENTINELS)}),
    )
    combined = json.dumps(
        {
            "generated_at": datetime(2026, 8, 1, tzinfo=UTC).isoformat(),
            "artifacts": [json.loads(item.to_json()) for item in artifacts],
        },
        sort_keys=True,
    )

    _assert_no_sentinels(combined)
