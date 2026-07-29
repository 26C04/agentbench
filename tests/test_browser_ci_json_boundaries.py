"""Strict bounded JSON regression tests for browser CI evidence inputs."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from agentbench.browser_ci import (
    BrowserCiConfigurationError,
    BrowserRuntimeLock,
    compare_logical_outcomes,
    expected_public_browser_outcomes,
    logical_outcome_document,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    "content",
    [
        (
            b'{"schema_version":1,"schema_version":1,'
            b'"playwright_python":"1.61.0","chromium_revision":"1228",'
            b'"chromium_version":"149.0.7827.55"}'
        ),
        (
            b'{"schema_version":NaN,"playwright_python":"1.61.0",'
            b'"chromium_revision":"1228","chromium_version":"149.0.7827.55"}'
        ),
        b"\xff",
        b" " * 20_000,
    ],
    ids=["duplicate", "nonfinite", "invalid_utf8", "oversized"],
)
def test_browser_lock_rejects_duplicate_nonfinite_invalid_and_oversized_json(
    content: bytes,
    tmp_path: Path,
) -> None:
    """Every hostile lock encoding becomes one value-safe configuration error."""
    path = tmp_path / "browser-lock.json"
    path.write_bytes(content)

    with pytest.raises(BrowserCiConfigurationError):
        BrowserRuntimeLock.read(path)


@pytest.mark.parametrize(
    "content",
    [
        b'{"schema_version":1,"schema_version":1,"outcomes":[]}',
        b'{"schema_version":true,"outcomes":[]}',
        b'{"schema_version":1,"outcomes":[{"value":NaN}]}',
        b"\xff",
        b" " * 1_100_000,
    ],
    ids=["duplicate", "boolean_schema", "nonfinite", "invalid_utf8", "oversized"],
)
def test_logical_evidence_rejects_duplicate_nonfinite_invalid_and_oversized_json(
    content: bytes,
    tmp_path: Path,
) -> None:
    """Cross-OS comparison never accepts ambiguous or unbounded evidence."""
    hostile = tmp_path / "hostile.json"
    valid = tmp_path / "valid.json"
    hostile.write_bytes(content)
    valid.write_bytes(logical_outcome_document(expected_public_browser_outcomes()))

    with pytest.raises(BrowserCiConfigurationError):
        compare_logical_outcomes((hostile, valid))


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")],
    ids=["nan", "positive_infinity", "negative_infinity"],
)
def test_logical_document_rejects_nonfinite_values(value: float) -> None:
    """Generated evidence fails closed before JSON serialization."""
    with pytest.raises(BrowserCiConfigurationError):
        logical_outcome_document(
            (
                {
                    "profile": "a",
                    "scenario": "success",
                    "outcome": value,
                    "mutations": 2,
                },
            )
        )


def test_strict_json_round_trip_remains_compatible(tmp_path: Path) -> None:
    """The canonical lock and logical documents remain accepted."""
    lock = BrowserRuntimeLock(
        playwright_python="1.61.0",
        chromium_revision="1228",
        chromium_version="149.0.7827.55",
    )
    lock_path = tmp_path / "browser-lock.json"
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    lock_path.write_text(json.dumps(lock.to_json_value()), encoding="utf-8")
    logical = logical_outcome_document(expected_public_browser_outcomes())
    first.write_bytes(logical)
    second.write_bytes(logical)

    assert BrowserRuntimeLock.read(lock_path) == lock
    compare_logical_outcomes((first, second))
