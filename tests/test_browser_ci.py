"""Pure tests for deterministic browser CI evidence and privacy boundaries."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from agentbench.browser_ci import (
    BrowserCiConfigurationError,
    BrowserRuntimeLock,
    DirectoryBrowserFailureEvidenceSink,
    compare_logical_outcomes,
    expected_public_browser_outcomes,
    failure_artifact_id,
    logical_outcome_document,
    sanitized_browser_trace,
)
from agentbench.browser_contract import (
    BrowserAction,
    BrowserEventKind,
    BrowserToolEvent,
)

if TYPE_CHECKING:
    from pathlib import Path

_CREDENTIAL_SENTINEL = "credential-sentinel-value"
_BUSINESS_SENTINEL = "business-sentinel-value"
_EXCEPTION_SENTINEL = "exception-sentinel-value"


def event() -> BrowserToolEvent:
    """Build one normalized value-free T08 event."""
    return BrowserToolEvent(
        sequence=1,
        kind=BrowserEventKind.DISPATCH_FAILED,
        action=BrowserAction.FILL_SECRET,
        action_signature=f"fill_secret:{'a' * 64}",
        detail_code="browser.adapter_failure",
    )


def test_browser_lock_is_strict_and_round_trips(tmp_path: Path) -> None:
    """Only the exact version/revision schema is accepted."""
    lock_path = tmp_path / "browser-lock.json"
    lock_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "playwright_python": "1.61.0",
                "chromium_revision": "1228",
                "chromium_version": "149.0.7827.55",
            }
        ),
        encoding="utf-8",
    )

    lock = BrowserRuntimeLock.read(lock_path)

    assert lock.chromium_revision == "1228"
    assert lock.to_json_value()["playwright_python"] == "1.61.0"
    with pytest.raises(BrowserCiConfigurationError):
        BrowserRuntimeLock.from_json(
            {
                **lock.to_json_value(),
                "chromium_revision": 1228,
            }
        )


def test_failure_trace_contains_no_raw_sensitive_or_exception_values() -> None:
    """T15 receives only safe T08 fields, never raw failure-side strings."""
    content = sanitized_browser_trace(
        (event(),),
        forbidden_sentinels=(
            _CREDENTIAL_SENTINEL,
            _BUSINESS_SENTINEL,
            _EXCEPTION_SENTINEL,
        ),
    )

    assert _CREDENTIAL_SENTINEL.encode() not in content
    assert _BUSINESS_SENTINEL.encode() not in content
    assert _EXCEPTION_SENTINEL.encode() not in content
    assert json.loads(content)["events"][0]["detail_code"] == (
        "browser.adapter_failure"
    )


def test_failure_sink_is_append_only_and_rejects_non_png(tmp_path: Path) -> None:
    """Ephemeral CI files cannot replace earlier evidence or spoof screenshots."""
    sink = DirectoryBrowserFailureEvidenceSink(tmp_path)
    artifact_id = failure_artifact_id("node-id")
    trace = sanitized_browser_trace(
        (event(),),
        forbidden_sentinels=(_CREDENTIAL_SENTINEL,),
    )

    sink.write_sanitized_trace(artifact_id, trace)

    with pytest.raises(FileExistsError):
        sink.write_sanitized_trace(artifact_id, trace)
    with pytest.raises(BrowserCiConfigurationError):
        sink.write_masked_screenshot(artifact_id, b"not a PNG")


def test_logical_outcomes_ignore_order_but_reject_incomplete_suite(
    tmp_path: Path,
) -> None:
    """Canonical OS comparison accepts order only and requires the whole suite."""
    ubuntu = tmp_path / "ubuntu.json"
    windows = tmp_path / "windows.json"
    incomplete = tmp_path / "incomplete.json"
    outcomes = expected_public_browser_outcomes()
    ubuntu.write_bytes(logical_outcome_document(outcomes))
    windows.write_bytes(logical_outcome_document(tuple(reversed(outcomes))))
    incomplete.write_bytes(logical_outcome_document(outcomes[:-1]))

    compare_logical_outcomes((ubuntu, windows))
    with pytest.raises(BrowserCiConfigurationError):
        compare_logical_outcomes((ubuntu, incomplete))
