"""Value-safe browser JUnit normalization tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from agentbench.junit_sanitizer import (
    JunitSanitizationError,
    sanitize_junit_report,
)

if TYPE_CHECKING:
    from pathlib import Path

_SECRET = "credential-and-exception-sentinel"  # noqa: S105


def test_junit_sanitizer_preserves_status_only(tmp_path: Path) -> None:
    """Raw failure text, paths, timing, and properties never reach upload."""
    source = tmp_path / "raw.xml"
    target = tmp_path / "sanitized.xml"
    source.write_text(
        (
            '<?xml version="1.0"?>'
            '<testsuites tests="3">'
            '<testsuite name="private-path" time="99.2">'
            '<testcase classname="private.module" name="secret-case" time="1">'
            f'<failure message="{_SECRET}">{_SECRET}</failure></testcase>'
            '<testcase name="error-case">'
            f"<error>{_SECRET}</error></testcase>"
            '<testcase name="pass-case"><system-out>'
            f"{_SECRET}</system-out></testcase>"
            "</testsuite></testsuites>"
        ),
        encoding="utf-8",
    )

    sanitize_junit_report(source, target)

    content = target.read_text(encoding="ascii")
    assert _SECRET not in content
    assert "private-path" not in content
    assert 'tests="3" failures="1" errors="1" skipped="0"' in content
    assert 'name="case-0001"' in content
    assert 'type="browser-test-failure"' in content
    assert 'type="browser-test-error"' in content


@pytest.mark.parametrize(
    "content",
    [b"<broken", b"x" * 4_200_000],
    ids=["malformed", "oversized"],
)
def test_junit_sanitizer_rejects_invalid_or_oversized_input(
    content: bytes,
    tmp_path: Path,
) -> None:
    """Malformed raw output never creates a partial sanitized artifact."""
    source = tmp_path / "raw.xml"
    target = tmp_path / "sanitized.xml"
    source.write_bytes(content)

    with pytest.raises(JunitSanitizationError):
        sanitize_junit_report(source, target)

    assert not target.exists()
