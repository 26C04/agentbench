"""Shared deterministic fakes for the T18 repeat-runner unit tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from agentbench.browser_ci import (
    BrowserInstallationEvidence,
    BrowserProcessResult,
    BrowserRuntimeLock,
)
from agentbench.ci_artifacts import FileEvidence

if TYPE_CHECKING:
    from collections.abc import Sequence

    from agentbench.browser_ci import JsonScalar

_LOCK = BrowserRuntimeLock(
    playwright_python="1.61.0",
    chromium_revision="1228",
    chromium_version="149.0.7827.55",
)


def prepare_browser_project(root: Path) -> Path:
    """Write the two exact dependency locks required before subprocess launch."""
    lock_path = root / "browser-lock.json"
    lock_path.write_text(json.dumps(_LOCK.to_json_value()), encoding="utf-8")
    (root / "uv.lock").write_bytes(b"version = 1\n")
    return lock_path


def fake_installation(
    expected: BrowserRuntimeLock,
) -> BrowserInstallationEvidence:
    """Return value-safe installed-browser evidence tied to the expected version."""
    evidence = FileEvidence(size_bytes=1, sha256="0" * 64)
    return BrowserInstallationEvidence(
        launched_chromium_version=expected.chromium_version,
        browser_metadata=evidence,
        chromium_executable=evidence,
    )


def successful_process() -> BrowserProcessResult:
    """Return a clean, fully reaped subprocess result."""
    return BrowserProcessResult(
        returncode=0,
        timed_out=False,
        process_tree_reaped=True,
    )


def failed_process() -> BrowserProcessResult:
    """Return a failed, fully reaped subprocess result."""
    return BrowserProcessResult(
        returncode=1,
        timed_out=False,
        process_tree_reaped=True,
    )


def write_passing_junit(command: Sequence[str]) -> None:
    """Write a minimal raw JUnit report at the command's configured path."""
    raw_path = Path(command[command.index("--junitxml") + 1])
    raw_path.write_text(
        (
            '<testsuites><testsuite tests="1">'
            '<testcase name="unsafe-name" />'
            "</testsuite></testsuites>"
        ),
        encoding="utf-8",
    )


def valid_outcomes() -> tuple[dict[str, JsonScalar], ...]:
    """Import lazily to keep this helper's public surface deliberately small."""
    from agentbench.browser_ci import expected_public_browser_outcomes  # noqa: PLC0415

    return expected_public_browser_outcomes()


__all__ = [
    "failed_process",
    "fake_installation",
    "prepare_browser_project",
    "successful_process",
    "valid_outcomes",
    "write_passing_junit",
]
