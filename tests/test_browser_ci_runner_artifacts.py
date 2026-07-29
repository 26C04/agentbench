"""Repeat-runner integration tests for value-safe failed-run artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from agentbench.browser_ci import BrowserProcessResult, run_browser_repeats
from t18_browser_ci_support import (
    failed_process,
    fake_installation,
    prepare_browser_project,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pytest

_SECRET = "credential-exception-sentinel"  # noqa: S105


def test_failed_browser_run_retains_only_sanitized_junit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A failed subprocess yields status-only JUnit and deletes the raw report."""

    def failed_run(
        command: Sequence[str],
        **_kwargs: object,
    ) -> BrowserProcessResult:
        raw_path = Path(command[command.index("--junitxml") + 1])
        raw_path.write_text(
            (
                '<testsuites><testsuite tests="1">'
                '<testcase name="unsafe">'
                f'<failure message="{_SECRET}">{_SECRET}</failure>'
                "</testcase></testsuite></testsuites>"
            ),
            encoding="utf-8",
        )
        return failed_process()

    monkeypatch.setattr(
        "agentbench.browser_ci.collect_installed_browser_evidence",
        fake_installation,
    )
    monkeypatch.setattr(
        "agentbench.browser_ci._run_browser_process",
        failed_run,
    )
    artifact_root = tmp_path / "artifacts"

    status = run_browser_repeats(
        project_root=tmp_path,
        artifact_root=artifact_root,
        lock_path=prepare_browser_project(tmp_path),
        runs=1,
    )

    run_root = artifact_root / "run-01"
    sanitized = (run_root / "junit.sanitized.xml").read_text(encoding="ascii")
    evidence = json.loads((artifact_root / "browser-evidence.json").read_bytes())
    assert status == 1
    assert not (run_root / "junit.raw.xml").exists()
    assert _SECRET not in sanitized
    assert evidence["first_failure_reason"] == "test_failure"
    assert "runner_integration" not in evidence
    manifest = json.loads((run_root / "artifact-manifest.json").read_bytes())
    assert [entry["relative_path"] for entry in manifest["entries"]] == [
        "junit.sanitized.xml"
    ]
