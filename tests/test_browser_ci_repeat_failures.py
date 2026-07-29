"""Repeat-runner regressions for missing and malformed logical evidence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from agentbench.browser_ci import (
    BrowserProcessResult,
    expected_public_browser_outcomes,
    logical_outcome_document,
    run_browser_repeats,
)
from t18_browser_ci_support import (
    fake_installation,
    prepare_browser_project,
    successful_process,
    write_passing_junit,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import pytest


def test_success_without_logical_evidence_records_evidence_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A zero pytest exit cannot bypass required canonical evidence."""

    def run_without_logical(
        command: Sequence[str],
        **_kwargs: object,
    ) -> BrowserProcessResult:
        write_passing_junit(command)
        return successful_process()

    monkeypatch.setattr(
        "agentbench.browser_ci.collect_installed_browser_evidence",
        fake_installation,
    )
    monkeypatch.setattr(
        "agentbench.browser_ci._run_browser_process",
        run_without_logical,
    )
    artifact_root = tmp_path / "artifacts"

    status = run_browser_repeats(
        project_root=tmp_path,
        artifact_root=artifact_root,
        lock_path=prepare_browser_project(tmp_path),
        runs=1,
    )

    evidence = json.loads((artifact_root / "browser-evidence.json").read_bytes())
    assert status == 1
    assert evidence["completed_runs"] == 0
    assert evidence["first_failure_run"] == 1
    assert evidence["first_failure_reason"] == "evidence_failure"


def test_second_run_with_incomplete_schema_records_evidence_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The fixed suite cannot encode a plausible-but-drifting partial run."""
    run_count = 0

    def run_with_incomplete_second_result(
        command: Sequence[str],
        *,
        environment: Mapping[str, str],
        **_kwargs: object,
    ) -> BrowserProcessResult:
        nonlocal run_count
        run_count += 1
        write_passing_junit(command)
        outcomes = expected_public_browser_outcomes()
        if run_count == 2:
            outcomes = outcomes[:-1]
        Path(environment["AGENTBENCH_LOGICAL_OUTCOMES"]).write_bytes(
            logical_outcome_document(outcomes)
        )
        return successful_process()

    monkeypatch.setattr(
        "agentbench.browser_ci.collect_installed_browser_evidence",
        fake_installation,
    )
    monkeypatch.setattr(
        "agentbench.browser_ci._run_browser_process",
        run_with_incomplete_second_result,
    )
    artifact_root = tmp_path / "artifacts"

    status = run_browser_repeats(
        project_root=tmp_path,
        artifact_root=artifact_root,
        lock_path=prepare_browser_project(tmp_path),
        runs=2,
    )

    evidence = json.loads((artifact_root / "browser-evidence.json").read_bytes())
    assert status == 1
    assert evidence["completed_runs"] == 1
    assert evidence["first_failure_run"] == 2
    assert evidence["first_failure_reason"] == "evidence_failure"
