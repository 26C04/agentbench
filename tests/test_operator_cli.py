"""T17 thin CLI mapping and stable process outcome tests."""
# ruff: noqa: D103, SLF001

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from agentbench import operator_cli

if TYPE_CHECKING:
    from typing import BinaryIO

from agentbench.cli import build_parser, main
from agentbench.operator_cli import (
    MAX_REPORT_OUTPUT_BYTES,
    CompareRunsRequest,
    ExportSummaryRequest,
    OperatorEnvironment,
    OperatorExitCode,
    OperatorRequest,
    OperatorResponse,
    ReportRequest,
    RunRequest,
    SelectPickBestRequest,
    SmokeRequest,
    handle_operator_command,
)
from agentbench.reporting import (
    ComparisonMode,
    OutputFormat,
    ReportError,
    ReportIssueCode,
)


@dataclass(slots=True)
class _RecordingService:
    response: OperatorResponse | None = None
    request: OperatorRequest | None = None

    def execute(self, request: OperatorRequest) -> OperatorResponse:
        self.request = request
        return self.response or OperatorResponse('{"ok":true}\n')


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (
            ["smoke", "--config", "config.json", "--environment", "staging"],
            SmokeRequest(Path("config.json"), OperatorEnvironment.STAGING),
        ),
        (
            [
                "run",
                "--plan",
                "plan.json",
                "--output-root",
                "artifacts",
            ],
            RunRequest(
                Path("plan.json"),
                Path("artifacts"),
                OperatorEnvironment.BENCHMARK,
            ),
        ),
        (
            ["report", "results.json", "--format", "markdown"],
            ReportRequest(
                Path("results.json"),
                None,
                OutputFormat.MARKDOWN,
            ),
        ),
        (
            ["export-summary", "results.json"],
            ExportSummaryRequest(
                Path("results.json"),
                None,
                OutputFormat.JSON,
            ),
        ),
        (
            [
                "select",
                "pick-best",
                "--manifest",
                "manifest.json",
                "--results",
                "records.json",
                "--rule",
                "rule.json",
            ],
            SelectPickBestRequest(
                Path("manifest.json"),
                Path("records.json"),
                Path("rule.json"),
                None,
                OutputFormat.JSON,
            ),
        ),
        (
            [
                "compare-runs",
                "left.json",
                "right.json",
                "--descriptive-only",
            ],
            CompareRunsRequest(
                Path("left.json"),
                Path("right.json"),
                None,
                OutputFormat.JSON,
                ComparisonMode.DESCRIPTIVE_ONLY,
            ),
        ),
    ],
)
def test_all_commands_map_to_typed_requests(
    argv: list[str],
    expected: OperatorRequest,
) -> None:
    service = _RecordingService()
    output = StringIO()
    result = handle_operator_command(
        build_parser().parse_args(argv),
        service=service,
        stdout=output,
    )
    assert result == OperatorExitCode.SUCCESS
    assert service.request == expected
    assert output.getvalue() == '{"ok":true}\n'


def test_default_report_loader_returns_stable_missing_path_error() -> None:
    output = StringIO()
    result = main(["report", "missing.json"], stdout=output)
    assert result == OperatorExitCode.INPUT_OUTPUT_FAILED
    assert json.loads(output.getvalue()) == {
        "error": {"code": "report.input_output_failed"},
        "ok": False,
    }


def test_requested_output_path_suppresses_stdout(tmp_path: Path) -> None:
    target = tmp_path / "report.md"
    service = _RecordingService(OperatorResponse("rendered\n"))
    output = StringIO()
    result = main(
        [
            "report",
            "snapshot.json",
            "--format",
            "markdown",
            "--output",
            str(target),
        ],
        stdout=output,
        operator_service=service,
    )
    assert result == OperatorExitCode.SUCCESS
    assert target.read_text(encoding="utf-8") == "rendered\n"
    assert output.getvalue() == ""


def _execute_report_output(target: Path, content: str) -> tuple[int, StringIO]:
    output = StringIO()
    result = main(
        ["report", "snapshot.json", "--output", str(target)],
        stdout=output,
        operator_service=_RecordingService(OperatorResponse(content)),
    )
    return result, output


def _assert_io_failure(result: int, output: StringIO) -> None:
    assert result == OperatorExitCode.INPUT_OUTPUT_FAILED
    assert json.loads(output.getvalue()) == {
        "error": {"code": "report.input_output_failed"},
        "ok": False,
    }


def test_existing_output_is_not_overwritten(tmp_path: Path) -> None:
    target = tmp_path / "existing.json"
    target.write_text("original\n", encoding="utf-8")

    result, output = _execute_report_output(target, "replacement\n")

    _assert_io_failure(result, output)
    assert target.read_text(encoding="utf-8") == "original\n"


def test_existing_output_symlink_is_not_followed_or_replaced(tmp_path: Path) -> None:
    target = tmp_path / "target.json"
    link = tmp_path / "report.json"
    target.write_text("original\n", encoding="utf-8")
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symlink creation is unavailable")

    result, output = _execute_report_output(link, "replacement\n")

    _assert_io_failure(result, output)
    assert link.is_symlink()
    assert target.read_text(encoding="utf-8") == "original\n"


def test_output_symlink_parent_is_rejected_without_external_creation(
    tmp_path: Path,
) -> None:
    target_directory = tmp_path / "target"
    linked_directory = tmp_path / "linked"
    target_directory.mkdir()
    try:
        linked_directory.symlink_to(target_directory, target_is_directory=True)
    except OSError:
        pytest.skip("directory symlink creation is unavailable")

    result, output = _execute_report_output(
        linked_directory / "report.json",
        "rendered\n",
    )

    _assert_io_failure(result, output)
    assert not (target_directory / "report.json").exists()
    assert linked_directory.is_symlink()


def test_output_junction_parent_is_rejected_before_create(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent = tmp_path / "parent"
    parent.mkdir()
    target = parent / "report.json"
    original = Path.is_junction

    def report_test_junction(candidate: Path) -> bool:
        return candidate == parent or original(candidate)

    monkeypatch.setattr(Path, "is_junction", report_test_junction)
    result, output = _execute_report_output(target, "rendered\n")

    _assert_io_failure(result, output)
    assert not target.exists()


def test_invalid_output_parent_and_directory_are_stable_io_failures(
    tmp_path: Path,
) -> None:
    parent_file = tmp_path / "parent-file"
    parent_file.write_text("sentinel", encoding="utf-8")
    targets = (
        tmp_path,
        tmp_path / "missing-parent" / "report.json",
        parent_file / "report.json",
    )

    for target in targets:
        result, output = _execute_report_output(target, "rendered\n")
        _assert_io_failure(result, output)

    assert parent_file.read_text(encoding="utf-8") == "sentinel"
    assert not (tmp_path / "missing-parent").exists()


def test_invalid_utf8_output_is_rejected_before_create(tmp_path: Path) -> None:
    target = tmp_path / "report.json"

    result, output = _execute_report_output(target, "\ud800")

    _assert_io_failure(result, output)
    assert not target.exists()


def test_oversized_utf8_output_is_rejected_before_create(tmp_path: Path) -> None:
    target = tmp_path / "report.json"
    content = "x" * (MAX_REPORT_OUTPUT_BYTES + 1)

    result, output = _execute_report_output(target, content)

    _assert_io_failure(result, output)
    assert not target.exists()


def test_output_io_failure_removes_only_new_partial_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "report.json"

    def fail_sync(_descriptor: int) -> None:
        raise OSError

    monkeypatch.setattr(os, "fsync", fail_sync)
    result, output = _execute_report_output(target, "rendered\n")

    _assert_io_failure(result, output)
    assert not target.exists()


def test_hard_link_race_is_rejected_before_content_is_exposed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "report.json"
    alias = tmp_path / "report-alias.json"
    original = operator_cli._write_all

    def link_then_write(output: BinaryIO, raw: bytes) -> None:
        try:
            os.link(target, alias)
        except OSError:
            pytest.skip("hard-link creation is unavailable")
        original(output, raw)

    monkeypatch.setattr(operator_cli, "_write_all", link_then_write)
    result, output = _execute_report_output(target, "private-rendered-content\n")

    _assert_io_failure(result, output)
    assert not target.exists()
    assert alias.exists()
    assert alias.read_bytes() == b""


@pytest.mark.parametrize("tamper_kind", ["content", "size"])
def test_written_output_size_and_hash_are_reverified(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tamper_kind: str,
) -> None:
    target = tmp_path / "report.json"
    original = operator_cli._write_all

    def tamper(output: BinaryIO, raw: bytes) -> None:
        original(output, raw)
        if tamper_kind == "content":
            output.seek(0)
            output.write(b"X")
        else:
            output.seek(0, os.SEEK_END)
            output.write(b"X")

    monkeypatch.setattr(operator_cli, "_write_all", tamper)
    result, output = _execute_report_output(target, "rendered\n")

    _assert_io_failure(result, output)
    assert not target.exists()


def test_output_path_identity_is_reverified_after_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "report.json"
    original = operator_cli._verify_output_binding
    calls = 0

    def fail_post_write(
        path: Path,
        opened: os.stat_result,
        parent: os.stat_result,
    ) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError
        original(path, opened, parent)

    monkeypatch.setattr(
        operator_cli,
        "_verify_output_binding",
        fail_post_write,
    )
    result, output = _execute_report_output(target, "rendered\n")

    _assert_io_failure(result, output)
    assert calls == 2
    assert not target.exists()


def test_output_parent_identity_is_reverified_after_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent = tmp_path / "parent"
    other_parent = tmp_path / "other-parent"
    parent.mkdir()
    other_parent.mkdir()
    target = parent / "report.json"
    original = operator_cli._snapshot_output_parent
    calls = 0

    def substitute_parent(path: Path) -> os.stat_result:
        nonlocal calls
        calls += 1
        if calls == 3:
            return other_parent.stat()
        return original(path)

    monkeypatch.setattr(
        operator_cli,
        "_snapshot_output_parent",
        substitute_parent,
    )
    result, output = _execute_report_output(target, "rendered\n")

    _assert_io_failure(result, output)
    assert calls >= 4
    assert not target.exists()


def test_oversized_stdout_fails_before_emitting_report_content() -> None:
    content = "x" * (MAX_REPORT_OUTPUT_BYTES + 1)
    output = StringIO()

    result = main(
        ["report", "snapshot.json"],
        stdout=output,
        operator_service=_RecordingService(OperatorResponse(content)),
    )

    _assert_io_failure(result, output)
    assert content not in output.getvalue()


def test_stdout_limit_includes_the_added_trailing_newline() -> None:
    content = "x" * (MAX_REPORT_OUTPUT_BYTES - 1)
    output = StringIO()

    result = main(
        ["report", "snapshot.json"],
        stdout=output,
        operator_service=_RecordingService(OperatorResponse(content)),
    )

    assert result == OperatorExitCode.SUCCESS
    assert output.getvalue() == content + "\n"


def test_invalid_utf8_stdout_fails_without_reflecting_content() -> None:
    output = StringIO()

    result = main(
        ["report", "snapshot.json"],
        stdout=output,
        operator_service=_RecordingService(OperatorResponse("\ud800")),
    )

    _assert_io_failure(result, output)
    assert "\\ud800" not in output.getvalue()


def test_service_exception_never_reflects_secret_or_path_values() -> None:
    class _LeakyService:
        def execute(self, _request: OperatorRequest) -> OperatorResponse:
            error_message = "credential-sentinel C:/private/report.json"
            raise OSError(error_message)

    output = StringIO()
    result = main(
        ["report", "C:/private/input.json"],
        stdout=output,
        operator_service=_LeakyService(),
    )

    assert result == OperatorExitCode.SERVICE_UNAVAILABLE
    assert json.loads(output.getvalue()) == {
        "error": {"code": "report.service_unavailable"},
        "ok": False,
    }
    assert "credential-sentinel" not in output.getvalue()
    assert "private" not in output.getvalue()


def test_short_stdout_write_does_not_append_mixed_error_json() -> None:
    class _ShortWriter(StringIO):
        def write(self, value: str) -> int:
            super().write(value[:5])
            return 5

    output = _ShortWriter()
    result = main(
        ["report", "snapshot.json"],
        stdout=output,
        operator_service=_RecordingService(OperatorResponse('{"report":true}')),
    )

    assert result == OperatorExitCode.INPUT_OUTPUT_FAILED
    assert output.getvalue() == '{"rep'
    assert '"error"' not in output.getvalue()


def test_exception_after_partial_stdout_write_does_not_leak_or_mix_json() -> None:
    class _PartialFailureWriter(StringIO):
        def write(self, value: str) -> int:
            super().write(value[:4])
            message = "private-writer-detail"
            raise RuntimeError(message)

    output = _PartialFailureWriter()
    result = main(
        ["report", "snapshot.json"],
        stdout=output,
        operator_service=_RecordingService(OperatorResponse('{"report":true}')),
    )

    assert result == OperatorExitCode.INPUT_OUTPUT_FAILED
    assert output.getvalue() == '{"re'
    assert '"error"' not in output.getvalue()


def test_error_writer_exception_is_swallowed_with_stable_exit_code() -> None:
    class _FailureWriter(StringIO):
        def write(self, value: str) -> int:
            del value
            message = "private-writer-detail"
            raise RuntimeError(message)

    class _UnavailableService:
        def execute(self, _request: OperatorRequest) -> OperatorResponse:
            raise ReportError(ReportIssueCode.SERVICE_UNAVAILABLE)

    result = main(
        ["report", "snapshot.json"],
        stdout=_FailureWriter(),
        operator_service=_UnavailableService(),
    )

    assert result == OperatorExitCode.SERVICE_UNAVAILABLE


@pytest.mark.parametrize(
    ("reason", "exit_code"),
    [
        (ReportIssueCode.INPUT_OUTPUT_FAILED, OperatorExitCode.INPUT_OUTPUT_FAILED),
        (ReportIssueCode.INVALID_INPUT, OperatorExitCode.INVALID_REQUEST),
        (ReportIssueCode.SERVICE_UNAVAILABLE, OperatorExitCode.SERVICE_UNAVAILABLE),
        (ReportIssueCode.INCOMPARABLE_RUNS, OperatorExitCode.INCOMPARABLE_RUNS),
        (ReportIssueCode.INCOMPLETE_RESULT_SET, OperatorExitCode.INCOMPLETE_RESULTS),
    ],
)
def test_error_exit_matrix_is_machine_readable(
    reason: ReportIssueCode,
    exit_code: OperatorExitCode,
) -> None:
    class _FailureService:
        def execute(self, _request: OperatorRequest) -> OperatorResponse:
            raise ReportError(reason)

    output = StringIO()
    result = handle_operator_command(
        build_parser().parse_args(["report", "snapshot.json"]),
        service=_FailureService(),
        stdout=output,
    )
    assert result == exit_code
    assert json.loads(output.getvalue()) == {
        "error": {"code": reason.value},
        "ok": False,
    }


def test_help_declares_mutation_boundaries() -> None:
    parser = build_parser()
    help_text = parser.format_help()
    assert "smoke" in help_text
    assert "run" in help_text
    with pytest.raises(SystemExit):
        parser.parse_args(["run", "--help"])
