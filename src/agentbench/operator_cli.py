"""Thin CLI boundary for T17 operator workflows.

The parser maps arguments into immutable requests. ``OperatorApplicationService``
composes T15 result loading and T16 execution ports without duplicating either
subsystem.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from contextlib import suppress
from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from agentbench.reporting import (
    MAX_RENDERED_REPORT_BYTES,
    ComparisonDocument,
    ComparisonMode,
    IdentifierAnonymizer,
    OutputFormat,
    RenderableDocument,
    ReportDocument,
    ReportError,
    ReportIssueCode,
    SharedSummaryDocument,
    build_selection_decision,
    render_json,
    render_markdown,
)
from agentbench.reporting_inputs import FileSelectionInputLoader

if TYPE_CHECKING:
    import argparse
    from typing import BinaryIO, TextIO

    from agentbench.research_tracks import (
        CandidateResultRecord,
        ExperimentManifest,
        SelectionRule,
    )
MAX_REPORT_OUTPUT_BYTES = MAX_RENDERED_REPORT_BYTES
_HASH_CHUNK_BYTES = 64 * 1024


class OperatorExitCode(IntEnum):
    """Stable process outcomes for every T17 command."""

    SUCCESS = 0
    INPUT_OUTPUT_FAILED = 1
    INVALID_REQUEST = 2
    SERVICE_UNAVAILABLE = 3
    INCOMPARABLE_RUNS = 4
    INCOMPLETE_RESULTS = 5


class OperatorEnvironment(StrEnum):
    """Declared execution environment; never inferred from a path."""

    BENCHMARK = "benchmark"
    STAGING = "staging"
    PRODUCTION = "production"


@dataclass(frozen=True, slots=True)
class SmokeRequest:
    """Read-only preflight request; it never authorizes a mutation."""

    config: Path
    environment: OperatorEnvironment


@dataclass(frozen=True, slots=True)
class RunRequest:
    """Execute an already-authorized plan through the T16 service."""

    plan: Path
    output_root: Path
    environment: OperatorEnvironment


@dataclass(frozen=True, slots=True)
class ReportRequest:
    """Render a verified immutable result snapshot."""

    results: Path
    output: Path | None
    output_format: OutputFormat


@dataclass(frozen=True, slots=True)
class ExportSummaryRequest:
    """Create an aggregate-only anonymized shared export."""

    results: Path
    output: Path | None
    output_format: OutputFormat


@dataclass(frozen=True, slots=True)
class SelectPickBestRequest:
    """Apply one stored T12 rule to stored candidate results."""

    manifest: Path
    results: Path
    rule: Path
    output: Path | None
    output_format: OutputFormat


@dataclass(frozen=True, slots=True)
class CompareRunsRequest:
    """Compare two verified snapshots under an explicit comparison mode."""

    left: Path
    right: Path
    output: Path | None
    output_format: OutputFormat
    mode: ComparisonMode


type OperatorRequest = (
    CompareRunsRequest
    | ExportSummaryRequest
    | ReportRequest
    | RunRequest
    | SelectPickBestRequest
    | SmokeRequest
)


@dataclass(frozen=True, slots=True)
class OperatorResponse:
    """Already-rendered service output returned to the thin CLI."""

    content: str

    def __post_init__(self) -> None:
        """Require text and let the service own its exact output schema."""
        if not isinstance(self.content, str) or not self.content:
            raise ReportError(ReportIssueCode.INVALID_INPUT)


class OperatorService(Protocol):
    """Narrow integration port implemented after T15 and T16 are available."""

    def execute(self, request: OperatorRequest) -> OperatorResponse:
        """Execute one typed request without depending on argparse."""
        ...


class ReportLoader(Protocol):
    """T15-owned verified immutable report-snapshot loading boundary."""

    def load_report(self, path: Path) -> ReportDocument:
        """Load one verified report without rerunning any episode."""
        ...


class SelectionInputLoader(Protocol):
    """Strict input boundary for auditable T12 selection material."""

    def load_manifest(self, path: Path) -> ExperimentManifest:
        """Load an immutable experiment manifest."""
        ...

    def load_records(self, path: Path) -> tuple[CandidateResultRecord, ...]:
        """Load complete candidate result records."""
        ...

    def load_rule(self, path: Path) -> SelectionRule:
        """Load the declared ordered selection rule."""
        ...


class ExecutionService(Protocol):
    """T16-owned smoke/run boundary, kept separate from reporting."""

    def execute(self, request: SmokeRequest | RunRequest) -> OperatorResponse:
        """Run one preflight or benchmark request."""
        ...


def _render(document: RenderableDocument, output_format: OutputFormat) -> str:
    if output_format is OutputFormat.JSON:
        return render_json(document)
    if output_format is OutputFormat.MARKDOWN:
        return render_markdown(document)
    raise ReportError(ReportIssueCode.INVALID_INPUT)


@dataclass(frozen=True, slots=True)
class OperatorApplicationService:
    """Compose T12/T14 reporting with injected T15/T16 integration ports."""

    report_loader: ReportLoader
    anonymizer: IdentifierAnonymizer | None = None
    execution_service: ExecutionService | None = None
    selection_loader: SelectionInputLoader = field(
        default_factory=FileSelectionInputLoader
    )

    def execute(self, request: OperatorRequest) -> OperatorResponse:
        """Execute one typed operation with no argparse dependency."""
        if isinstance(request, (SmokeRequest, RunRequest)):
            if self.execution_service is None:
                raise ReportError(ReportIssueCode.SERVICE_UNAVAILABLE)
            return self.execution_service.execute(request)
        if isinstance(request, ReportRequest):
            report = self.report_loader.load_report(request.results)
            return OperatorResponse(_render(report, request.output_format))
        if isinstance(request, ExportSummaryRequest):
            if self.anonymizer is None:
                raise ReportError(ReportIssueCode.SERVICE_UNAVAILABLE)
            summary = SharedSummaryDocument(
                self.report_loader.load_report(request.results),
                self.anonymizer,
            )
            return OperatorResponse(_render(summary, request.output_format))
        if isinstance(request, CompareRunsRequest):
            comparison = ComparisonDocument(
                left=self.report_loader.load_report(request.left),
                right=self.report_loader.load_report(request.right),
                mode=request.mode,
            )
            return OperatorResponse(_render(comparison, request.output_format))
        if isinstance(request, SelectPickBestRequest):
            decision = build_selection_decision(
                self.selection_loader.load_manifest(request.manifest),
                self.selection_loader.load_records(request.results),
                self.selection_loader.load_rule(request.rule),
            )
            return OperatorResponse(_render(decision, request.output_format))
        raise ReportError(ReportIssueCode.INVALID_INPUT)


def _add_render_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--format",
        choices=tuple(OutputFormat),
        default=OutputFormat.JSON,
        type=OutputFormat,
        dest="output_format",
        help="Deterministic output format (default: json).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output path; omit to write the rendered document to standard output.",
    )


def add_operator_parsers(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Declare the complete T17 operator command surface."""
    smoke = commands.add_parser(
        "smoke",
        help=(
            "Run configuration and dependency probes. Benchmark probes are "
            "read-only; staging may authenticate but stops before business "
            "mutation dispatch."
        ),
    )
    smoke.add_argument("--config", type=Path, required=True)
    smoke.add_argument(
        "--environment",
        choices=tuple(OperatorEnvironment),
        default=OperatorEnvironment.BENCHMARK,
        type=OperatorEnvironment,
    )

    run = commands.add_parser(
        "run",
        help=(
            "Execute a benchmark plan. Staging requires bounded external "
            "approval for every run; production execution is disabled. This "
            "command may mutate simulator or authorized staging state."
        ),
    )
    run.add_argument("--plan", type=Path, required=True)
    run.add_argument("--output-root", type=Path, required=True)
    run.add_argument(
        "--environment",
        choices=tuple(OperatorEnvironment),
        default=OperatorEnvironment.BENCHMARK,
        type=OperatorEnvironment,
    )

    report = commands.add_parser(
        "report",
        help="Render one verified immutable result snapshot without rerunning it.",
    )
    report.add_argument("results", type=Path)
    _add_render_arguments(report)

    export = commands.add_parser(
        "export-summary",
        help=(
            "Export anonymized aggregates only; raw traces and private episode "
            "identifiers are omitted."
        ),
    )
    export.add_argument("results", type=Path)
    _add_render_arguments(export)

    select = commands.add_parser(
        "select",
        help="Apply auditable T12 candidate-selection rules.",
    )
    select_commands = select.add_subparsers(
        dest="select_command",
        required=True,
    )
    pick_best = select_commands.add_parser(
        "pick-best",
        help="Select with the declared primary metric and ordered tie-breakers.",
    )
    pick_best.add_argument("--manifest", type=Path, required=True)
    pick_best.add_argument("--results", type=Path, required=True)
    pick_best.add_argument("--rule", type=Path, required=True)
    _add_render_arguments(pick_best)

    compare = commands.add_parser(
        "compare-runs",
        help=(
            "Compare verified runs; incomparable controls are rejected unless "
            "--descriptive-only is explicit."
        ),
    )
    compare.add_argument("left", type=Path)
    compare.add_argument("right", type=Path)
    compare.add_argument(
        "--descriptive-only",
        action="store_true",
        help=(
            "Permit prominently labeled side-by-side output without inferential "
            "claims when controls differ."
        ),
    )
    _add_render_arguments(compare)


def _request(arguments: argparse.Namespace) -> OperatorRequest:
    output = getattr(arguments, "output", None)
    output_format = getattr(arguments, "output_format", OutputFormat.JSON)
    if arguments.command == "smoke":
        return SmokeRequest(
            config=arguments.config,
            environment=arguments.environment,
        )
    if arguments.command == "run":
        return RunRequest(
            plan=arguments.plan,
            output_root=arguments.output_root,
            environment=arguments.environment,
        )
    if arguments.command == "report":
        return ReportRequest(
            results=arguments.results,
            output=output,
            output_format=output_format,
        )
    if arguments.command == "export-summary":
        return ExportSummaryRequest(
            results=arguments.results,
            output=output,
            output_format=output_format,
        )
    if arguments.command == "select" and arguments.select_command == "pick-best":
        return SelectPickBestRequest(
            manifest=arguments.manifest,
            results=arguments.results,
            rule=arguments.rule,
            output=output,
            output_format=output_format,
        )
    if arguments.command == "compare-runs":
        return CompareRunsRequest(
            left=arguments.left,
            right=arguments.right,
            output=output,
            output_format=output_format,
            mode=(
                ComparisonMode.DESCRIPTIVE_ONLY
                if arguments.descriptive_only
                else ComparisonMode.STRICT
            ),
        )
    raise ReportError(ReportIssueCode.INVALID_INPUT)


def _exit_code(error: ReportError) -> OperatorExitCode:
    if error.reason_code is ReportIssueCode.SERVICE_UNAVAILABLE:
        return OperatorExitCode.SERVICE_UNAVAILABLE
    if error.reason_code is ReportIssueCode.INPUT_OUTPUT_FAILED:
        return OperatorExitCode.INPUT_OUTPUT_FAILED
    if error.reason_code is ReportIssueCode.INCOMPARABLE_RUNS:
        return OperatorExitCode.INCOMPARABLE_RUNS
    if error.reason_code in {
        ReportIssueCode.EMPTY_RESULT_SET,
        ReportIssueCode.INCOMPLETE_RESULT_SET,
        ReportIssueCode.MIXED_REPORT_PROVENANCE,
    }:
        return OperatorExitCode.INCOMPLETE_RESULTS
    return OperatorExitCode.INVALID_REQUEST


def _write_error(error: ReportError, stdout: TextIO) -> int:
    serialized = (
        json.dumps(
            {
                "error": {"code": error.reason_code.value},
                "ok": False,
            },
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    )
    with suppress(Exception):
        _write_text_all(stdout, serialized)
    return int(_exit_code(error))


def _require_response(response: object) -> OperatorResponse:
    if not isinstance(response, OperatorResponse):
        raise ReportError(ReportIssueCode.INVALID_INPUT)
    return response


def _file_identity(metadata: os.stat_result) -> tuple[int, int]:
    return metadata.st_dev, metadata.st_ino


def _require_regular_file(metadata: os.stat_result) -> None:
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
        raise OSError


def _require_directory(metadata: os.stat_result) -> None:
    if not stat.S_ISDIR(metadata.st_mode):
        raise OSError


def _require_no_reparse_components(path: Path) -> None:
    """Reject a final or ancestor symlink/junction without resolving it."""
    absolute = path.absolute()
    components = (absolute, *absolute.parents)
    if any(item.is_symlink() or item.is_junction() for item in components):
        raise OSError


def _snapshot_output_parent(path: Path) -> os.stat_result:
    """Bind an existing alias-free directory before creating an output."""
    parent = path.absolute().parent
    _require_no_reparse_components(parent)
    first = parent.stat(follow_symlinks=False)
    _require_directory(first)
    _require_no_reparse_components(parent)
    second = parent.stat(follow_symlinks=False)
    _require_directory(second)
    if not os.path.samestat(first, second):
        raise OSError
    return second


def _verify_output_binding(
    path: Path,
    opened: os.stat_result,
    parent: os.stat_result,
) -> None:
    """Rebind the opened file and its parent to alias-free path identities."""
    absolute = path.absolute()
    _require_no_reparse_components(absolute)
    current = absolute.stat(follow_symlinks=False)
    _require_regular_file(current)
    if not os.path.samestat(opened, current):
        raise OSError
    current_parent = _snapshot_output_parent(absolute)
    if not os.path.samestat(parent, current_parent):
        raise OSError
    _require_no_reparse_components(absolute)
    confirmed = absolute.stat(follow_symlinks=False)
    _require_regular_file(confirmed)
    if not os.path.samestat(opened, confirmed):
        raise OSError


def _remove_failed_output(
    path: Path,
    identity: tuple[int, int],
    parent_identity: tuple[int, int],
) -> None:
    """Remove only this writer's file from the originally bound parent."""
    with suppress(OSError, ValueError):
        _require_no_reparse_components(path)
        parent = _snapshot_output_parent(path)
        metadata = path.stat(follow_symlinks=False)
        if (
            _file_identity(parent) == parent_identity
            and stat.S_ISREG(metadata.st_mode)
            and _file_identity(metadata) == identity
        ):
            path.unlink()


def _write_all(output: BinaryIO, raw: bytes) -> None:
    """Reject a short write or a hard-link alias around the opened file."""
    _require_regular_file(os.fstat(output.fileno()))
    if output.write(raw) != len(raw):
        raise OSError
    _require_regular_file(os.fstat(output.fileno()))


def _opened_content_hash(output: BinaryIO) -> tuple[int, bytes]:
    """Hash a bounded opened file without trusting its path or reported size."""
    output.seek(0)
    digest = hashlib.sha256()
    total = 0
    while chunk := output.read(_HASH_CHUNK_BYTES):
        total += len(chunk)
        if total > MAX_REPORT_OUTPUT_BYTES:
            raise OSError
        digest.update(chunk)
    return total, digest.digest()


def _verify_written_content(
    output: BinaryIO,
    opened: os.stat_result,
    expected_size: int,
    expected_hash: bytes,
) -> None:
    """Revalidate regularity, identity, size, and hash on the opened file."""
    before_hash = os.fstat(output.fileno())
    _require_regular_file(before_hash)
    if (
        not os.path.samestat(opened, before_hash)
        or before_hash.st_size != expected_size
    ):
        raise OSError
    observed_size, observed_hash = _opened_content_hash(output)
    after_hash = os.fstat(output.fileno())
    _require_regular_file(after_hash)
    if (
        not os.path.samestat(opened, after_hash)
        or after_hash.st_size != expected_size
        or observed_size != expected_size
        or observed_hash != expected_hash
    ):
        raise OSError


def _bounded_utf8(
    content: str,
    *,
    add_trailing_newline: bool,
) -> tuple[str, bytes]:
    """Serialize CLI text once under the same explicit UTF-8 byte cap."""
    serialized = (
        content + "\n"
        if add_trailing_newline and not content.endswith("\n")
        else content
    )
    try:
        raw = serialized.encode("utf-8", errors="strict")
    except UnicodeError:
        raise ReportError(ReportIssueCode.INPUT_OUTPUT_FAILED) from None
    if len(raw) > MAX_REPORT_OUTPUT_BYTES:
        raise ReportError(ReportIssueCode.INPUT_OUTPUT_FAILED)
    return serialized, raw


def _write_text_all(stdout: TextIO, serialized: str) -> None:
    if stdout.write(serialized) != len(serialized):
        raise OSError


def _write_exclusive_utf8(path: Path, content: str) -> None:
    """Create, sync, and verify one bounded no-clobber UTF-8 file."""
    _, raw = _bounded_utf8(content, add_trailing_newline=False)
    expected_hash = hashlib.sha256(raw).digest()
    identity: tuple[int, int] | None = None
    parent_identity: tuple[int, int] | None = None
    opened: os.stat_result | None = None
    try:
        _require_no_reparse_components(path)
        parent = _snapshot_output_parent(path)
        parent_identity = _file_identity(parent)
        _require_no_reparse_components(path)
        with path.open("x+b") as output:
            opened = os.fstat(output.fileno())
            _require_regular_file(opened)
            identity = _file_identity(opened)
            _verify_output_binding(path, opened, parent)
            _write_all(output, raw)
            output.flush()
            os.fsync(output.fileno())
            _verify_written_content(output, opened, len(raw), expected_hash)
            _verify_output_binding(path, opened, parent)
        _verify_output_binding(path, opened, parent)
    except OSError, UnicodeError, ValueError:
        if identity is not None and parent_identity is not None:
            _remove_failed_output(path, identity, parent_identity)
        raise ReportError(ReportIssueCode.INPUT_OUTPUT_FAILED) from None


def handle_operator_command(  # noqa: PLR0911
    arguments: argparse.Namespace,
    *,
    service: OperatorService | None,
    stdout: TextIO,
) -> int:
    """Map argparse values to one service request and stable process outcome."""
    if service is None:
        return _write_error(
            ReportError(ReportIssueCode.SERVICE_UNAVAILABLE),
            stdout,
        )
    try:
        request = _request(arguments)
        response = _require_response(service.execute(request))
    except ReportError as error:
        return _write_error(error, stdout)
    except Exception:  # noqa: BLE001 - public CLI must never reflect service errors
        return _write_error(
            ReportError(ReportIssueCode.SERVICE_UNAVAILABLE),
            stdout,
        )
    output_path = (
        request.output
        if isinstance(
            request,
            (
                CompareRunsRequest,
                ExportSummaryRequest,
                ReportRequest,
                SelectPickBestRequest,
            ),
        )
        else None
    )
    if output_path is None:
        try:
            serialized, _ = _bounded_utf8(
                response.content,
                add_trailing_newline=True,
            )
        except ReportError as error:
            return _write_error(error, stdout)
        try:
            _write_text_all(stdout, serialized)
        except Exception:  # noqa: BLE001 - output errors must not escape the CLI
            # The writer may already have emitted a prefix. Never append a
            # second JSON document to a potentially partial first document.
            return int(OperatorExitCode.INPUT_OUTPUT_FAILED)
    else:
        try:
            _write_exclusive_utf8(output_path, response.content)
        except ReportError as error:
            return _write_error(error, stdout)
        except OSError, UnicodeError, ValueError:
            return _write_error(
                ReportError(ReportIssueCode.INPUT_OUTPUT_FAILED),
                stdout,
            )
    return int(OperatorExitCode.SUCCESS)


__all__ = [
    "MAX_REPORT_OUTPUT_BYTES",
    "CompareRunsRequest",
    "ExecutionService",
    "ExportSummaryRequest",
    "OperatorApplicationService",
    "OperatorEnvironment",
    "OperatorExitCode",
    "OperatorRequest",
    "OperatorResponse",
    "OperatorService",
    "ReportLoader",
    "ReportRequest",
    "RunRequest",
    "SelectPickBestRequest",
    "SelectionInputLoader",
    "SmokeRequest",
    "add_operator_parsers",
    "handle_operator_command",
]
