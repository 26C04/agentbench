"""Command-line entry point for AgentBench."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from agentbench import __version__
from agentbench.dataset import (
    DEFAULT_CAMPAIGN_ID,
    DEFAULT_SUITE_VERSION,
    DatasetError,
    DatasetIssue,
    DatasetIssueCode,
    build_public_manifest,
    dataset_fingerprint,
    load_manifest,
    manifest_summary,
    validate_manifest,
    validate_manifest_assets,
    write_manifest,
)
from agentbench.input_contract import parse_contract_json
from agentbench.operator_cli import (
    add_operator_parsers,
    handle_operator_command,
)
from agentbench.operator_services import default_operator_service
from agentbench.isolation import (
    IsolationError,
    IsolationReasonCode,
    load_isolation_configuration_file,
    verify_effective_access,
)
from agentbench.research_cli import (
    add_research_registry_parsers,
    handle_research_registry_command,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import TextIO

    from agentbench.model_registry import ModelProbe
    from agentbench.operator_cli import OperatorService

_VALIDATION_FAILED = 2
_INPUT_READ_FAILED = 1


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level AgentBench argument parser."""
    parser = argparse.ArgumentParser(
        prog="agentbench",
        description="Benchmark browser-based EDI agents.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    commands = parser.add_subparsers(dest="command")
    contract_parser = commands.add_parser(
        "contract",
        help="Inspect and validate versioned input contracts.",
    )
    contract_commands = contract_parser.add_subparsers(
        dest="contract_command",
        required=True,
    )
    validate_parser = contract_commands.add_parser(
        "validate",
        help="Validate a JSON contract file, or standard input with '-'.",
    )
    validate_parser.add_argument(
        "input",
        nargs="?",
        default="-",
        metavar="PATH",
        help="UTF-8 JSON input path (default: standard input).",
    )

    dataset_parser = commands.add_parser(
        "dataset",
        help="Build, validate, and fingerprint public dataset manifests.",
    )
    dataset_commands = dataset_parser.add_subparsers(
        dest="dataset_command",
        required=True,
    )
    build_manifest_parser = dataset_commands.add_parser(
        "build-manifest",
        help="Build the deterministic public V1 manifest.",
    )
    build_manifest_parser.add_argument(
        "--asset-root",
        type=Path,
        required=True,
        help="Directory containing the three neutral known-profile assets.",
    )
    build_manifest_parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Canonical manifest output path.",
    )
    build_manifest_parser.add_argument(
        "--campaign-id",
        default=DEFAULT_CAMPAIGN_ID,
    )
    build_manifest_parser.add_argument(
        "--suite-version",
        default=DEFAULT_SUITE_VERSION,
    )
    validate_dataset_parser = dataset_commands.add_parser(
        "validate",
        help="Validate one public manifest and all referenced assets.",
    )
    _add_dataset_input_arguments(validate_dataset_parser)
    fingerprint_parser = dataset_commands.add_parser(
        "fingerprint",
        help="Print the content fingerprint of one valid public manifest.",
    )
    _add_dataset_input_arguments(fingerprint_parser)
    isolation_parser = commands.add_parser(
        "isolation",
        help="Independently verify final-run isolation controls.",
    )
    isolation_commands = isolation_parser.add_subparsers(
        dest="isolation_command",
        required=True,
    )
    verify_acl_parser = isolation_commands.add_parser(
        "verify-acl",
        help="Read effective NTFS access without changing any ACL.",
    )
    verify_acl_parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Private local isolation configuration JSON.",
    )
    verify_acl_parser.add_argument(
        "--accesschk",
        required=True,
        help="Path to a pre-installed Sysinternals AccessChk executable.",
    )
    verify_acl_parser.add_argument(
        "--accesschk-sha256",
        required=True,
        help="Pinned SHA-256 of the approved AccessChk executable.",
    )
    add_research_registry_parsers(commands)
    add_operator_parsers(commands)
    return parser


def main(  # noqa: PLR0913
    argv: Sequence[str] | None = None,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    model_probe: ModelProbe | None = None,
    operator_service: OperatorService | None = None,
) -> int:
    """Parse command-line arguments and return a process exit status."""
    arguments = build_parser().parse_args(argv)
    output = sys.stdout if stdout is None else stdout
    errors = sys.stderr if stderr is None else stderr
    if arguments.command == "contract" and arguments.contract_command == "validate":
        return _validate_contract_command(
            input_path=str(arguments.input),
            stdin=sys.stdin if stdin is None else stdin,
            stdout=output,
            stderr=errors,
        )
    if arguments.command == "dataset":
        return _dataset_command(arguments, stdout=output, stderr=errors)
    if arguments.command == "isolation":
        return _isolation_command(arguments, stdout=output, stderr=errors)
    if arguments.command in {"model", "prompt"}:
        return handle_research_registry_command(
            arguments,
            model_probe=model_probe,
            stdin=sys.stdin if stdin is None else stdin,
            stdout=output,
            stderr=errors,
        )
    if arguments.command in {
        "compare-runs",
        "export-summary",
        "report",
        "run",
        "select",
        "smoke",
    }:
        if operator_service is None:
            operator_service = default_operator_service()
        return handle_operator_command(
            arguments,
            service=operator_service,
            stdout=output,
        )
    return 0


def _isolation_command(
    arguments: argparse.Namespace,
    *,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    try:
        configuration = load_isolation_configuration_file(arguments.config)
        report = verify_effective_access(
            configuration,
            accesschk_executable=str(arguments.accesschk),
            accesschk_sha256=str(arguments.accesschk_sha256),
        )
    except OSError, UnicodeError:
        stderr.write("agentbench: isolation configuration could not be accessed\n")
        return _INPUT_READ_FAILED
    except IsolationError as error:
        _write_json(
            {
                "error": error.reason_code.value,
                "passed": False,
                "schema_version": 1,
            },
            stdout,
        )
        if error.reason_code in {
            IsolationReasonCode.ACCESSCHK_NOT_AVAILABLE,
            IsolationReasonCode.ACCESSCHK_FAILED,
            IsolationReasonCode.INVALID_ACCESSCHK_OUTPUT,
        }:
            return _INPUT_READ_FAILED
        return _VALIDATION_FAILED
    _write_json(report.to_safe_dict(), stdout)
    return 0 if report.passed else _VALIDATION_FAILED


def _add_dataset_input_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("manifest", type=Path, help="Public manifest path.")
    parser.add_argument(
        "--asset-root",
        type=Path,
        required=True,
        help="Root for referenced relative asset paths.",
    )


def _dataset_command(
    arguments: argparse.Namespace,
    *,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    try:
        if arguments.dataset_command == "build-manifest":
            manifest = build_public_manifest(
                arguments.asset_root,
                campaign_id=str(arguments.campaign_id),
                suite_version=str(arguments.suite_version),
            )
            asset_result = validate_manifest_assets(manifest, arguments.asset_root)
            if not asset_result.is_valid:
                return _write_dataset_failure(asset_result.issues, stdout)
            write_manifest(arguments.output, manifest)
            fingerprint = dataset_fingerprint(manifest, arguments.asset_root)
            result = {
                **manifest_summary(manifest),
                "fingerprint": fingerprint,
            }
            _write_json(result, stdout)
            return 0

        manifest = load_manifest(arguments.manifest)
        semantic_result = validate_manifest(manifest)
        asset_result = validate_manifest_assets(manifest, arguments.asset_root)
        issues = (*semantic_result.issues, *asset_result.issues)
        if issues:
            return _write_dataset_failure(issues, stdout)
        if arguments.dataset_command == "fingerprint":
            _write_json(
                {"fingerprint": dataset_fingerprint(manifest, arguments.asset_root)},
                stdout,
            )
        else:
            _write_json(manifest_summary(manifest), stdout)
        exit_code = 0
    except DatasetError as error:
        return _write_dataset_failure(error.issues, stdout)
    except OSError, UnicodeError:
        issue = DatasetIssue(DatasetIssueCode.INVALID_MANIFEST)
        stderr.write("agentbench: dataset input or output could not be accessed\n")
        return _write_dataset_failure((issue,), stdout, exit_code=_INPUT_READ_FAILED)
    else:
        return exit_code


def _write_dataset_failure(
    issues: Sequence[DatasetIssue],
    stdout: TextIO,
    *,
    exit_code: int = _VALIDATION_FAILED,
) -> int:
    _write_json(
        {
            "errors": [issue.as_dict() for issue in issues],
            "valid": False,
        },
        stdout,
    )
    return exit_code


def _write_json(value: object, stdout: TextIO) -> None:
    stdout.write(
        json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    )


def _validate_contract_command(
    *,
    input_path: str,
    stdin: TextIO,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    """Validate one CLI input and emit a stable JSON result."""
    try:
        raw = (
            stdin.read()
            if input_path == "-"
            else Path(input_path).read_text(encoding="utf-8")
        )
    except (OSError, UnicodeError) as error:
        stderr.write(f"agentbench: cannot read contract input: {error}\n")
        return _INPUT_READ_FAILED

    result = parse_contract_json(raw)
    _write_json(result.as_dict(), stdout)
    return 0 if result.is_valid else _VALIDATION_FAILED
