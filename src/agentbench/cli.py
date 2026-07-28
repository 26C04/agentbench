"""Command-line entry point for AgentBench."""

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from agentbench import __version__
from agentbench.input_contract import parse_contract_json

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import TextIO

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
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Parse command-line arguments and return a process exit status."""
    arguments = build_parser().parse_args(argv)
    if arguments.command == "contract" and arguments.contract_command == "validate":
        return _validate_contract_command(
            input_path=str(arguments.input),
            stdin=sys.stdin if stdin is None else stdin,
            stdout=sys.stdout if stdout is None else stdout,
            stderr=sys.stderr if stderr is None else stderr,
        )
    return 0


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
    stdout.write(
        json.dumps(
            result.as_dict(),
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    )
    return 0 if result.is_valid else _VALIDATION_FAILED
