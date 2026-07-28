"""Command-line entry point for AgentBench."""

import argparse
from typing import TYPE_CHECKING

from agentbench import __version__

if TYPE_CHECKING:
    from collections.abc import Sequence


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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse command-line arguments and return a process exit status."""
    build_parser().parse_args(argv)
    return 0
