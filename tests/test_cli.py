"""Smoke tests for the AgentBench command-line interface."""

import pytest

from agentbench import __version__
from agentbench.cli import main


def test_version_option_prints_package_version(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The version option exits successfully and reports the package version."""
    with pytest.raises(SystemExit) as raised:
        main(["--version"])

    assert raised.value.code == 0
    assert capsys.readouterr().out == f"agentbench {__version__}\n"


def test_empty_command_succeeds() -> None:
    """The scaffold accepts an empty top-level command."""
    assert main([]) == 0
