"""Smoke test for ``python -m agentbench``."""

import runpy
import sys

import pytest


def test_python_module_entrypoint_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The module entry point delegates to the CLI and exits successfully."""
    monkeypatch.setattr(sys, "argv", ["agentbench"])
    with pytest.raises(SystemExit) as raised:
        runpy.run_module("agentbench", run_name="__main__")

    assert raised.value.code == 0
