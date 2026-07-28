"""Smoke tests for AgentBench package imports."""

import importlib
import multiprocessing.process
import subprocess
import sys
import webbrowser
from typing import TYPE_CHECKING, NoReturn

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

    import pytest


def _unexpected_side_effect(*_args: object, **_kwargs: object) -> NoReturn:
    """Fail if importing AgentBench tries to start an external process."""
    raise AssertionError("importing agentbench attempted an external side effect")


def test_package_import_has_no_process_or_browser_side_effects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Importing the public package does not launch external runtimes."""
    monkeypatch.setattr(subprocess, "Popen", _unexpected_side_effect)
    monkeypatch.setattr(
        multiprocessing.process.BaseProcess,
        "start",
        _unexpected_side_effect,
    )
    monkeypatch.setattr(webbrowser, "open", _unexpected_side_effect)
    monkeypatch.setattr(webbrowser, "open_new", _unexpected_side_effect)
    monkeypatch.setattr(webbrowser, "open_new_tab", _unexpected_side_effect)

    sys.modules.pop("agentbench", None)
    imported: ModuleType = importlib.import_module("agentbench")

    assert imported.__version__ == "0.1.0"
    assert imported.__all__ == ["__version__"]


def test_side_effect_guard_is_a_callable() -> None:
    """Keep the import guard explicitly typed under strict Mypy."""
    guard: Callable[..., NoReturn] = _unexpected_side_effect
    assert guard is _unexpected_side_effect
