"""Real-process regressions for browser CI tree teardown."""
# ruff: noqa: FBT003, SLF001, TC003

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Protocol, cast

import pytest

from agentbench import browser_ci


class _KernelFunction(Protocol):
    argtypes: object
    restype: object

    def __call__(self, *args: object) -> int | None: ...


class _ProcessKernel32(Protocol):
    CloseHandle: _KernelFunction
    OpenProcess: _KernelFunction


def _windows_kernel32() -> _ProcessKernel32:
    import ctypes  # noqa: PLC0415

    loader = vars(ctypes).get("WinDLL")
    if not callable(loader):
        pytest.fail("Windows DLL loader is unavailable")
    return cast("_ProcessKernel32", loader("kernel32", use_last_error=True))


def _run(
    command: tuple[str, ...],
    root: Path,
    timeout: int = 10,
) -> browser_ci.BrowserProcessResult:
    return browser_ci._run_browser_process(
        command,
        cwd=root,
        environment=dict(os.environ),
        timeout_seconds=timeout,
    )


def _process_exists(process_id: int) -> bool:
    if os.name != "nt":
        try:
            os.kill(process_id, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True
    from ctypes import wintypes  # noqa: PLC0415

    process_query_limited_information = 0x1000
    kernel32 = _windows_kernel32()
    kernel32.OpenProcess.argtypes = [
        wintypes.DWORD,
        wintypes.BOOL,
        wintypes.DWORD,
    ]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    handle = kernel32.OpenProcess(
        process_query_limited_information,
        False,
        process_id,
    )
    if not handle:
        return False
    kernel32.CloseHandle(handle)
    return True


def test_clean_process_has_no_remaining_group(tmp_path: Path) -> None:
    """ESRCH after a normal POSIX exit means the isolated group is empty."""
    result = _run((sys.executable, "-c", "pass"), tmp_path)

    assert result.returncode == 0
    assert result.timed_out is False
    assert result.process_tree_reaped is True


def test_orphan_child_is_killed_and_verified(tmp_path: Path) -> None:
    """A successful parent cannot leave a detached browser child behind."""
    pid_path = tmp_path / "child.pid"
    script = (
        "import pathlib,subprocess,sys;"
        "child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)']);"
        f"pathlib.Path({str(pid_path)!r}).write_text(str(child.pid),encoding='ascii')"
    )

    result = _run((sys.executable, "-c", script), tmp_path)

    child_pid = int(pid_path.read_text(encoding="ascii"))
    assert result.returncode == 0
    assert result.process_tree_reaped is True
    for _ in range(100):
        if not _process_exists(child_pid):
            break
        time.sleep(0.01)
    assert not _process_exists(child_pid)


def test_timed_out_tree_is_killed_and_reaped(tmp_path: Path) -> None:
    """Timeout returns only after the whole job or process group is empty."""
    result = _run(
        (sys.executable, "-c", "import time;time.sleep(60)"),
        tmp_path,
        timeout=1,
    )

    assert result.returncode == 1
    assert result.timed_out is True
    assert result.process_tree_reaped is True


def test_process_start_failure_is_value_safe(tmp_path: Path) -> None:
    """An unavailable executable maps to one non-reflective config error."""
    if os.name == "nt":
        result = _run((str(tmp_path / "secret-name-not-an-executable"),), tmp_path)
        assert result.returncode != 0
        assert result.timed_out is False
        assert result.process_tree_reaped is True
        return

    with pytest.raises(browser_ci.BrowserCiConfigurationError) as captured:
        _run((str(tmp_path / "secret-name-not-an-executable"),), tmp_path)

    assert "secret-name" not in str(captured.value)
