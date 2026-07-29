"""Minimal Windows job-object boundary for browser subprocess trees."""
# ruff: noqa: EM101, TC003, TRY003, TRY300

from __future__ import annotations

import ctypes
import time
from ctypes import wintypes
from subprocess import Popen
from typing import Final, Protocol, cast

_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: Final[int] = 0x00002000
_JOB_OBJECT_BASIC_ACCOUNTING_INFORMATION_CLASS: Final[int] = 1
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: Final[int] = 9


class _KernelFunction(Protocol):
    argtypes: object
    restype: object

    def __call__(self, *args: object) -> int | None: ...


class _Kernel32(Protocol):
    AssignProcessToJobObject: _KernelFunction
    CloseHandle: _KernelFunction
    CreateJobObjectW: _KernelFunction
    QueryInformationJobObject: _KernelFunction
    SetInformationJobObject: _KernelFunction
    TerminateJobObject: _KernelFunction


class _IoCounters(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_ulonglong),
        ("WriteOperationCount", ctypes.c_ulonglong),
        ("OtherOperationCount", ctypes.c_ulonglong),
        ("ReadTransferCount", ctypes.c_ulonglong),
        ("WriteTransferCount", ctypes.c_ulonglong),
        ("OtherTransferCount", ctypes.c_ulonglong),
    ]


class _BasicLimitInformation(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong),
        ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _ExtendedLimitInformation(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _BasicLimitInformation),
        ("IoInfo", _IoCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class _BasicAccountingInformation(ctypes.Structure):
    _fields_ = [
        ("TotalUserTime", ctypes.c_longlong),
        ("TotalKernelTime", ctypes.c_longlong),
        ("ThisPeriodTotalUserTime", ctypes.c_longlong),
        ("ThisPeriodTotalKernelTime", ctypes.c_longlong),
        ("TotalPageFaultCount", wintypes.DWORD),
        ("TotalProcesses", wintypes.DWORD),
        ("ActiveProcesses", wintypes.DWORD),
        ("TotalTerminatedProcesses", wintypes.DWORD),
    ]


def _kernel32() -> _Kernel32:
    loader = vars(ctypes).get("WinDLL")
    if not callable(loader):
        raise OSError("Windows DLL loader is unavailable")
    return cast(
        "_Kernel32",
        loader("kernel32", use_last_error=True),
    )


def _close(handle: int) -> None:
    kernel32 = _kernel32()
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.CloseHandle(wintypes.HANDLE(handle))


def create_kill_on_close_job(process: Popen[bytes]) -> int:
    """Create and assign a job before the paused wrapper launches children."""
    kernel32 = _kernel32()
    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL

    raw_handle = kernel32.CreateJobObjectW(None, None)
    if not raw_handle:
        raise OSError("could not create browser process job")
    handle = int(raw_handle)
    information = _ExtendedLimitInformation()
    information.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    configured = kernel32.SetInformationJobObject(
        raw_handle,
        _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
        ctypes.byref(information),
        ctypes.sizeof(information),
    )
    assigned = configured and kernel32.AssignProcessToJobObject(
        raw_handle,
        wintypes.HANDLE(int(getattr(process, "_handle", 0))),
    )
    if not assigned:
        _close(handle)
        raise OSError("could not assign browser process job")
    return handle


def _active_processes(handle: int) -> int:
    kernel32 = _kernel32()
    kernel32.QueryInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.c_void_p,
    ]
    kernel32.QueryInformationJobObject.restype = wintypes.BOOL
    information = _BasicAccountingInformation()
    queried = kernel32.QueryInformationJobObject(
        wintypes.HANDLE(handle),
        _JOB_OBJECT_BASIC_ACCOUNTING_INFORMATION_CLASS,
        ctypes.byref(information),
        ctypes.sizeof(information),
        None,
    )
    if not queried:
        raise OSError("could not query browser process job")
    return int(information.ActiveProcesses)


def reap_job(handle: int) -> bool:
    """Terminate any surviving descendants and verify the job becomes empty."""
    try:
        active = _active_processes(handle)
        if active:
            kernel32 = _kernel32()
            kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
            kernel32.TerminateJobObject.restype = wintypes.BOOL
            if not kernel32.TerminateJobObject(wintypes.HANDLE(handle), 1):
                return False
            for _ in range(100):
                if _active_processes(handle) == 0:
                    return True
                time.sleep(0.01)
            return False
        return True
    except OSError:
        return False
    finally:
        _close(handle)


__all__ = ["create_kill_on_close_job", "reap_job"]
