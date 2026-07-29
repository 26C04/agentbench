"""Private Windows child used to assign browser CI to a kill-on-close job."""
# ruff: noqa: EM101, TC003, TRY003

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Sequence
from typing import Final

_MAX_ARGUMENTS: Final[int] = 128
_MAX_ARGUMENT_BYTES: Final[int] = 32_768


def _command(value: object) -> tuple[str, ...]:
    if (
        not isinstance(value, list)
        or not 1 <= len(value) <= _MAX_ARGUMENTS
        or any(
            not isinstance(item, str)
            or not item
            or len(item.encode("utf-8")) > _MAX_ARGUMENT_BYTES
            for item in value
        )
    ):
        raise ValueError("invalid browser process command")
    return tuple(value)


def main(arguments: Sequence[str] | None = None) -> int:
    """Wait for job assignment, then execute one silent browser-test process."""
    values = tuple(sys.argv[1:] if arguments is None else arguments)
    if len(values) != 1:
        return 2
    try:
        command = _command(json.loads(values[0]))
    except TypeError, ValueError, json.JSONDecodeError:
        return 2
    try:
        release = os.read(sys.stdin.fileno(), 1)
    except OSError:
        return 2
    if release != b"\x01":
        return 2
    try:
        completed = subprocess.run(  # noqa: S603
            command,
            check=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        return 2
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
