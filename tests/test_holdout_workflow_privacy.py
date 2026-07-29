"""Adversarial checks for the protected holdout shell boundary."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Mapping

_PACKAGE_SECRET = "https://holdout-token@example.invalid/private-package-name.whl"  # noqa: S105
_PRIVATE_NODE = (
    "tests/browser_e2e/holdout/test_external_profile_package.py::"
    "test_external_profiles_render_through_real_chromium[private-profile-id]"
)


def _is_windows_platform() -> bool:
    return vars(sys).get("platform") == "win32"


def _bash_executable() -> Path:
    candidates: list[Path] = []
    if _is_windows_platform():
        for variable in ("ProgramFiles", "ProgramFiles(x86)"):
            root = os.environ.get(variable)
            if root:
                candidates.append(Path(root) / "Git" / "bin" / "bash.exe")
    discovered = shutil.which("bash")
    if discovered:
        candidates.append(Path(discovered))
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    pytest.skip("bash is required for the protected workflow boundary test")


def _shell_path(path: Path) -> str:
    resolved = path.resolve().as_posix()
    if not _is_windows_platform():
        return resolved
    drive, suffix = resolved.split(":", 1)
    return f"/{drive.lower()}{suffix}"


def _fake_uv(bin_root: Path) -> Path:
    executable = bin_root / "uv"
    executable.write_text(
        """#!/usr/bin/env bash
set -u
printf '%s\n' "$PRIVATE_NODE_SENTINEL"
printf '%s\n' "$PRIVATE_NODE_SENTINEL" >&2
if [[ "${1:-}" == "pip" ]]; then
  spec_path=""
  previous=""
  for argument in "$@"; do
    if [[ "$previous" == "--requirement" ]]; then
      spec_path="$argument"
    fi
    previous="$argument"
  done
  package_spec=""
  IFS= read -r package_spec <"$spec_path"
  printf '%s\n' "$package_spec"
  printf '%s\n' "$package_spec" >&2
  exit "$FAKE_INSTALL_EXIT"
fi
exit "$FAKE_TEST_EXIT"
""",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    return executable


def _protected_environment(
    *,
    fake_bin: Path,
    runner_temp: Path,
    install_exit: int,
    test_exit: int,
) -> Mapping[str, str]:
    environment = dict(os.environ)
    environment.update(
        {
            "FAKE_INSTALL_EXIT": str(install_exit),
            "FAKE_TEST_EXIT": str(test_exit),
            "HOLDOUT_PACKAGE_SPEC": _PACKAGE_SECRET,
            "PRIVATE_NODE_SENTINEL": _PRIVATE_NODE,
            "RUNNER_TEMP": _shell_path(runner_temp),
        }
    )
    if _is_windows_platform():
        environment["PATH"] = f"{_shell_path(fake_bin)}:/usr/bin:/bin"
    else:
        environment["PATH"] = os.pathsep.join(
            (_shell_path(fake_bin), os.environ.get("PATH", ""))
        )
    return environment


@pytest.mark.parametrize(
    ("install_exit", "test_exit", "expected_lines"),
    [
        (1, 0, ("Protected holdout package installation failed.",)),
        (
            0,
            1,
            (
                "Protected holdout package installation succeeded.",
                "Protected holdout conformance failed.",
            ),
        ),
        (
            0,
            0,
            (
                "Protected holdout package installation succeeded.",
                "Protected holdout conformance succeeded.",
            ),
        ),
    ],
    ids=["install_failure", "test_failure", "success"],
)
def test_protected_script_never_reflects_child_output(
    install_exit: int,
    test_exit: int,
    expected_lines: tuple[str, ...],
    tmp_path: Path,
) -> None:
    """Secrets and private node IDs stay hidden for every exit path."""
    root = Path(__file__).parents[1]
    script = root / ".github" / "scripts" / "run-protected-holdout.sh"
    fake_bin = tmp_path / "fake-bin"
    runner_temp = tmp_path / "runner-temp"
    fake_bin.mkdir()
    runner_temp.mkdir()
    _fake_uv(fake_bin)
    bash = _bash_executable()

    completed = subprocess.run(  # noqa: S603
        (str(bash), _shell_path(script)),
        cwd=root,
        env=_protected_environment(
            fake_bin=fake_bin,
            runner_temp=runner_temp,
            install_exit=install_exit,
            test_exit=test_exit,
        ),
        capture_output=True,
        check=False,
        text=True,
        timeout=15,
    )

    output = completed.stdout + completed.stderr
    assert output.strip().splitlines() == list(expected_lines)
    assert _PACKAGE_SECRET not in output
    assert "private-package-name" not in output
    assert _PRIVATE_NODE not in output
    assert not tuple(runner_temp.iterdir())
    assert completed.returncode == (0 if install_exit == test_exit == 0 else 1)


def test_protected_script_rejects_multiline_package_spec_before_uv(
    tmp_path: Path,
) -> None:
    """A secret cannot inject an extra requirement or shell-visible line."""
    root = Path(__file__).parents[1]
    script = root / ".github" / "scripts" / "run-protected-holdout.sh"
    fake_bin = tmp_path / "fake-bin"
    runner_temp = tmp_path / "runner-temp"
    fake_bin.mkdir()
    runner_temp.mkdir()
    _fake_uv(fake_bin)
    environment = dict(
        _protected_environment(
            fake_bin=fake_bin,
            runner_temp=runner_temp,
            install_exit=0,
            test_exit=0,
        )
    )
    environment["HOLDOUT_PACKAGE_SPEC"] = f"{_PACKAGE_SECRET}\nsecond-package"

    completed = subprocess.run(  # noqa: S603
        (str(_bash_executable()), _shell_path(script)),
        cwd=root,
        env=environment,
        capture_output=True,
        check=False,
        text=True,
        timeout=15,
    )

    output = completed.stdout + completed.stderr
    assert output.strip() == "Protected holdout package specification is invalid."
    assert _PACKAGE_SECRET not in output
    assert "second-package" not in output
    assert not tuple(runner_temp.iterdir())
    assert completed.returncode == 1
