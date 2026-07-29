"""TOCTOU regressions for browser dependency and executable provenance."""
# ruff: noqa: SLF001

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from agentbench import browser_ci
from agentbench.browser_ci import (
    BrowserCiConfigurationError,
    BrowserRuntimeLock,
)
from agentbench.ci_artifacts import (
    FileEvidence,
    read_bounded_dependency_file,
    read_bounded_file,
)

if TYPE_CHECKING:
    from types import TracebackType

_LOCK = BrowserRuntimeLock(
    playwright_python="1.61.0",
    chromium_revision="1228",
    chromium_version="149.0.7827.55",
)


def _lock_bytes(lock: BrowserRuntimeLock) -> bytes:
    return json.dumps(lock.to_json_value(), separators=(",", ":")).encode()


def test_lock_parse_and_digest_use_one_verified_snapshot(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Mutation after the bounded read cannot split parsed identity and digest."""
    original = _lock_bytes(_LOCK)
    replacement = _lock_bytes(
        BrowserRuntimeLock(
            playwright_python="1.61.0",
            chromium_revision="1229",
            chromium_version="149.0.7827.55",
        )
    )
    assert len(original) == len(replacement)
    path = tmp_path / "browser-lock.json"
    path.write_bytes(original)
    bounded_read = read_bounded_file
    calls = 0

    def read_then_mutate(source: Path, *, max_bytes: int) -> bytes:
        nonlocal calls
        content = bounded_read(source, max_bytes=max_bytes)
        calls += 1
        source.write_bytes(replacement)
        return content

    monkeypatch.setattr(browser_ci, "read_bounded_file", read_then_mutate)

    parsed, evidence = BrowserRuntimeLock.read_with_evidence(path)

    assert calls == 1
    assert parsed == _LOCK
    assert evidence == FileEvidence(
        size_bytes=len(original),
        sha256=hashlib.sha256(original).hexdigest(),
    )
    assert path.read_bytes() == replacement


def test_installed_metadata_parse_and_digest_use_one_snapshot(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Installed browsers.json cannot change between parse and evidence hash."""
    original = json.dumps(
        {
            "browsers": [
                {
                    "name": "chromium",
                    "revision": "1228",
                    "browserVersion": "149.0.7827.55",
                }
            ]
        },
        separators=(",", ":"),
    ).encode()
    replacement = original.replace(b'"1228"', b'"1229"')
    path = tmp_path / "browsers.json"
    path.write_bytes(original)
    bounded_read = read_bounded_dependency_file
    calls = 0

    def read_then_mutate(source: Path, *, max_bytes: int) -> bytes:
        nonlocal calls
        content = bounded_read(source, max_bytes=max_bytes)
        calls += 1
        source.write_bytes(replacement)
        return content

    monkeypatch.setattr(browser_ci, "_browser_metadata_path", lambda: path)
    monkeypatch.setattr(browser_ci, "version", lambda _package: "1.61.0")
    monkeypatch.setattr(
        browser_ci,
        "read_bounded_dependency_file",
        read_then_mutate,
    )

    parsed, evidence = browser_ci._installed_browser_metadata()

    assert calls == 1
    assert parsed == _LOCK
    assert evidence.sha256 == hashlib.sha256(original).hexdigest()
    assert path.read_bytes() == replacement


@dataclass(slots=True)
class _FakeBrowser:
    version: str

    def close(self) -> None:
        return


@dataclass(slots=True)
class _MutatingChromium:
    executable_path: str

    def launch(self, *, headless: bool) -> _FakeBrowser:
        assert headless is True
        Path(self.executable_path).write_bytes(b"changed executable")
        return _FakeBrowser(_LOCK.chromium_version)


@dataclass(slots=True)
class _FakeRuntime:
    chromium: _MutatingChromium


@dataclass(slots=True)
class _FakePlaywrightContext:
    runtime: _FakeRuntime

    def __enter__(self) -> _FakeRuntime:
        return self.runtime

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exception_type, exception, traceback


def test_executable_mutation_during_launch_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Pre-launch executable evidence must equal the post-close evidence."""
    executable_root = tmp_path / "chromium-1228"
    executable_root.mkdir()
    executable = executable_root / "chrome.exe"
    executable.write_bytes(b"original executable")
    metadata = FileEvidence(size_bytes=1, sha256="0" * 64)
    context = _FakePlaywrightContext(_FakeRuntime(_MutatingChromium(str(executable))))
    monkeypatch.setattr(
        browser_ci,
        "_installed_browser_metadata",
        lambda: (_LOCK, metadata),
    )
    import playwright.sync_api  # noqa: PLC0415

    monkeypatch.setattr(playwright.sync_api, "sync_playwright", lambda: context)

    with pytest.raises(
        BrowserCiConfigurationError,
        match="chromium executable changed during launch",
    ):
        browser_ci.collect_installed_browser_evidence(_LOCK)
