"""Adversarial filesystem tests for T18's ephemeral artifact boundary."""
# ruff: noqa: SLF001, TC003

from __future__ import annotations

import os
import stat
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest

import agentbench.ci_artifacts as artifacts
from agentbench.ci_artifacts import (
    CiArtifactError,
    hash_bounded_file,
    read_bounded_dependency_file,
    read_bounded_file,
    secure_directory,
    write_exclusive_file,
)

if TYPE_CHECKING:
    from collections.abc import Callable


def test_identity_ignores_mutable_attributes_but_tracks_reparse() -> None:
    """Windows metadata churn cannot impersonate or invalidate one inode."""

    def information(attributes: int) -> os.stat_result:
        return cast(
            "os.stat_result",
            SimpleNamespace(
                st_dev=7,
                st_ino=11,
                st_mode=0o100600,
                st_file_attributes=attributes,
            ),
        )

    archive = information(0x20)
    not_content_indexed = information(0x10000020)
    reparse = information(0x420)

    assert artifacts._identity(archive) == artifacts._identity(not_content_indexed)
    assert artifacts._identity(archive) != artifacts._identity(reparse)
    assert artifacts._is_reparse(reparse)


def test_exclusive_write_handles_short_writes_and_never_clobbers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The write loop handles partial OS writes and publication is no-clobber."""
    target = tmp_path / "evidence.json"
    content = b'{"schema_version":1}\n'
    original_write = os.write

    def short_write(descriptor: int, value: bytes | memoryview) -> int:
        bounded = value[: max(1, len(value) // 2)]
        return original_write(descriptor, bounded)

    monkeypatch.setattr(os, "write", short_write)
    evidence = write_exclusive_file(target, content, max_bytes=1024)

    assert evidence == hash_bounded_file(target, max_bytes=1024)
    assert read_bounded_file(target, max_bytes=1024) == content
    assert target.stat().st_nlink == 1
    with pytest.raises(FileExistsError):
        write_exclusive_file(target, b"replacement", max_bytes=1024)
    assert target.read_bytes() == content
    assert not tuple(tmp_path.glob(".agentbench-ci-*.tmp"))


@pytest.mark.parametrize("operation", ["read", "hash"])
def test_same_size_in_place_mutation_is_rejected(
    operation: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Double-read verification detects mutation that preserves inode and size."""
    target = tmp_path / "mutable.bin"
    target.write_bytes(b"A" * 64)
    if operation == "read":
        original: Callable[..., object] = artifacts._read_descriptor_bounded
        attribute = "_read_descriptor_bounded"
    else:
        original = artifacts._hash_descriptor_bounded
        attribute = "_hash_descriptor_bounded"
    calls = 0

    def mutate_after_first(
        descriptor: int,
        *,
        max_bytes: int,
    ) -> object:
        nonlocal calls
        result = original(descriptor, max_bytes=max_bytes)
        calls += 1
        if calls == 1:
            target.write_bytes(b"B" * 64)
        return result

    monkeypatch.setattr(artifacts, attribute, mutate_after_first)
    with pytest.raises(CiArtifactError):
        (
            read_bounded_file(target, max_bytes=1024)
            if operation == "read"
            else hash_bounded_file(target, max_bytes=1024)
        )


def test_hardlink_and_directory_aliases_are_rejected(tmp_path: Path) -> None:
    """A multiply linked file can never become evidence."""
    source = tmp_path / "source.bin"
    alias = tmp_path / "alias.bin"
    source.write_bytes(b"content")
    os.link(source, alias)

    with pytest.raises(CiArtifactError):
        read_bounded_file(source, max_bytes=1024)
    with pytest.raises(CiArtifactError):
        hash_bounded_file(alias, max_bytes=1024)
    assert read_bounded_dependency_file(alias, max_bytes=1024) == b"content"


def test_symlink_file_and_directory_are_rejected(tmp_path: Path) -> None:
    """Link and reparse aliases fail before reading or creating artifacts."""
    real_directory = tmp_path / "real"
    real_directory.mkdir()
    real_file = real_directory / "value.bin"
    real_file.write_bytes(b"value")
    file_link = tmp_path / "file-link"
    directory_link = tmp_path / "directory-link"
    try:
        file_link.symlink_to(real_file)
        directory_link.symlink_to(real_directory, target_is_directory=True)
    except OSError:
        pytest.skip("this Windows account cannot create symbolic links")

    with pytest.raises(CiArtifactError):
        read_bounded_file(file_link, max_bytes=1024)
    with pytest.raises(CiArtifactError):
        secure_directory(directory_link, create=False)
    with pytest.raises(CiArtifactError):
        write_exclusive_file(directory_link / "new", b"value", max_bytes=1024)


def test_failed_post_publish_verification_does_not_delete_replaced_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Cleanup unlinks only the inode published by the current operation."""
    target = tmp_path / "artifact.bin"
    unrelated = b"unrelated replacement"

    original_identity = artifacts._identity

    def reused_regular_identity(info: os.stat_result) -> tuple[int, int, int, int]:
        identity = original_identity(info)
        if stat.S_ISREG(info.st_mode):
            return (identity[0], 1, identity[2], identity[3])
        return identity

    def replace_then_fail(_path: Path, *, max_bytes: int) -> object:
        del max_bytes
        target.unlink()
        target.write_bytes(unrelated)
        raise CiArtifactError

    monkeypatch.setattr(artifacts, "hash_bounded_file", replace_then_fail)
    monkeypatch.setattr(artifacts, "_identity", reused_regular_identity)

    with pytest.raises(CiArtifactError):
        write_exclusive_file(target, b"ours", max_bytes=1024)

    assert target.read_bytes() == unrelated
    assert not tuple(tmp_path.glob(".agentbench-ci-*.tmp"))


def test_failed_post_publish_verification_retains_owned_target(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An uncertain post-publish failure leaves no destructive cleanup race."""
    target = tmp_path / "artifact.bin"
    content = b"sanitized evidence"

    def fail_verification(_path: Path, *, max_bytes: int) -> object:
        del max_bytes
        raise CiArtifactError

    monkeypatch.setattr(artifacts, "hash_bounded_file", fail_verification)

    with pytest.raises(CiArtifactError):
        write_exclusive_file(target, content, max_bytes=1024)

    assert target.read_bytes() == content
    with pytest.raises(FileExistsError):
        write_exclusive_file(target, b"replacement", max_bytes=1024)
    assert target.read_bytes() == content
    assert not tuple(tmp_path.glob(".agentbench-ci-*.tmp"))
