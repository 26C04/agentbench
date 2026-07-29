"""Small hardened filesystem boundary for ephemeral CI evidence.

This is not a benchmark artifact store. It protects T18's transient
pre-upload files; qualified evidence enters the T15 store only through the
typed T16 artifact-provider boundary.
"""
# ruff: noqa: C901, PLR0912, PLR0915, PTH100, TRY300

from __future__ import annotations

import hashlib
import os
import secrets
import stat
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from collections.abc import Iterator

_FILE_ATTRIBUTE_REPARSE_POINT: Final[int] = 0x400
_HASH_CHUNK_BYTES: Final[int] = 1024 * 1024
_TEMP_ATTEMPTS: Final[int] = 32


class CiArtifactError(ValueError):
    """Reject an unsafe transient CI path without reflecting its value."""


@dataclass(frozen=True, slots=True)
class FileEvidence:
    """Verified regular-file identity projected without a local path."""

    size_bytes: int
    sha256: str


type FileIdentity = tuple[int, int, int, int]


def _canonical(path: Path) -> Path:
    if not isinstance(path, Path):
        raise CiArtifactError
    try:
        return Path(os.path.abspath(os.fspath(path)))
    except OSError, TypeError, ValueError:
        raise CiArtifactError from None


def _is_reparse(info: os.stat_result) -> bool:
    attributes = getattr(info, "st_file_attributes", 0)
    return stat.S_ISLNK(info.st_mode) or bool(
        attributes & _FILE_ATTRIBUTE_REPARSE_POINT
    )


def _identity(info: os.stat_result) -> FileIdentity:
    return (
        info.st_dev,
        info.st_ino,
        stat.S_IFMT(info.st_mode),
        getattr(info, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT,
    )


def _lstat(path: Path) -> os.stat_result:
    try:
        return path.lstat()
    except OSError, ValueError:
        raise CiArtifactError from None


def _components(path: Path) -> Iterator[Path]:
    current = Path(path.anchor)
    yield current
    for part in path.parts[1:]:
        current /= part
        yield current


def _assert_existing_chain(path: Path) -> None:
    for component in _components(path):
        try:
            info = component.lstat()
        except FileNotFoundError:
            continue
        except OSError, ValueError:
            raise CiArtifactError from None
        if _is_reparse(info):
            raise CiArtifactError


def secure_directory(path: Path, *, create: bool) -> Path:
    """Return one absolute ordinary directory, creating components one by one."""
    canonical = _canonical(path)
    chain: list[tuple[Path, FileIdentity]] = []
    parent: Path | None = None
    parent_identity: FileIdentity | None = None
    for component in _components(canonical):
        if (
            parent is not None
            and parent_identity is not None
            and _identity(_lstat(parent)) != parent_identity
        ):
            raise CiArtifactError
        try:
            info = component.lstat()
        except FileNotFoundError:
            if not create:
                raise CiArtifactError from None
            try:
                component.mkdir()
            except FileExistsError:
                pass
            except OSError:
                raise CiArtifactError from None
            info = _lstat(component)
        except OSError:
            raise CiArtifactError from None
        if _is_reparse(info) or not stat.S_ISDIR(info.st_mode):
            raise CiArtifactError
        identity = _identity(info)
        chain.append((component, identity))
        parent = component
        parent_identity = identity
    for component, expected in chain:
        if _identity(_lstat(component)) != expected:
            raise CiArtifactError
    return canonical


def _secure_regular_identity(
    path: Path,
    *,
    require_single_link: bool,
) -> tuple[Path, FileIdentity, int]:
    canonical = _canonical(path)
    _assert_existing_chain(canonical)
    info = _lstat(canonical)
    if (
        _is_reparse(info)
        or not stat.S_ISREG(info.st_mode)
        or (require_single_link and info.st_nlink != 1)
        or info.st_size < 0
    ):
        raise CiArtifactError
    return canonical, _identity(info), info.st_size


def _open_readonly(path: Path) -> int:
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        return os.open(path, flags)
    except OSError, ValueError:
        raise CiArtifactError from None


def _verify_open_file(
    descriptor: int,
    *,
    path: Path,
    expected: FileIdentity,
    require_single_link: bool,
) -> os.stat_result:
    try:
        opened = os.fstat(descriptor)
    except OSError:
        raise CiArtifactError from None
    if (
        _identity(opened) != expected
        or _is_reparse(opened)
        or not stat.S_ISREG(opened.st_mode)
        or (require_single_link and opened.st_nlink != 1)
    ):
        raise CiArtifactError
    current = _lstat(path)
    if _identity(current) != expected:
        raise CiArtifactError
    _assert_existing_chain(path)
    return opened


def _read_descriptor_bounded(descriptor: int, *, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    remaining = max_bytes + 1
    while remaining:
        try:
            chunk = os.read(descriptor, min(_HASH_CHUNK_BYTES, remaining))
        except OSError:
            raise CiArtifactError from None
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _read_bounded_file(
    path: Path,
    *,
    max_bytes: int,
    require_single_link: bool,
) -> bytes:
    if type(max_bytes) is not int or max_bytes < 1:
        raise CiArtifactError
    canonical, expected, declared_size = _secure_regular_identity(
        path,
        require_single_link=require_single_link,
    )
    if declared_size > max_bytes:
        raise CiArtifactError
    descriptor = _open_readonly(canonical)
    try:
        _verify_open_file(
            descriptor,
            path=canonical,
            expected=expected,
            require_single_link=require_single_link,
        )
        content = _read_descriptor_bounded(descriptor, max_bytes=max_bytes)
        if len(content) != declared_size:
            raise CiArtifactError
        try:
            os.lseek(descriptor, 0, os.SEEK_SET)
        except OSError:
            raise CiArtifactError from None
        if _read_descriptor_bounded(descriptor, max_bytes=max_bytes) != content:
            raise CiArtifactError
        opened = _verify_open_file(
            descriptor,
            path=canonical,
            expected=expected,
            require_single_link=require_single_link,
        )
        if opened.st_size != len(content):
            raise CiArtifactError
        return content
    finally:
        with suppress(OSError):
            os.close(descriptor)


def _hash_descriptor_bounded(
    descriptor: int,
    *,
    max_bytes: int,
) -> FileEvidence:
    digest = hashlib.sha256()
    size = 0
    while True:
        try:
            chunk = os.read(descriptor, _HASH_CHUNK_BYTES)
        except OSError:
            raise CiArtifactError from None
        if not chunk:
            break
        size += len(chunk)
        if size > max_bytes:
            raise CiArtifactError
        digest.update(chunk)
    return FileEvidence(size_bytes=size, sha256=digest.hexdigest())


def hash_bounded_file(path: Path, *, max_bytes: int) -> FileEvidence:
    """Hash twice and reject same-size in-place mutation during the read."""
    if type(max_bytes) is not int or max_bytes < 1:
        raise CiArtifactError
    canonical, expected, declared_size = _secure_regular_identity(
        path,
        require_single_link=True,
    )
    if declared_size > max_bytes:
        raise CiArtifactError
    descriptor = _open_readonly(canonical)
    try:
        _verify_open_file(
            descriptor,
            path=canonical,
            expected=expected,
            require_single_link=True,
        )
        evidence = _hash_descriptor_bounded(descriptor, max_bytes=max_bytes)
        try:
            os.lseek(descriptor, 0, os.SEEK_SET)
        except OSError:
            raise CiArtifactError from None
        repeated = _hash_descriptor_bounded(descriptor, max_bytes=max_bytes)
        opened = _verify_open_file(
            descriptor,
            path=canonical,
            expected=expected,
            require_single_link=True,
        )
        if (
            evidence != repeated
            or evidence.size_bytes != declared_size
            or opened.st_size != declared_size
        ):
            raise CiArtifactError
        return evidence
    finally:
        with suppress(OSError):
            os.close(descriptor)


def read_bounded_file(path: Path, *, max_bytes: int) -> bytes:
    """Read one single-link artifact twice with pre/open/post verification."""
    return _read_bounded_file(
        path,
        max_bytes=max_bytes,
        require_single_link=True,
    )


def read_bounded_dependency_file(path: Path, *, max_bytes: int) -> bytes:
    """Snapshot a possibly cache-hardlinked dependency without alias trust.

    The parsed identity and digest must be derived only from the returned
    double-read bytes. Callers must never later claim the path itself was
    immutable.
    """
    return _read_bounded_file(
        path,
        max_bytes=max_bytes,
        require_single_link=False,
    )


def _write_all(descriptor: int, content: bytes) -> None:
    view = memoryview(content)
    written = 0
    while written < len(view):
        try:
            count = os.write(descriptor, view[written:])
        except OSError:
            raise CiArtifactError from None
        if count <= 0:
            raise CiArtifactError
        written += count
    try:
        os.fsync(descriptor)
    except OSError:
        raise CiArtifactError from None


def _owned_unlink(path: Path, expected: FileIdentity) -> None:
    try:
        current = path.lstat()
    except FileNotFoundError:
        return
    except OSError:
        return
    if _identity(current) != expected or _is_reparse(current):
        return
    try:
        path.unlink()
    except OSError:
        return


def write_exclusive_file(
    path: Path,
    content: bytes,
    *,
    max_bytes: int,
) -> FileEvidence:
    """Durably publish bytes without following aliases or replacing a file."""
    if (
        not isinstance(content, bytes)
        or type(max_bytes) is not int
        or max_bytes < 1
        or len(content) > max_bytes
    ):
        raise CiArtifactError
    canonical = _canonical(path)
    parent = secure_directory(canonical.parent, create=True)
    parent_identity = _identity(_lstat(parent))
    try:
        canonical.lstat()
    except FileNotFoundError:
        pass
    except OSError:
        raise CiArtifactError from None
    else:
        raise FileExistsError

    descriptor: int | None = None
    temporary: Path | None = None
    temporary_identity: FileIdentity | None = None
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    for _ in range(_TEMP_ATTEMPTS):
        candidate = parent / f".agentbench-ci-{secrets.token_hex(16)}.tmp"
        try:
            descriptor = os.open(candidate, flags, 0o600)
        except FileExistsError:
            continue
        except OSError:
            raise CiArtifactError from None
        temporary = candidate
        opened = os.fstat(descriptor)
        if _is_reparse(opened) or not stat.S_ISREG(opened.st_mode):
            os.close(descriptor)
            raise CiArtifactError
        temporary_identity = _identity(opened)
        break
    if descriptor is None or temporary is None or temporary_identity is None:
        raise CiArtifactError

    published_identity: FileIdentity | None = None
    succeeded = False
    try:
        try:
            _write_all(descriptor, content)
            opened = os.fstat(descriptor)
            if (
                _identity(opened) != temporary_identity
                or opened.st_size != len(content)
                or _identity(_lstat(parent)) != parent_identity
            ):
                raise CiArtifactError
        finally:
            with suppress(OSError):
                os.close(descriptor)
        try:
            os.link(
                temporary,
                canonical,
                src_dir_fd=None,
                dst_dir_fd=None,
                follow_symlinks=False,
            )
        except TypeError:
            os.link(temporary, canonical)
        published = _lstat(canonical)
        published_identity = _identity(published)
        if (
            published_identity != temporary_identity
            or _is_reparse(published)
            or not stat.S_ISREG(published.st_mode)
            or _identity(_lstat(parent)) != parent_identity
        ):
            raise CiArtifactError
        _owned_unlink(temporary, temporary_identity)
        evidence = hash_bounded_file(canonical, max_bytes=max_bytes)
        if evidence.sha256 != hashlib.sha256(
            content
        ).hexdigest() or evidence.size_bytes != len(content):
            raise CiArtifactError
        succeeded = True
        return evidence
    except FileExistsError:
        raise
    except OSError:
        raise CiArtifactError from None
    finally:
        _owned_unlink(temporary, temporary_identity)
        if not succeeded and published_identity == temporary_identity:
            try:
                current_parent = _identity(_lstat(parent))
                current_target = _identity(_lstat(canonical))
            except CiArtifactError:
                pass
            else:
                if (
                    current_parent == parent_identity
                    and current_target == published_identity
                ):
                    _owned_unlink(canonical, published_identity)


def unlink_verified_regular_file(path: Path, *, max_bytes: int) -> None:
    """Remove only the exact regular file that was just verified."""
    canonical, expected, _ = _secure_regular_identity(
        path,
        require_single_link=True,
    )
    hash_bounded_file(canonical, max_bytes=max_bytes)
    try:
        current = canonical.lstat()
    except OSError:
        raise CiArtifactError from None
    if _identity(current) != expected:
        raise CiArtifactError
    try:
        canonical.unlink()
    except OSError:
        raise CiArtifactError from None


__all__ = [
    "CiArtifactError",
    "FileEvidence",
    "hash_bounded_file",
    "read_bounded_dependency_file",
    "read_bounded_file",
    "secure_directory",
    "unlink_verified_regular_file",
    "write_exclusive_file",
]
