"""Windows final-evaluation isolation policy and read-only ACL verification."""

from __future__ import annotations

import base64
import binascii
import ctypes
import hashlib
import hmac
import json
import math
import ntpath
import os
import re
import stat
import subprocess
import threading
import time
import unicodedata
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path, PureWindowsPath
from typing import BinaryIO, Final, Protocol, cast
from urllib.parse import unquote


class IsolationResource(StrEnum):
    """Logical filesystem areas in the sealed final-run boundary."""

    HOLDOUT_PACKAGE = "holdout_package"
    GROUND_TRUTH = "ground_truth"
    SIMULATOR_STATE = "simulator_state"
    BROWSER_PROFILE = "browser_profile"
    RAW_TRACES = "raw_traces"
    AGGREGATE_OUTPUT = "aggregate_output"


class IsolationRole(StrEnum):
    """Runtime roles whose effective access is independently checked."""

    RUNNER = "runner"
    AGENT = "agent"
    REVIEWER = "reviewer"


class IsolationReasonCode(StrEnum):
    """Stable, value-hiding configuration and verification diagnostics."""

    INVALID_CONFIGURATION = "isolation.invalid_configuration"
    INVALID_SCHEMA_VERSION = "isolation.invalid_schema_version"
    UNKNOWN_FIELD = "isolation.unknown_field"
    MISSING_ROLE = "isolation.missing_role"
    MISSING_RESOURCE = "isolation.missing_resource"
    INVALID_ACCOUNT = "isolation.invalid_account"
    INVALID_PATH = "isolation.invalid_path"
    DUPLICATE_ACCOUNT = "isolation.duplicate_account"
    DUPLICATE_PATH = "isolation.duplicate_path"
    ACCESSCHK_NOT_AVAILABLE = "isolation.accesschk_not_available"
    ACCESSCHK_FAILED = "isolation.accesschk_failed"
    INVALID_ACCESSCHK_OUTPUT = "isolation.invalid_accesschk_output"
    ACCESS_MISMATCH = "isolation.access_mismatch"


@dataclass(slots=True)
class IsolationError(ValueError):
    """Stable isolation failure that never reflects configuration values."""

    reason_code: IsolationReasonCode

    def __str__(self) -> str:
        """Render only the stable reason code."""
        return self.reason_code.value


@dataclass(frozen=True, slots=True)
class EffectiveAccess:
    """Effective read/write access reported by AccessChk."""

    readable: bool
    writable: bool

    def __post_init__(self) -> None:
        """Reject truthy impostors at the trust boundary."""
        if not isinstance(self.readable, bool) or not isinstance(self.writable, bool):
            raise IsolationError(IsolationReasonCode.INVALID_ACCESSCHK_OUTPUT)

    @property
    def label(self) -> str:
        """Return a stable compact access label."""
        if self.readable and self.writable:
            return "read_write"
        if self.readable:
            return "read"
        if self.writable:
            return "write"
        return "none"


NO_ACCESS: Final = EffectiveAccess(readable=False, writable=False)
READ_ACCESS: Final = EffectiveAccess(readable=True, writable=False)
READ_WRITE_ACCESS: Final = EffectiveAccess(readable=True, writable=True)


_EXPECTED_ACCESS: Final[
    dict[IsolationResource, dict[IsolationRole, EffectiveAccess]]
] = {
    IsolationResource.HOLDOUT_PACKAGE: {
        IsolationRole.RUNNER: READ_ACCESS,
        IsolationRole.AGENT: NO_ACCESS,
        IsolationRole.REVIEWER: NO_ACCESS,
    },
    IsolationResource.GROUND_TRUTH: {
        IsolationRole.RUNNER: READ_ACCESS,
        IsolationRole.AGENT: NO_ACCESS,
        IsolationRole.REVIEWER: NO_ACCESS,
    },
    IsolationResource.SIMULATOR_STATE: {
        IsolationRole.RUNNER: READ_WRITE_ACCESS,
        IsolationRole.AGENT: NO_ACCESS,
        IsolationRole.REVIEWER: NO_ACCESS,
    },
    IsolationResource.BROWSER_PROFILE: {
        IsolationRole.RUNNER: READ_WRITE_ACCESS,
        IsolationRole.AGENT: NO_ACCESS,
        IsolationRole.REVIEWER: NO_ACCESS,
    },
    IsolationResource.RAW_TRACES: {
        IsolationRole.RUNNER: READ_WRITE_ACCESS,
        IsolationRole.AGENT: NO_ACCESS,
        IsolationRole.REVIEWER: NO_ACCESS,
    },
    IsolationResource.AGGREGATE_OUTPUT: {
        IsolationRole.RUNNER: READ_WRITE_ACCESS,
        IsolationRole.AGENT: NO_ACCESS,
        IsolationRole.REVIEWER: READ_ACCESS,
    },
}

_CONFIG_FIELDS: Final = frozenset({"schema_version", "accounts", "resources"})
_ACCOUNT_FORBIDDEN_CHARACTERS: Final = frozenset('"/[]:;|=,+*?<>')
_MAX_ACCOUNT_LENGTH: Final = 256
_FIRST_CONTROL_CODEPOINT: Final = 32
_ACCESS_LINE: Final = re.compile(r"^(?P<flags>[RW ]{2}) (?P<path>.+)$")
_MAX_ACCESSCHK_OUTPUT: Final = 65_536
_ACCESSCHK_TIMEOUT_SECONDS: Final = 30
_ACCESSCHK_CLEANUP_TIMEOUT_SECONDS: Final = 5
_ACCESSCHK_PIPE_CHUNK_BYTES: Final = 8_192
_MAX_ACCESSCHK_EXECUTABLE_BYTES: Final = 67_108_864
_HASH_CHUNK_BYTES: Final = 1_048_576
_SHA256 = re.compile(r"[0-9A-Fa-f]{64}")
_MAX_CONFIGURATION_BYTES: Final = 131_072
_PAIR_SIZE: Final = 2
_LOCAL_DRIVE: Final = re.compile(r"[A-Za-z]:")
_INVALID_PATH_CHARACTERS: Final = frozenset('<>:"/|?*')
_RESERVED_COMPONENTS: Final = frozenset(
    {"aux", "con", "nul", "prn"}
    | {f"com{number}" for number in range(1, 10)}
    | {f"lpt{number}" for number in range(1, 10)}
)
_REPARSE_POINT_ATTRIBUTE: Final = getattr(
    stat,
    "FILE_ATTRIBUTE_REPARSE_POINT",
    0x400,
)
_MAX_LAUNCH_VALUE_BYTES: Final = 65_536
_MAX_LAUNCH_TOTAL_BYTES: Final = 262_144
_MAX_LAUNCH_ARGUMENTS: Final = 256
_MAX_ENVIRONMENT_NAME_BYTES: Final = 32_767
_SAFE_AGENT_ENVIRONMENT_NAMES: Final = frozenset(
    {
        "comspec",
        "lang",
        "lc_all",
        "path",
        "pathext",
        "systemroot",
        "temp",
        "tmp",
        "tz",
        "windir",
    }
)
_MAX_DECODE_ROUNDS: Final = 8
_MAX_INSPECTION_VARIANTS: Final = 64
_ESCAPED_CODEPOINT: Final = re.compile(
    r"""\\(?:u[0-9A-Fa-f]{4}|U[0-9A-Fa-f]{8}|x[0-9A-Fa-f]{2}|["\\/bfnrt])"""
)
_HEX_TOKEN: Final = re.compile(r"(?<![0-9A-Fa-f])[0-9A-Fa-f]{8,}(?![0-9A-Fa-f])")
_BASE64_TOKEN: Final = re.compile(
    r"(?<![A-Za-z0-9+/_-])[A-Za-z0-9+/_-]{8,}={0,2}(?![A-Za-z0-9+/_=-])"
)


@dataclass(frozen=True, slots=True)
class IsolationConfiguration:
    """Validated local account names and absolute NTFS paths."""

    accounts: tuple[tuple[IsolationRole, str], ...]
    resources: tuple[tuple[IsolationResource, PureWindowsPath], ...]

    def __post_init__(self) -> None:
        """Require complete, canonical, deeply immutable mappings."""
        if (
            not isinstance(self.accounts, tuple)
            or not isinstance(self.resources, tuple)
            or any(
                not isinstance(item, tuple) or len(item) != _PAIR_SIZE
                for item in (*self.accounts, *self.resources)
            )
        ):
            raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION)
        try:
            accounts = tuple(
                (role, _parse_account(account)) for role, account in self.accounts
            )
            resources = tuple(
                (resource, _parse_path(str(path)))
                for resource, path in self.resources
                if isinstance(path, PureWindowsPath)
            )
        except TypeError, ValueError:
            raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION) from None
        if (
            tuple(role for role, _ in accounts) != tuple(IsolationRole)
            or len(resources) != len(self.resources)
            or tuple(resource for resource, _ in resources) != tuple(IsolationResource)
            or any(
                parsed != original
                for (_, parsed), (_, original) in zip(
                    resources,
                    self.resources,
                    strict=True,
                )
            )
        ):
            raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION)
        if len({account.casefold() for _, account in accounts}) != len(accounts):
            raise IsolationError(IsolationReasonCode.DUPLICATE_ACCOUNT)
        if len({_normalize_path(str(path)) for _, path in resources}) != len(resources):
            raise IsolationError(IsolationReasonCode.DUPLICATE_PATH)

    def account_for(self, role: IsolationRole) -> str:
        """Return the configured Windows account for a logical role."""
        return dict(self.accounts)[role]

    def path_for(self, resource: IsolationResource) -> PureWindowsPath:
        """Return the configured absolute path for a logical resource."""
        return dict(self.resources)[resource]


def _mapping(value: object) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION)
    if any(not isinstance(key, str) for key in value):
        raise IsolationError(IsolationReasonCode.UNKNOWN_FIELD)
    return cast("Mapping[str, object]", value)


def _exact_keys(
    values: Mapping[str, object],
    expected: frozenset[str],
    *,
    missing_reason: IsolationReasonCode,
) -> None:
    if set(values).difference(expected):
        raise IsolationError(IsolationReasonCode.UNKNOWN_FIELD)
    if expected.difference(values):
        raise IsolationError(missing_reason)


def _parse_account(value: object) -> str:
    if (
        not isinstance(value, str)
        or not value
        or len(value) > _MAX_ACCOUNT_LENGTH
        or value != value.strip()
        or value.startswith("-")
        or any(
            ord(character) < _FIRST_CONTROL_CODEPOINT
            or character in _ACCOUNT_FORBIDDEN_CHARACTERS
            for character in value
        )
    ):
        raise IsolationError(IsolationReasonCode.INVALID_ACCOUNT)
    return value


def _parse_path(value: object) -> PureWindowsPath:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or "/" in value
        or any(ord(character) < _FIRST_CONTROL_CODEPOINT for character in value)
    ):
        raise IsolationError(IsolationReasonCode.INVALID_PATH)
    drive, remainder = ntpath.splitdrive(value)
    if (
        _LOCAL_DRIVE.fullmatch(drive) is None
        or not remainder.startswith("\\")
        or remainder.startswith("\\\\")
        or ":" in remainder
    ):
        raise IsolationError(IsolationReasonCode.INVALID_PATH)
    components = remainder[1:].split("\\")
    if not components or any(not component for component in components):
        raise IsolationError(IsolationReasonCode.INVALID_PATH)
    for component in components:
        normalized = unicodedata.normalize("NFKC", component)
        stem = normalized.split(".", maxsplit=1)[0].rstrip(" ").casefold()
        if (
            normalized != component
            or component in {".", ".."}
            or component.endswith((".", " "))
            or any(character in _INVALID_PATH_CHARACTERS for character in component)
            or any(ord(character) < _FIRST_CONTROL_CODEPOINT for character in component)
            or stem in _RESERVED_COMPONENTS
        ):
            raise IsolationError(IsolationReasonCode.INVALID_PATH)
    return PureWindowsPath(f"{drive[0].upper()}:{remainder}")


def isolation_configuration_from_mapping(
    value: Mapping[str, object],
) -> IsolationConfiguration:
    """Parse the verifier configuration without accepting partial policy."""
    values = _mapping(value)
    _exact_keys(
        values,
        _CONFIG_FIELDS,
        missing_reason=IsolationReasonCode.INVALID_CONFIGURATION,
    )
    if type(values["schema_version"]) is not int or values["schema_version"] != 1:
        raise IsolationError(IsolationReasonCode.INVALID_SCHEMA_VERSION)

    raw_accounts = _mapping(values["accounts"])
    _exact_keys(
        raw_accounts,
        frozenset(role.value for role in IsolationRole),
        missing_reason=IsolationReasonCode.MISSING_ROLE,
    )
    accounts = tuple(
        (role, _parse_account(raw_accounts[role.value])) for role in IsolationRole
    )
    if len({account.casefold() for _, account in accounts}) != len(accounts):
        raise IsolationError(IsolationReasonCode.DUPLICATE_ACCOUNT)

    raw_resources = _mapping(values["resources"])
    _exact_keys(
        raw_resources,
        frozenset(resource.value for resource in IsolationResource),
        missing_reason=IsolationReasonCode.MISSING_RESOURCE,
    )
    resources = tuple(
        (resource, _parse_path(raw_resources[resource.value]))
        for resource in IsolationResource
    )
    if len({_normalize_path(str(path)) for _, path in resources}) != len(resources):
        raise IsolationError(IsolationReasonCode.DUPLICATE_PATH)
    return IsolationConfiguration(accounts=accounts, resources=resources)


def load_isolation_configuration(raw: str) -> IsolationConfiguration:
    """Load one strict JSON verifier configuration."""
    try:
        raw_size = len(raw.encode("utf-8"))
    except AttributeError, UnicodeError:
        raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION) from None
    if raw_size > _MAX_CONFIGURATION_BYTES:
        raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION)
    try:
        value = json.loads(
            raw,
            object_pairs_hook=_unique_json_object,
            parse_constant=_reject_json_constant,
            parse_float=_finite_json_float,
        )
    except json.JSONDecodeError, UnicodeError, ValueError:
        raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION) from None
    return isolation_configuration_from_mapping(_mapping(value))


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError
        result[key] = value
    return result


def _reject_json_constant(value: str) -> object:
    del value
    raise ValueError


def _finite_json_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError
    return parsed


def _is_reparse_point(path: Path) -> bool:
    metadata = os.lstat(path)
    return stat.S_ISLNK(metadata.st_mode) or bool(
        getattr(metadata, "st_file_attributes", 0) & _REPARSE_POINT_ATTRIBUTE
    )


def _native_path_for_windows_path(path: PureWindowsPath) -> Path:
    """Map one validated Windows path to the host filesystem representation."""
    return Path(str(path))


def _reject_reparse_points(path: Path) -> None:
    absolute = Path(os.path.abspath(path))  # noqa: PTH100 -- must not resolve links
    for candidate in reversed((absolute, *absolute.parents)):
        if _is_reparse_point(candidate):
            raise OSError


class _Kernel32(Protocol):
    def GetVolumeInformationW(self, *arguments: object) -> int:  # noqa: N802
        """Return nonzero when Windows volume metadata was populated."""
        ...


class _WinDLLFactory(Protocol):
    def __call__(
        self,
        library_name: str,
        *,
        use_last_error: bool,
    ) -> _Kernel32:
        """Load one Windows DLL with ctypes-compatible semantics."""
        ...


def _runtime_win_dll_factory() -> _WinDLLFactory | None:
    candidate = vars(ctypes).get("WinDLL")
    return cast("_WinDLLFactory", candidate) if callable(candidate) else None


def _is_ntfs_path(path: Path) -> bool:
    """Return whether a canonical local path resides on an NTFS drive root."""
    if os.name != "nt":
        return False
    drive = PureWindowsPath(str(path)).drive
    if _LOCAL_DRIVE.fullmatch(drive) is None:
        return False
    filesystem_name = ctypes.create_unicode_buffer(261)
    win_dll_factory = _runtime_win_dll_factory()
    if win_dll_factory is None:
        return False
    try:
        kernel32 = win_dll_factory("kernel32", use_last_error=True)
        result = kernel32.GetVolumeInformationW(
            f"{drive}\\",
            None,
            0,
            None,
            None,
            None,
            filesystem_name,
            len(filesystem_name),
        )
    except AttributeError, OSError, ValueError:
        return False
    return bool(result) and filesystem_name.value.casefold() == "ntfs"


def load_isolation_configuration_file(path: Path) -> IsolationConfiguration:
    """Read one bounded regular file without traversing a symlink or junction."""
    if not isinstance(path, Path):
        raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION)
    absolute = Path(os.path.abspath(path))  # noqa: PTH100 -- must not resolve links
    _reject_reparse_points(absolute)
    with absolute.open("rb") as stream:
        opened = os.fstat(stream.fileno())
        payload = stream.read(_MAX_CONFIGURATION_BYTES + 1)
    _reject_reparse_points(absolute)
    current = os.lstat(absolute)
    if (
        not stat.S_ISREG(opened.st_mode)
        or (opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino)
        or len(payload) > _MAX_CONFIGURATION_BYTES
    ):
        raise OSError
    try:
        raw = payload.decode("utf-8", errors="strict")
    except UnicodeError:
        raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION) from None
    return load_isolation_configuration(raw)


def _normalize_path(value: str) -> str:
    return unicodedata.normalize("NFKC", value).replace("/", "\\").casefold()


def parse_accesschk_output(
    raw: str, *, expected_path: PureWindowsPath
) -> EffectiveAccess:
    """Parse one compact AccessChk filesystem result.

    AccessChk prints two flag columns (``R`` and ``W``) followed by the object.
    No-access therefore has two blank columns. Banner text is rejected because
    the verifier always invokes AccessChk with ``-nobanner``.
    """
    if not isinstance(raw, str) or len(raw) > _MAX_ACCESSCHK_OUTPUT or "\x00" in raw:
        raise IsolationError(IsolationReasonCode.INVALID_ACCESSCHK_OUTPUT)
    nonempty = [line.rstrip() for line in raw.splitlines() if line.strip()]
    if len(nonempty) != 1:
        raise IsolationError(IsolationReasonCode.INVALID_ACCESSCHK_OUTPUT)
    match = _ACCESS_LINE.fullmatch(nonempty[0])
    if match is None:
        raise IsolationError(IsolationReasonCode.INVALID_ACCESSCHK_OUTPUT)
    try:
        reported_path = _parse_path(match["path"])
    except IsolationError:
        raise IsolationError(IsolationReasonCode.INVALID_ACCESSCHK_OUTPUT) from None
    if _normalize_path(str(reported_path)) != _normalize_path(str(expected_path)):
        raise IsolationError(IsolationReasonCode.INVALID_ACCESSCHK_OUTPUT)
    flags = match["flags"]
    return EffectiveAccess("R" in flags, "W" in flags)


@dataclass(frozen=True, slots=True)
class AccessChkResult:
    """Captured process output used by the verifier seam."""

    returncode: int
    stdout: str
    stderr: str = ""

    def __post_init__(self) -> None:
        """Reject forged types and oversized output at the runner seam."""
        if (
            type(self.returncode) is not int
            or not isinstance(self.stdout, str)
            or not isinstance(self.stderr, str)
        ):
            raise IsolationError(IsolationReasonCode.INVALID_ACCESSCHK_OUTPUT)
        try:
            sizes = (len(self.stdout.encode()), len(self.stderr.encode()))
        except UnicodeError:
            raise IsolationError(IsolationReasonCode.INVALID_ACCESSCHK_OUTPUT) from None
        if any(size > _MAX_ACCESSCHK_OUTPUT for size in sizes):
            raise IsolationError(IsolationReasonCode.INVALID_ACCESSCHK_OUTPUT)


class AccessChkRunner(Protocol):
    """Read-only process seam for AccessChk."""

    def __call__(self, arguments: Sequence[str]) -> AccessChkResult:
        """Run one AccessChk query without a shell."""
        ...


class AccessChkExecutableVerifier(Protocol):
    """Trusted identity boundary invoked immediately before every query."""

    def __call__(
        self,
        executable: PureWindowsPath,
        expected_sha256: str,
    ) -> None:
        """Fail unless the pinned executable identity is still trustworthy."""
        ...


@dataclass(frozen=True, slots=True)
class ResourceIdentityBindings:
    """Canonical resource-to-filesystem identities bound before verification."""

    identities: tuple[tuple[IsolationResource, tuple[int, int]], ...]

    def __post_init__(self) -> None:
        """Reject incomplete, reordered, forged, or aliased identity sets."""
        if not isinstance(self.identities, tuple) or any(
            not isinstance(item, tuple)
            or len(item) != _PAIR_SIZE
            or not isinstance(item[0], IsolationResource)
            or not isinstance(item[1], tuple)
            or len(item[1]) != _PAIR_SIZE
            or any(type(part) is not int or part < 0 for part in item[1])
            for item in self.identities
        ):
            raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION)
        if tuple(resource for resource, _ in self.identities) != tuple(
            IsolationResource
        ):
            raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION)
        if len({identity for _, identity in self.identities}) != len(self.identities):
            raise IsolationError(IsolationReasonCode.DUPLICATE_PATH)

    def identity_for(self, resource: IsolationResource) -> tuple[int, int]:
        """Return the identity bound to one canonical resource."""
        if not isinstance(resource, IsolationResource):
            raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION)
        return next(identity for item, identity in self.identities if item is resource)


class IsolationResourceVerifier(Protocol):
    """Trusted identity boundary for the six configured resource directories."""

    def bind(
        self,
        configuration: IsolationConfiguration,
    ) -> ResourceIdentityBindings:
        """Bind the complete initial set of distinct directory identities."""
        ...

    def verify(
        self,
        configuration: IsolationConfiguration,
        *,
        resource: IsolationResource,
        expected_identity: tuple[int, int],
    ) -> None:
        """Fail unless one resource still has its bound directory identity."""
        ...


def _read_resource_directory_identity(
    configuration: IsolationConfiguration,
    resource: IsolationResource,
) -> tuple[int, int]:
    if not isinstance(configuration, IsolationConfiguration) or not isinstance(
        resource, IsolationResource
    ):
        raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION)
    native_path = _native_path_for_windows_path(configuration.path_for(resource))
    if not _is_ntfs_path(native_path):
        raise IsolationError(IsolationReasonCode.INVALID_PATH)
    try:
        _reject_reparse_points(native_path)
        first = os.lstat(native_path)
        _reject_reparse_points(native_path)
        current = os.lstat(native_path)
    except OSError:
        raise IsolationError(IsolationReasonCode.INVALID_PATH) from None
    first_identity = (first.st_dev, first.st_ino)
    if (
        not stat.S_ISDIR(first.st_mode)
        or not stat.S_ISDIR(current.st_mode)
        or first_identity != (current.st_dev, current.st_ino)
    ):
        raise IsolationError(IsolationReasonCode.INVALID_PATH)
    return first_identity


def verify_resource_directories(
    configuration: IsolationConfiguration,
) -> ResourceIdentityBindings:
    """Bind all six resource paths to distinct, reparse-free directories."""
    identities = tuple(
        (resource, _read_resource_directory_identity(configuration, resource))
        for resource in IsolationResource
    )
    return ResourceIdentityBindings(identities)


def verify_resource_directory(
    configuration: IsolationConfiguration,
    *,
    resource: IsolationResource,
    expected_identity: tuple[int, int],
) -> None:
    """Recheck one resource against the exact initially bound identity."""
    if (
        not isinstance(expected_identity, tuple)
        or len(expected_identity) != _PAIR_SIZE
        or any(type(part) is not int or part < 0 for part in expected_identity)
    ):
        raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION)
    if _read_resource_directory_identity(configuration, resource) != expected_identity:
        raise IsolationError(IsolationReasonCode.INVALID_PATH)


class FilesystemIsolationResourceVerifier:
    """Production resource verifier backed by local filesystem identities."""

    def bind(
        self,
        configuration: IsolationConfiguration,
    ) -> ResourceIdentityBindings:
        """Bind all resource identities."""
        return verify_resource_directories(configuration)

    def verify(
        self,
        configuration: IsolationConfiguration,
        *,
        resource: IsolationResource,
        expected_identity: tuple[int, int],
    ) -> None:
        """Verify one bound resource identity."""
        verify_resource_directory(
            configuration,
            resource=resource,
            expected_identity=expected_identity,
        )


def verify_accesschk_executable(
    executable: PureWindowsPath,
    expected_sha256: str,
) -> None:
    """Verify one pinned regular executable without following reparse points."""
    if (
        not isinstance(executable, PureWindowsPath)
        or not isinstance(expected_sha256, str)
        or _SHA256.fullmatch(expected_sha256) is None
    ):
        raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION)
    try:
        parsed = _parse_path(str(executable))
    except IsolationError:
        raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION) from None
    if parsed != executable or parsed.suffix.casefold() != ".exe":
        raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION)

    native_path = _native_path_for_windows_path(parsed)
    try:
        _reject_reparse_points(native_path)
        digest = hashlib.sha256()
        total = 0
        too_large = False
        with native_path.open("rb") as stream:
            opened = os.fstat(stream.fileno())
            while chunk := stream.read(_HASH_CHUNK_BYTES):
                total += len(chunk)
                if total > _MAX_ACCESSCHK_EXECUTABLE_BYTES:
                    too_large = True
                    break
                digest.update(chunk)
        _reject_reparse_points(native_path)
        current = os.lstat(native_path)
    except IsolationError:
        raise
    except OSError:
        raise IsolationError(IsolationReasonCode.ACCESSCHK_NOT_AVAILABLE) from None
    if (
        too_large
        or not stat.S_ISREG(opened.st_mode)
        or not stat.S_ISREG(current.st_mode)
        or (opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino)
        or not hmac.compare_digest(
            digest.hexdigest(),
            expected_sha256.casefold(),
        )
    ):
        raise IsolationError(IsolationReasonCode.ACCESSCHK_FAILED)


@dataclass(slots=True)
class _BoundedPipeCapture:
    chunks: list[bytes] = field(default_factory=list)
    size: int = 0
    failed: bool = False

    def bytes_value(self) -> bytes:
        return b"".join(self.chunks)


def _read_bounded_pipe(
    pipe: BinaryIO,
    capture: _BoundedPipeCapture,
    stop_event: threading.Event,
) -> None:
    try:
        while chunk := pipe.read(_ACCESSCHK_PIPE_CHUNK_BYTES):
            remaining = (_MAX_ACCESSCHK_OUTPUT + 1) - capture.size
            if remaining > 0:
                capture.chunks.append(chunk[:remaining])
            capture.size += len(chunk)
            if capture.size > _MAX_ACCESSCHK_OUTPUT:
                stop_event.set()
                break
    except OSError:
        capture.failed = True
        stop_event.set()
    finally:
        try:
            pipe.close()
        except OSError:
            capture.failed = True
            stop_event.set()


def _reap_accesschk(
    process: subprocess.Popen[bytes],
    *,
    kill: bool,
) -> int:
    try:
        if kill and process.poll() is None:
            process.kill()
        return process.wait(timeout=_ACCESSCHK_CLEANUP_TIMEOUT_SECONDS)
    except OSError, subprocess.TimeoutExpired:
        try:
            process.kill()
            process.wait(timeout=_ACCESSCHK_CLEANUP_TIMEOUT_SECONDS)
        except OSError, subprocess.TimeoutExpired:
            pass
        raise IsolationError(IsolationReasonCode.ACCESSCHK_FAILED) from None


def run_accesschk(arguments: Sequence[str]) -> AccessChkResult:  # noqa: C901, PLR0912 -- bounded process lifecycle
    """Run AccessChk with bounded concurrent pipe capture and guaranteed reap."""
    try:
        process = subprocess.Popen(  # noqa: S603
            tuple(arguments),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
        )
    except OSError:
        raise IsolationError(IsolationReasonCode.ACCESSCHK_NOT_AVAILABLE) from None
    if process.stdout is None or process.stderr is None:
        _reap_accesschk(process, kill=True)
        raise IsolationError(IsolationReasonCode.ACCESSCHK_FAILED)

    stop_event = threading.Event()
    stdout_capture = _BoundedPipeCapture()
    stderr_capture = _BoundedPipeCapture()
    threads = (
        threading.Thread(
            target=_read_bounded_pipe,
            args=(process.stdout, stdout_capture, stop_event),
            daemon=True,
        ),
        threading.Thread(
            target=_read_bounded_pipe,
            args=(process.stderr, stderr_capture, stop_event),
            daemon=True,
        ),
    )
    started: list[threading.Thread] = []
    timed_out = False
    try:
        for thread in threads:
            thread.start()
            started.append(thread)
        deadline = time.monotonic() + _ACCESSCHK_TIMEOUT_SECONDS
        while process.poll() is None and not stop_event.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break
            stop_event.wait(min(remaining, 0.05))
        returncode = _reap_accesschk(
            process,
            kill=timed_out or stop_event.is_set(),
        )
    except OSError, RuntimeError:
        _reap_accesschk(process, kill=True)
        raise IsolationError(IsolationReasonCode.ACCESSCHK_FAILED) from None
    finally:
        for thread in started:
            thread.join(timeout=_ACCESSCHK_CLEANUP_TIMEOUT_SECONDS)
        if any(thread.is_alive() for thread in started):
            for pipe in (process.stdout, process.stderr):
                with suppress(OSError):
                    pipe.close()
            _reap_accesschk(process, kill=True)
            raise IsolationError(IsolationReasonCode.ACCESSCHK_FAILED)

    if timed_out:
        raise IsolationError(IsolationReasonCode.ACCESSCHK_FAILED)
    if stdout_capture.failed or stderr_capture.failed:
        raise IsolationError(IsolationReasonCode.ACCESSCHK_FAILED)
    if (
        stdout_capture.size > _MAX_ACCESSCHK_OUTPUT
        or stderr_capture.size > _MAX_ACCESSCHK_OUTPUT
    ):
        raise IsolationError(IsolationReasonCode.INVALID_ACCESSCHK_OUTPUT)
    try:
        stdout = stdout_capture.bytes_value().decode("utf-8", errors="strict")
        stderr = stderr_capture.bytes_value().decode("utf-8", errors="strict")
    except UnicodeError:
        raise IsolationError(IsolationReasonCode.INVALID_ACCESSCHK_OUTPUT) from None
    return AccessChkResult(
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
    )


@dataclass(frozen=True, slots=True)
class AclCheck:
    """One value-hiding effective-access comparison."""

    resource: IsolationResource
    role: IsolationRole
    expected: EffectiveAccess
    effective: EffectiveAccess

    def __post_init__(self) -> None:
        """Bind every expected value to the normative resource/role matrix."""
        if (
            not isinstance(self.resource, IsolationResource)
            or not isinstance(self.role, IsolationRole)
            or not isinstance(self.expected, EffectiveAccess)
            or not isinstance(self.effective, EffectiveAccess)
            or self.expected != _EXPECTED_ACCESS[self.resource][self.role]
        ):
            raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION)

    @property
    def passed(self) -> bool:
        """Whether effective access exactly matches the sealed-run policy."""
        return self.expected == self.effective

    def to_safe_dict(self) -> dict[str, object]:
        """Serialize only logical labels and access classes."""
        return {
            "effective_access": self.effective.label,
            "expected_access": self.expected.label,
            "passed": self.passed,
            "resource": self.resource.value,
            "role": self.role.value,
        }


@dataclass(frozen=True, slots=True)
class AclVerificationReport:
    """Complete independently reproducible ACL verification result."""

    checks: tuple[AclCheck, ...]

    def __post_init__(self) -> None:
        """Require the complete normative 6-by-3 matrix in canonical order."""
        expected_coordinates = tuple(
            (resource, role) for resource in IsolationResource for role in IsolationRole
        )
        if (
            not isinstance(self.checks, tuple)
            or any(not isinstance(check, AclCheck) for check in self.checks)
            or tuple((check.resource, check.role) for check in self.checks)
            != expected_coordinates
        ):
            raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION)

    @property
    def passed(self) -> bool:
        """Whether every required access relationship matches."""
        return bool(self.checks) and all(check.passed for check in self.checks)

    def to_safe_dict(self) -> dict[str, object]:
        """Serialize without filesystem paths, account names, or tool output."""
        return {
            "checks": [check.to_safe_dict() for check in self.checks],
            "passed": self.passed,
            "schema_version": 1,
        }


def verify_effective_access(  # noqa: PLR0913 -- explicit trusted test seams
    configuration: IsolationConfiguration,
    *,
    accesschk_executable: str,
    accesschk_sha256: str,
    executable_verifier: AccessChkExecutableVerifier | None = None,
    resource_verifier: IsolationResourceVerifier | None = None,
    runner: AccessChkRunner = run_accesschk,
) -> AclVerificationReport:
    """Query effective access for every role/resource pair without mutation."""
    if (
        not isinstance(configuration, IsolationConfiguration)
        or not isinstance(accesschk_executable, str)
        or not isinstance(accesschk_sha256, str)
        or _SHA256.fullmatch(accesschk_sha256) is None
    ):
        raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION)
    try:
        executable = _parse_path(accesschk_executable)
    except IsolationError:
        raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION) from None
    if executable.suffix.casefold() != ".exe":
        raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION)
    trusted_verifier = (
        verify_accesschk_executable
        if executable_verifier is None
        else executable_verifier
    )
    trusted_resource_verifier = (
        FilesystemIsolationResourceVerifier()
        if resource_verifier is None
        else resource_verifier
    )
    bindings = trusted_resource_verifier.bind(configuration)
    if not isinstance(bindings, ResourceIdentityBindings):
        raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION)
    checks: list[AclCheck] = []
    for resource in IsolationResource:
        path = configuration.path_for(resource)
        expected_identity = bindings.identity_for(resource)
        for role in IsolationRole:
            account = configuration.account_for(role)
            trusted_resource_verifier.verify(
                configuration,
                resource=resource,
                expected_identity=expected_identity,
            )
            trusted_verifier(executable, accesschk_sha256)
            result = runner(
                (
                    str(executable),
                    "-nobanner",
                    account,
                    str(path),
                )
            )
            trusted_verifier(executable, accesschk_sha256)
            trusted_resource_verifier.verify(
                configuration,
                resource=resource,
                expected_identity=expected_identity,
            )
            if (
                not isinstance(result, AccessChkResult)
                or result.returncode != 0
                or result.stderr != ""
            ):
                raise IsolationError(IsolationReasonCode.ACCESSCHK_FAILED)
            effective = parse_accesschk_output(result.stdout, expected_path=path)
            checks.append(
                AclCheck(
                    resource=resource,
                    role=role,
                    expected=_EXPECTED_ACCESS[resource][role],
                    effective=effective,
                )
            )
    return AclVerificationReport(tuple(checks))


class AgentProbeIssueCode(StrEnum):
    """Stable process-boundary leak categories."""

    FORBIDDEN_ENVIRONMENT_NAME = "agent_probe.forbidden_environment_name"
    PRIVILEGED_ENVIRONMENT_VALUE = "agent_probe.privileged_environment_value"
    PRIVILEGED_PATH = "agent_probe.privileged_path"


def _valid_os_text(value: str, *, allow_empty: bool) -> bool:
    if not allow_empty and not value:
        return False
    try:
        if len(value.encode("utf-8")) > _MAX_LAUNCH_VALUE_BYTES:
            return False
    except UnicodeError:
        return False
    return not any(unicodedata.category(character) == "Cc" for character in value)


def _valid_environment_name(value: str) -> bool:
    try:
        encoded_size = len(value.encode("utf-8"))
    except UnicodeError:
        return False
    return (
        _valid_os_text(value, allow_empty=False)
        and encoded_size <= _MAX_ENVIRONMENT_NAME_BYTES
        and "=" not in value
    )


@dataclass(frozen=True, slots=True)
class AgentProcessLaunch:
    """Exact unprivileged child-process inputs prepared by the runner."""

    executable: str
    arguments: tuple[str, ...]
    working_directory: PureWindowsPath
    environment: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        """Reject mutable, duplicate, or malformed launch material."""
        if (
            not isinstance(self.executable, str)
            or not isinstance(self.arguments, tuple)
            or len(self.arguments) > _MAX_LAUNCH_ARGUMENTS
            or not isinstance(self.working_directory, PureWindowsPath)
            or not isinstance(self.environment, tuple)
            or any(
                not isinstance(item, tuple) or len(item) != _PAIR_SIZE
                for item in self.environment
            )
        ):
            raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION)
        if (
            any(
                not isinstance(name, str) or not isinstance(value, str)
                for name, value in self.environment
            )
            or any(not isinstance(value, str) for value in self.arguments)
            or not _valid_os_text(self.executable, allow_empty=False)
            or any(
                not _valid_os_text(value, allow_empty=True) for value in self.arguments
            )
            or any(
                not _valid_environment_name(name)
                or not _valid_os_text(value, allow_empty=True)
                for name, value in self.environment
            )
        ):
            raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION)
        try:
            executable = _parse_path(self.executable)
            working_directory = _parse_path(str(self.working_directory))
        except IsolationError:
            raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION) from None
        if (
            executable != PureWindowsPath(self.executable)
            or working_directory != self.working_directory
        ):
            raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION)
        names = [name.casefold() for name, _ in self.environment]
        if len(names) != len(set(names)):
            raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION)
        launch_values = (
            self.executable,
            *self.arguments,
            str(self.working_directory),
            *(item for name, value in self.environment for item in (name, value)),
        )
        sizes = tuple(len(value.encode("utf-8")) for value in launch_values)
        if (
            any(size > _MAX_LAUNCH_VALUE_BYTES for size in sizes)
            or sum(sizes) > _MAX_LAUNCH_TOTAL_BYTES
        ):
            raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION)


@dataclass(frozen=True, slots=True)
class AgentProcessProbe:
    """Value-hiding pre-launch process boundary verdict."""

    issues: tuple[AgentProbeIssueCode, ...]

    def __post_init__(self) -> None:
        """Require canonical, unique, immutable issue categories."""
        if not isinstance(self.issues, tuple) or any(
            not isinstance(issue, AgentProbeIssueCode) for issue in self.issues
        ):
            raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION)
        canonical = tuple(sorted(set(self.issues), key=lambda issue: issue.value))
        if self.issues != canonical:
            raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION)

    @property
    def passed(self) -> bool:
        """Whether no privileged material reaches the agent launch."""
        return not self.issues

    def to_safe_dict(self) -> dict[str, object]:
        """Serialize categories only, never discovered values."""
        return {
            "issues": [issue.value for issue in self.issues],
            "passed": self.passed,
            "schema_version": 1,
        }


def _decode_escaped_codepoint(match: re.Match[str]) -> str:
    encoded = match.group(0)[1:]
    if encoded[0] in {"u", "U", "x"}:
        return chr(int(encoded[1:], 16))
    return {
        '"': '"',
        "/": "/",
        "\\": "\\",
        "b": "\b",
        "f": "\f",
        "n": "\n",
        "r": "\r",
        "t": "\t",
    }[encoded]


def _decode_hex(value: str) -> str | None:
    if len(value) % 2:
        return None
    try:
        return bytes.fromhex(value).decode("utf-8", errors="strict")
    except UnicodeError, ValueError:
        return None


def _decode_base64(value: str) -> str | None:
    unpadded = value.rstrip("=")
    padded = f"{unpadded}{'=' * (-len(unpadded) % 4)}"
    try:
        decoded = base64.b64decode(
            padded.encode("ascii"),
            altchars=b"-_",
            validate=True,
        )
        return decoded.decode("utf-8", errors="strict")
    except UnicodeError, ValueError, binascii.Error:
        return None


def _decoded_replacements(value: str) -> tuple[str, ...]:
    replacements: list[str] = []
    escaped = _ESCAPED_CODEPOINT.sub(_decode_escaped_codepoint, value)
    if escaped != value:
        replacements.append(escaped)
    for pattern, decoder in (
        (_HEX_TOKEN, _decode_hex),
        (_BASE64_TOKEN, _decode_base64),
    ):
        for match in pattern.finditer(value):
            decoded = decoder(match.group(0))
            if decoded is not None:
                replacements.append(
                    f"{value[: match.start()]}{decoded}{value[match.end() :]}"
                )
    return tuple(replacements)


def _inspection_variants(value: str) -> frozenset[str]:
    pending = [value]
    variants: set[str] = set()
    while pending:
        current = pending.pop(0)
        if current in variants:
            continue
        try:
            if len(current.encode("utf-8")) > _MAX_LAUNCH_VALUE_BYTES:
                raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION)
            normalized = unicodedata.normalize("NFKC", current)
        except UnicodeError:
            raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION) from None
        variants.add(normalized)
        if len(variants) > _MAX_INSPECTION_VARIANTS:
            raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION)

        url_decoded = current
        for _ in range(_MAX_DECODE_ROUNDS):
            try:
                next_value = unquote(
                    url_decoded,
                    encoding="utf-8",
                    errors="strict",
                )
            except UnicodeError:
                raise IsolationError(
                    IsolationReasonCode.INVALID_CONFIGURATION
                ) from None
            if next_value == url_decoded:
                break
            url_decoded = next_value
            pending.append(url_decoded)
        else:
            raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION)
        try:
            pending.extend(_decoded_replacements(normalized))
        except UnicodeError, ValueError:
            raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION) from None
    return frozenset(variants)


def _contains_environment_identifier(value: str, identifier: str) -> bool:
    pattern = rf"(?<![A-Za-z0-9_]){re.escape(identifier)}(?![A-Za-z0-9_])"
    return re.search(pattern, value, flags=re.IGNORECASE) is not None


def probe_agent_process_launch(
    launch: AgentProcessLaunch,
    *,
    configuration: IsolationConfiguration,
    runner_environment: Mapping[str, str],
    allowed_environment_names: Sequence[str],
) -> AgentProcessProbe:
    """Prove one exact allowlisted child launch omits all excluded runner data."""
    if (
        not isinstance(launch, AgentProcessLaunch)
        or not isinstance(configuration, IsolationConfiguration)
        or not isinstance(runner_environment, Mapping)
        or isinstance(allowed_environment_names, (str, bytes))
        or not isinstance(allowed_environment_names, Sequence)
    ):
        raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION)
    try:
        runner_environment_snapshot = dict(runner_environment)
        allowed_environment_names_snapshot = tuple(allowed_environment_names)
    except RuntimeError, TypeError, ValueError:
        raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION) from None
    expected_child_environment = build_agent_environment(
        runner_environment_snapshot,
        allowed_names=allowed_environment_names_snapshot,
    )
    if launch.environment != expected_child_environment:
        raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION)

    allowed_folded_names = {
        name.casefold() for name in allowed_environment_names_snapshot
    }
    privileged_environment = tuple(
        (name, value)
        for name, value in runner_environment_snapshot.items()
        if name.casefold() not in allowed_folded_names
    )
    canonical_paths = tuple(
        configuration.path_for(resource) for resource in IsolationResource
    )
    launch_values = (
        launch.executable,
        *launch.arguments,
        str(launch.working_directory),
        *(item for name, value in launch.environment for item in (name, value)),
    )
    candidate_variants = tuple(
        _inspection_variants(candidate) for candidate in launch_values
    )

    issues: set[AgentProbeIssueCode] = set()
    privileged_names = tuple(
        unicodedata.normalize("NFKC", name) for name, _ in privileged_environment
    )
    if any(
        _contains_environment_identifier(candidate, name)
        for variants in candidate_variants
        for candidate in variants
        for name in privileged_names
    ):
        issues.add(AgentProbeIssueCode.FORBIDDEN_ENVIRONMENT_NAME)
    privileged_values = tuple(
        unicodedata.normalize("NFKC", value).casefold()
        for _, value in privileged_environment
        if value
    )
    if any(
        privileged in candidate.casefold()
        for variants in candidate_variants
        for candidate in variants
        for privileged in privileged_values
    ):
        issues.add(AgentProbeIssueCode.PRIVILEGED_ENVIRONMENT_VALUE)
    normalized_paths = tuple(
        unicodedata.normalize("NFKC", str(path)).replace("/", "\\").casefold()
        for path in canonical_paths
    )
    if any(
        path in candidate.replace("/", "\\").casefold()
        for variants in candidate_variants
        for candidate in variants
        for path in normalized_paths
    ):
        issues.add(AgentProbeIssueCode.PRIVILEGED_PATH)
    return AgentProcessProbe(tuple(sorted(issues, key=str)))


def build_agent_environment(
    source: Mapping[str, str],
    *,
    allowed_names: Sequence[str],
) -> tuple[tuple[str, str], ...]:
    """Build one exact child environment from a nonempty safe public allowlist."""
    if (
        not isinstance(source, Mapping)
        or isinstance(allowed_names, (str, bytes))
        or not isinstance(allowed_names, Sequence)
    ):
        raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION)
    try:
        source_items = tuple(source.items())
        names = tuple(allowed_names)
    except RuntimeError, TypeError, ValueError:
        raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION) from None
    if (
        not source_items
        or not names
        or any(
            not isinstance(name, str)
            or not isinstance(value, str)
            or not _valid_environment_name(name)
            or not _valid_os_text(value, allow_empty=True)
            for name, value in source_items
        )
    ):
        raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION)
    if any(
        not isinstance(name, str)
        or not _valid_environment_name(name)
        or name.casefold() not in _SAFE_AGENT_ENVIRONMENT_NAMES
        for name in names
    ):
        raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION)
    folded_source_names = [name.casefold() for name, _ in source_items]
    folded_allowed_names = [name.casefold() for name in names]
    if len(folded_source_names) != len(set(folded_source_names)) or len(
        folded_allowed_names
    ) != len(set(folded_allowed_names)):
        raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION)
    source_by_folded_name = {
        name.casefold(): (name, value) for name, value in source_items
    }
    selected: list[tuple[str, str]] = []
    for name in names:
        match = source_by_folded_name.get(name.casefold())
        if match is None:
            raise IsolationError(IsolationReasonCode.INVALID_CONFIGURATION)
        selected.append(match)
    return tuple(sorted(selected, key=lambda item: item[0].casefold()))


def acl_policy() -> Mapping[IsolationResource, Mapping[IsolationRole, EffectiveAccess]]:
    """Return defensive copies of the normative effective-access matrix."""
    return {
        resource: dict(role_access)
        for resource, role_access in _EXPECTED_ACCESS.items()
    }


__all__ = [
    "AccessChkExecutableVerifier",
    "AccessChkResult",
    "AclCheck",
    "AclVerificationReport",
    "AgentProbeIssueCode",
    "AgentProcessLaunch",
    "AgentProcessProbe",
    "EffectiveAccess",
    "FilesystemIsolationResourceVerifier",
    "IsolationConfiguration",
    "IsolationError",
    "IsolationReasonCode",
    "IsolationResource",
    "IsolationResourceVerifier",
    "IsolationRole",
    "ResourceIdentityBindings",
    "acl_policy",
    "build_agent_environment",
    "isolation_configuration_from_mapping",
    "load_isolation_configuration",
    "load_isolation_configuration_file",
    "parse_accesschk_output",
    "probe_agent_process_launch",
    "run_accesschk",
    "verify_accesschk_executable",
    "verify_effective_access",
    "verify_resource_directories",
    "verify_resource_directory",
]
