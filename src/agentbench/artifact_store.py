"""Crash-safe append-only filesystem storage for T15 artifacts."""

from __future__ import annotations

import ctypes
import errno
import importlib
import os
import sys
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import InitVar, dataclass
from datetime import timedelta
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Protocol, cast

from agentbench.artifact_contract import (
    ARTIFACT_SCHEMA_NAME,
    CHECKPOINT_SCHEMA_NAME,
    EPISODE_SCHEMA_NAME,
    MANIFEST_SCHEMA_NAME,
    RUN_SCHEMA_NAME,
    SCHEMA_VERSION,
    SUMMARY_SCHEMA_NAME,
    TOOL_EVENT_SCHEMA_NAME,
    EpisodeRecord,
    RunRecord,
    parse_episode_record,
    parse_run_record,
)
from agentbench.artifact_core import (
    MAX_ARTIFACT_BLOB_BYTES,
    MAX_ARTIFACT_RECORD_BYTES,
    ArtifactError,
    ArtifactErrorCode,
    SanitizationProfile,
    SanitizedPayload,
    canonical_json_text,
    canonical_record_bytes,
    content_id,
    exact_object,
    parse_canonical_record,
    parse_json_text,
    require_hash,
    require_identifier,
    sha256_bytes,
)
from agentbench.artifact_evidence import (
    ArtifactRecord,
    CheckpointRecord,
    ControllerScreenshotSource,
    ToolEventRecord,
    TrustedScreenshotAttachment,
    _create_controller_screenshot_source,
    parse_artifact_metadata_record,
    parse_checkpoint_record,
    parse_tool_event_record,
    validate_screenshot_png,
)
from agentbench.artifact_manifest import (
    AnonymousSummaryRecord,
    ArtifactManifest,
    ManifestEntry,
    parse_anonymous_summary_record,
    parse_artifact_manifest,
    require_public_model_id,
)
from agentbench.artifact_privacy import (
    ArtifactKind,
    ArtifactSanitizer,
    CampaignConfigurationFingerprint,
    OutcomeClass,
    PrivacyDecision,
    privacy_decision,
)
from agentbench.policy import Environment

if TYPE_CHECKING:
    from agentbench.input_contract import JsonValue


class FaultPoint(StrEnum):
    """Deterministic storage fault-injection points."""

    BEFORE_TEMP_WRITE = "before_temp_write"
    AFTER_TEMP_FSYNC = "after_temp_fsync"
    BEFORE_PUBLISH = "before_publish"
    AFTER_PUBLISH = "after_publish"


class StorageFaultInjector(Protocol):
    """Optional test seam invoked without exposing record bytes."""

    def __call__(self, point: FaultPoint, target: Path) -> None:
        """Raise a stable injected failure at one write phase."""
        ...


def _source_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_output_root(
    *, environment: Mapping[str, str] | None = None, home: Path | None = None
) -> Path:
    """Return the platform base directory that contains run ledgers."""
    values = os.environ if environment is None else environment
    if not isinstance(values, Mapping) or any(
        not isinstance(key, str) or not isinstance(value, str)
        for key, value in values.items()
    ):
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    if sys.platform == "win32":
        local = values.get("LOCALAPPDATA")
        base = Path(local) if local else (home or Path.home()) / "AppData" / "Local"
    else:
        xdg_state = values.get("XDG_STATE_HOME")
        base = (
            Path(xdg_state) if xdg_state else (home or Path.home()) / ".local" / "state"
        )
    return base / "AgentBench" / "artifacts"


def run_output_root(
    run: RunRecord,
    *,
    base_root: Path | None = None,
    environment: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> Path:
    """Return one opaque ledger root bound to a complete RunRecord identity."""
    if not isinstance(run, RunRecord):
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    if base_root is not None and not isinstance(base_root, Path):
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    base = (
        default_output_root(environment=environment, home=home)
        if base_root is None
        else base_root
    )
    segment = content_id(
        "run-ledger-root",
        cast("JsonValue", {"run_record_id": run.record_id}),
    )
    return base / segment


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


@dataclass(frozen=True, slots=True)
class ArtifactOutputConfig:
    """Resolved one-ledger root and non-relaxing privacy/run constraints."""

    root: Path
    source_root: Path
    environment: Environment
    debug: bool = False
    expected_run_id: str | None = None
    expected_run_record_id: str | None = None
    expected_configuration_hash: str | None = None
    expected_public_model_id: str | None = None

    def __post_init__(self) -> None:
        """Reject source-tree output and inconsistent expected-run bindings."""
        run_bound = (
            self.environment is not Environment.PRODUCTION
            and all(
                item is not None
                for item in (
                    self.expected_run_id,
                    self.expected_run_record_id,
                    self.expected_configuration_hash,
                )
            )
            and self.expected_public_model_id is None
        )
        aggregate_bound = (
            self.environment is Environment.PRODUCTION
            and self.expected_run_id is None
            and self.expected_run_record_id is None
            and self.expected_configuration_hash is not None
            and self.expected_public_model_id is not None
        )
        unbound = self.environment is not Environment.PRODUCTION and all(
            item is None
            for item in (
                self.expected_run_id,
                self.expected_run_record_id,
                self.expected_configuration_hash,
                self.expected_public_model_id,
            )
        )
        if (
            not isinstance(self.root, Path)
            or not isinstance(self.source_root, Path)
            or not isinstance(self.environment, Environment)
            or type(self.debug) is not bool
            or not (run_bound or aggregate_bound or unbound)
        ):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        if run_bound:
            require_identifier(self.expected_run_id)
            require_hash(self.expected_run_record_id)
            require_hash(self.expected_configuration_hash)
        elif aggregate_bound:
            require_hash(self.expected_configuration_hash)
            require_public_model_id(self.expected_public_model_id)
        try:
            root = self.root.resolve(strict=False)
            source = self.source_root.resolve(strict=False)
            package_source = _source_root()
        except OSError as error:
            raise ArtifactStore.normalize_os_error(error) from None
        if any(
            root == item or _inside(root, item) for item in (source, package_source)
        ):
            raise ArtifactError(ArtifactErrorCode.OUTPUT_ROOT_INSIDE_SOURCE)
        object.__setattr__(self, "root", root)
        object.__setattr__(self, "source_root", source)

    @classmethod
    def create(  # noqa: PLR0913
        cls,
        *,
        environment: Environment,
        root: Path | None = None,
        run: RunRecord | None = None,
        source_root: Path | None = None,
        debug: bool = False,
        process_environment: Mapping[str, str] | None = None,
        home: Path | None = None,
    ) -> ArtifactOutputConfig:
        """Resolve an explicit ledger root or a RunRecord-scoped default."""
        if root is not None and not isinstance(root, Path):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        if root is not None and run is not None:
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        if root is None and not isinstance(run, RunRecord):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        if run is not None and (
            run.environment is not environment or environment is Environment.PRODUCTION
        ):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        resolved_root = (
            run_output_root(
                run,
                environment=process_environment,
                home=home,
            )
            if root is None and run is not None
            else root
        )
        if resolved_root is None:
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        return cls(
            root=resolved_root,
            source_root=_source_root() if source_root is None else source_root,
            environment=environment,
            debug=debug,
            expected_run_id=None if run is None else run.run_id,
            expected_run_record_id=None if run is None else run.record_id,
            expected_configuration_hash=(
                None if run is None else run.configuration_hash
            ),
        )

    @classmethod
    def for_run(  # noqa: PLR0913
        cls,
        *,
        run: RunRecord,
        environment: Environment,
        base_root: Path | None = None,
        source_root: Path | None = None,
        debug: bool = False,
        process_environment: Mapping[str, str] | None = None,
        home: Path | None = None,
    ) -> ArtifactOutputConfig:
        """Resolve and bind a dedicated opaque ledger for one exact run record."""
        if (
            not isinstance(run, RunRecord)
            or run.environment is not environment
            or environment is Environment.PRODUCTION
        ):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        return cls(
            root=run_output_root(
                run,
                base_root=base_root,
                environment=process_environment,
                home=home,
            ),
            source_root=_source_root() if source_root is None else source_root,
            environment=environment,
            debug=debug,
            expected_run_id=run.run_id,
            expected_run_record_id=run.record_id,
            expected_configuration_hash=run.configuration_hash,
        )

    @classmethod
    def for_production_aggregate(  # noqa: PLR0913
        cls,
        *,
        public_model_id: str,
        configuration_fingerprint: CampaignConfigurationFingerprint,
        root: Path | None = None,
        base_root: Path | None = None,
        source_root: Path | None = None,
        debug: bool = False,
        process_environment: Mapping[str, str] | None = None,
        home: Path | None = None,
    ) -> ArtifactOutputConfig:
        """Bind an aggregate ledger to keyed public model/configuration identity."""
        if (
            (root is not None and not isinstance(root, Path))
            or (base_root is not None and not isinstance(base_root, Path))
            or (root is not None and base_root is not None)
            or not isinstance(
                configuration_fingerprint, CampaignConfigurationFingerprint
            )
        ):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        checked_model = require_public_model_id(public_model_id)
        checked_configuration = configuration_fingerprint.value
        base = (
            default_output_root(environment=process_environment, home=home)
            if base_root is None
            else base_root
        )
        segment = content_id(
            "production-aggregate-ledger-root",
            cast(
                "JsonValue",
                {
                    "configuration_fingerprint": checked_configuration,
                    "model_id": checked_model,
                },
            ),
        )
        resolved_root = root if root is not None else base / segment
        return cls(
            root=resolved_root,
            source_root=_source_root() if source_root is None else source_root,
            environment=Environment.PRODUCTION,
            debug=debug,
            expected_configuration_hash=checked_configuration,
            expected_public_model_id=checked_model,
        )


type StoredRecord = (
    RunRecord
    | EpisodeRecord
    | ToolEventRecord
    | ArtifactRecord
    | CheckpointRecord
    | AnonymousSummaryRecord
    | ArtifactManifest
)


@dataclass(frozen=True, slots=True)
class _RecordStorage:
    artifact_kind: ArtifactKind
    relative_path: str
    schema_name: str
    record_id: str
    canonical_bytes: bytes


def _opaque_segment(domain: str, identifier: str) -> str:
    return content_id(domain, cast("JsonValue", {"identifier": identifier}))


def _run_segment(run_id: str) -> str:
    return _opaque_segment("run-storage", run_id)


def _episode_segment(episode_id: str) -> str:
    return _opaque_segment("episode-storage", episode_id)


def _record_storage(record: StoredRecord) -> _RecordStorage:  # noqa: PLR0911
    if isinstance(record, RunRecord):
        return _RecordStorage(
            ArtifactKind.RUN,
            f"runs/{record.record_id}.json",
            RUN_SCHEMA_NAME,
            record.record_id,
            record.canonical_bytes(),
        )
    if isinstance(record, EpisodeRecord):
        return _RecordStorage(
            ArtifactKind.EPISODE,
            f"episodes/{_run_segment(record.run_id)}/{_episode_segment(record.episode_id)}.json",
            EPISODE_SCHEMA_NAME,
            record.record_id,
            record.canonical_bytes(),
        )
    if isinstance(record, ToolEventRecord):
        return _RecordStorage(
            ArtifactKind.TOOL_EVENT,
            f"tool-events/{_run_segment(record.run_id)}/{record.record_id}.json",
            TOOL_EVENT_SCHEMA_NAME,
            record.record_id,
            record.canonical_bytes(),
        )
    if isinstance(record, ArtifactRecord):
        return _RecordStorage(
            record.artifact_kind,
            f"artifacts/{_run_segment(record.run_id)}/{record.record_id}.json",
            ARTIFACT_SCHEMA_NAME,
            record.record_id,
            record.canonical_bytes(),
        )
    if isinstance(record, CheckpointRecord):
        return _RecordStorage(
            ArtifactKind.CHECKPOINT,
            f"checkpoints/{_run_segment(record.run_id)}/{record.sequence:08d}.json",
            CHECKPOINT_SCHEMA_NAME,
            record.record_id,
            record.canonical_bytes(),
        )
    if isinstance(record, AnonymousSummaryRecord):
        return _RecordStorage(
            ArtifactKind.AGGREGATE,
            f"summaries/{record.record_id}.json",
            SUMMARY_SCHEMA_NAME,
            record.record_id,
            record.canonical_bytes(),
        )
    if isinstance(record, ArtifactManifest):
        return _RecordStorage(
            ArtifactKind.MANIFEST,
            f"manifests/{record.manifest_id}.json",
            MANIFEST_SCHEMA_NAME,
            record.manifest_id,
            record.canonical_bytes(),
        )
    raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)


BLOB_SCHEMA_NAME = "agentbench.blob"
_WINDOWS_ALREADY_EXISTS = frozenset({80, 183})
_WINDOWS_BEST_EFFORT_DIRECTORY_ERRORS = frozenset({1, 5, 6, 87})


class _BestEffortWindowsDirectoryFlushError(OSError):
    """Signal only a platform-unsupported directory flush operation."""


class _StoredRecordParser(Protocol):
    """Parse canonical bytes into one supported stored record."""

    def __call__(self, raw: bytes, /) -> StoredRecord:
        """Parse one record."""
        ...


class _WindowsFunction(Protocol):
    """Typed callable shape shared by the required Kernel32 functions."""

    argtypes: list[object]
    restype: object

    def __call__(self, *args: object) -> int | None:
        """Invoke the native function."""
        ...


class _Kernel32(Protocol):
    """Narrow Kernel32 surface required by the artifact store."""

    MoveFileExW: _WindowsFunction
    CreateFileW: _WindowsFunction
    FlushFileBuffers: _WindowsFunction
    CloseHandle: _WindowsFunction


def _load_kernel32() -> _Kernel32:
    """Load Kernel32 through a runtime-only Windows ctypes capability."""
    loader = cast("Callable[..., object]", vars(ctypes)["WinDLL"])
    return cast("_Kernel32", loader("kernel32", use_last_error=True))


def _last_windows_error() -> OSError:
    """Create the current Windows error without platform-specific static refs."""
    get_last_error = cast("Callable[[], int]", vars(ctypes)["get_last_error"])
    win_error = cast("Callable[[int], OSError]", vars(ctypes)["WinError"])
    return win_error(get_last_error())


def _set_manifest_file_lock(descriptor: int, *, unlock: bool) -> None:
    """Acquire or release the platform file lock through a typed runtime shim."""
    if os.name == "nt":
        members = vars(importlib.import_module("msvcrt"))
        locking = cast("Callable[[int, int, int], None]", members["locking"])
        mode_name = "LK_UNLCK" if unlock else "LK_LOCK"
        mode = cast("int", members[mode_name])
        locking(descriptor, mode, 1)
        return
    members = vars(importlib.import_module("fcntl"))
    flock = cast("Callable[[int, int], None]", members["flock"])
    mode_name = "LOCK_UN" if unlock else "LOCK_EX"
    mode = cast("int", members[mode_name])
    flock(descriptor, mode)


def _parse_stored_record(schema_name: str, raw: bytes) -> StoredRecord:
    parsers: Mapping[str, _StoredRecordParser] = {
        RUN_SCHEMA_NAME: parse_run_record,
        EPISODE_SCHEMA_NAME: parse_episode_record,
        TOOL_EVENT_SCHEMA_NAME: parse_tool_event_record,
        ARTIFACT_SCHEMA_NAME: parse_artifact_metadata_record,
        CHECKPOINT_SCHEMA_NAME: parse_checkpoint_record,
        SUMMARY_SCHEMA_NAME: parse_anonymous_summary_record,
        MANIFEST_SCHEMA_NAME: parse_artifact_manifest,
    }
    parser = parsers.get(schema_name)
    if parser is None:
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    return parser(raw)


def _protected_payload(record: StoredRecord) -> SanitizedPayload | None:
    if isinstance(record, RunRecord):
        return record.effective_configuration
    if isinstance(record, ArtifactRecord):
        return record.metadata
    if isinstance(record, CheckpointRecord):
        return record.state
    return None


def _windows_move_write_through(
    source: Path,
    target: Path,
    *,
    replace: bool,
) -> None:
    kernel32 = _load_kernel32()
    move_file_ex = kernel32.MoveFileExW
    move_file_ex.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32]
    move_file_ex.restype = ctypes.c_int
    flags = 0x8 | (0x1 if replace else 0)
    if not move_file_ex(str(source), str(target), flags):
        raise _last_windows_error()


def _windows_flush_directory(directory: Path) -> None:
    kernel32 = _load_kernel32()
    create_file = kernel32.CreateFileW
    create_file.argtypes = [
        ctypes.c_wchar_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    create_file.restype = ctypes.c_void_p
    handle = create_file(
        str(directory), 0x40000000, 0x1 | 0x2 | 0x4, None, 3, 0x02000000, None
    )
    if handle == ctypes.c_void_p(-1).value:
        error = _last_windows_error()
        if getattr(error, "winerror", None) in _WINDOWS_BEST_EFFORT_DIRECTORY_ERRORS:
            raise _BestEffortWindowsDirectoryFlushError from error
        raise error
    flush = kernel32.FlushFileBuffers
    flush.argtypes = [ctypes.c_void_p]
    flush.restype = ctypes.c_int
    close = kernel32.CloseHandle
    close.argtypes = [ctypes.c_void_p]
    close.restype = ctypes.c_int
    flush_error = None if flush(handle) else _last_windows_error()
    close_error = None if close(handle) else _last_windows_error()
    if close_error is not None:
        raise close_error
    if flush_error is not None:
        if (
            getattr(flush_error, "winerror", None)
            in _WINDOWS_BEST_EFFORT_DIRECTORY_ERRORS
        ):
            raise _BestEffortWindowsDirectoryFlushError from flush_error
        raise flush_error


_VERIFIED_SNAPSHOT_MARKER = object()


@dataclass(frozen=True, slots=True)
class VerifiedArtifactSnapshot:
    """Store-constructed typed snapshot whose graph passed full verification."""

    manifest: ArtifactManifest
    run: RunRecord | None
    episodes: tuple[EpisodeRecord, ...]
    tool_events: tuple[ToolEventRecord, ...]
    artifacts: tuple[ArtifactRecord, ...]
    checkpoints: tuple[CheckpointRecord, ...]
    summaries: tuple[AnonymousSummaryRecord, ...]
    graph_verified: bool
    _marker: InitVar[object] = None

    def __post_init__(self, _marker: object) -> None:
        """Allow only the store's verified loader to construct a snapshot."""
        collections: tuple[tuple[object, ...], ...] = (
            self.episodes,
            self.tool_events,
            self.artifacts,
            self.checkpoints,
            self.summaries,
        )
        expected_types = (
            EpisodeRecord,
            ToolEventRecord,
            ArtifactRecord,
            CheckpointRecord,
            AnonymousSummaryRecord,
        )
        if (
            _marker is not _VERIFIED_SNAPSHOT_MARKER
            or not isinstance(self.manifest, ArtifactManifest)
            or type(self.graph_verified) is not bool
            or not self.graph_verified
            or any(type(items) is not tuple for items in collections)
            or any(
                any(not isinstance(item, expected) for item in items)
                for items, expected in zip(collections, expected_types, strict=True)
            )
        ):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        if self.manifest.environment is Environment.PRODUCTION:
            if self.run is not None or any(collections[:-1]):
                raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
            return
        if not isinstance(self.run, RunRecord):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        run_bound: tuple[
            EpisodeRecord | ToolEventRecord | ArtifactRecord | CheckpointRecord, ...
        ] = (
            *self.episodes,
            *self.tool_events,
            *self.artifacts,
            *self.checkpoints,
        )
        if (
            self.run.record_id != self.manifest.run_record_id
            or self.run.environment is not self.manifest.environment
            or any(item.run_id != self.run.run_id for item in run_bound)
        ):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)


class ArtifactStore:
    """Append-only record store with one atomic latest-manifest pointer."""

    __slots__ = (
        "_config",
        "_fault",
        "_pending_screenshots",
        "_sanitizer",
        "_screenshot_source",
    )

    def __init__(
        self,
        config: ArtifactOutputConfig,
        sanitizer: ArtifactSanitizer,
        *,
        fault_injector: StorageFaultInjector | None = None,
    ) -> None:
        """Bind a validated output root without creating it."""
        if (
            not isinstance(config, ArtifactOutputConfig)
            or not isinstance(sanitizer, ArtifactSanitizer)
            or (fault_injector is not None and not callable(fault_injector))
            or (
                isinstance(config, ArtifactOutputConfig)
                and config.environment is Environment.PRODUCTION
                and config.expected_public_model_id is None
            )
        ):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        self._config = config
        self._fault = fault_injector
        self._sanitizer = sanitizer
        self._screenshot_source: ControllerScreenshotSource | None = None
        self._pending_screenshots: dict[str, TrustedScreenshotAttachment] = {}

    def create_screenshot_source(self) -> ControllerScreenshotSource:
        """Issue a source whose profile is fixed by this Store environment."""
        if self._config.environment is Environment.PRODUCTION:
            raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
        if self._screenshot_source is not None:
            raise ArtifactError(ArtifactErrorCode.IMMUTABLE_CONFLICT)
        profile = (
            SanitizationProfile.BUSINESS_REDACTED
            if self._config.environment is Environment.STAGING
            else SanitizationProfile.CREDENTIAL_SAFE
        )
        source = _create_controller_screenshot_source(profile=profile)
        self._screenshot_source = source
        return source

    def close_screenshot_source(self, source: ControllerScreenshotSource) -> None:
        """Purge the exact current source unless it has persisted pending claims."""
        if source is not self._screenshot_source:
            raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
        if self._pending_screenshots:
            raise ArtifactError(ArtifactErrorCode.IMMUTABLE_CONFLICT)
        source.close()
        self._screenshot_source = None

    @property
    def config(self) -> ArtifactOutputConfig:
        """Return immutable effective storage configuration."""
        return self._config

    @staticmethod
    def normalize_os_error(error: OSError) -> ArtifactError:
        """Normalize platform filesystem failures without reflecting messages."""
        disk_full = error.errno == errno.ENOSPC or getattr(error, "winerror", None) in {
            39,
            112,
        }
        return ArtifactError(
            ArtifactErrorCode.DISK_FULL
            if disk_full
            else ArtifactErrorCode.STORAGE_FAILURE
        )

    def _fault_at(self, point: FaultPoint, target: Path) -> None:
        if self._fault is None:
            return
        try:
            self._fault(point, target)
        except ArtifactError as error:
            if error.reason_code in {
                ArtifactErrorCode.DISK_FULL,
                ArtifactErrorCode.WRITE_INTERRUPTED,
            }:
                raise
            raise ArtifactError(ArtifactErrorCode.WRITE_INTERRUPTED) from None
        except OSError as error:
            raise self.normalize_os_error(error) from None
        except Exception:  # noqa: BLE001
            raise ArtifactError(ArtifactErrorCode.WRITE_INTERRUPTED) from None

    @staticmethod
    def _fsync_directory(directory: Path) -> None:
        try:
            if os.name == "nt":
                with suppress(_BestEffortWindowsDirectoryFlushError):
                    _windows_flush_directory(directory)
                return
            descriptor = os.open(directory, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        except OSError as error:
            raise ArtifactStore.normalize_os_error(error) from None

    @staticmethod
    def _missing_directory_chain(directory: Path) -> tuple[tuple[Path, ...], Path]:
        missing: list[Path] = []
        cursor = directory
        while not cursor.exists():
            missing.append(cursor)
            parent = cursor.parent
            if parent == cursor:
                raise ArtifactError(ArtifactErrorCode.STORAGE_FAILURE)
            cursor = parent
        return tuple(missing), cursor

    def _validate_existing_anchor(self, cursor: Path) -> None:
        if cursor == self._config.root or _inside(cursor, self._config.root):
            resolved_cursor = cursor.resolve(strict=True)
            if not _inside(resolved_cursor, self._config.root):
                raise ArtifactError(ArtifactErrorCode.STORAGE_FAILURE)

    def _create_secure_directory(self, created: Path) -> None:
        resolved_parent = created.parent.resolve(strict=True)
        created_is_root_ancestor = _inside(self._config.root, created)
        if not (
            created == self._config.root
            or created_is_root_ancestor
            or _inside(resolved_parent, self._config.root)
        ):
            raise ArtifactError(ArtifactErrorCode.STORAGE_FAILURE)
        with suppress(FileExistsError):
            created.mkdir(mode=0o700)
        resolved_created = created.resolve(strict=True)
        if created == self._config.root or created_is_root_ancestor:
            escaped = resolved_created != created
        else:
            escaped = not _inside(resolved_created, self._config.root)
        if escaped:
            raise ArtifactError(ArtifactErrorCode.STORAGE_FAILURE)
        self._fsync_directory(created.parent)
        self._fsync_directory(created)

    def _validate_posix_directory_permissions(self, directory: Path) -> None:
        if os.name == "nt":
            return
        current = self._config.root
        while True:
            if current.stat().st_mode & 0o077:
                raise ArtifactError(ArtifactErrorCode.STORAGE_FAILURE)
            if current == directory:
                break
            current = current / directory.relative_to(current).parts[0]

    def _ensure_directory(self, directory: Path) -> None:
        try:
            missing, cursor = self._missing_directory_chain(directory)
            self._validate_existing_anchor(cursor)
            for created in reversed(missing):
                self._create_secure_directory(created)
            self._validate_posix_directory_permissions(directory)
            self._fsync_directory(directory.parent)
            self._fsync_directory(directory)
        except ArtifactError:
            raise
        except OSError as error:
            raise self.normalize_os_error(error) from None

    def _safe_target(self, relative_path: str, *, create_parent: bool = True) -> Path:
        path = PurePosixPath(relative_path) if isinstance(relative_path, str) else None
        if (
            path is None
            or not relative_path
            or "\\" in relative_path
            or ":" in relative_path
            or relative_path.startswith("/")
            or path.as_posix() != relative_path
            or any(part in {"", ".", ".."} for part in path.parts)
        ):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        target = self._config.root.joinpath(*path.parts)
        try:
            if create_parent:
                self._ensure_directory(target.parent)
            resolved_parent = target.parent.resolve(strict=True)
            if not _inside(resolved_parent, self._config.root):
                raise ArtifactError(  # noqa: TRY301
                    ArtifactErrorCode.OUTPUT_ROOT_INSIDE_SOURCE
                )
            if target.is_symlink() or (
                target.exists()
                and not _inside(target.resolve(strict=True), self._config.root)
            ):
                raise ArtifactError(  # noqa: TRY301
                    ArtifactErrorCode.STORAGE_FAILURE
                )
        except FileNotFoundError:
            raise ArtifactError(ArtifactErrorCode.ARTIFACT_NOT_FOUND) from None
        except ArtifactError:
            raise
        except OSError as error:
            raise self.normalize_os_error(error) from None
        return target

    def _write_temp(self, target: Path, content: bytes) -> Path:
        temp_path = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
        try:
            self._fault_at(FaultPoint.BEFORE_TEMP_WRITE, target)
            descriptor = os.open(temp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "wb", closefd=True) as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            self._fault_at(FaultPoint.AFTER_TEMP_FSYNC, target)
            return temp_path  # noqa: TRY300
        except ArtifactError:
            with suppress(OSError):
                temp_path.unlink(missing_ok=True)
            raise
        except OSError as error:
            with suppress(OSError):
                temp_path.unlink(missing_ok=True)
            raise self.normalize_os_error(error) from None

    @staticmethod
    def _read_file_bounded(target: Path, *, max_bytes: int) -> bytes:
        """Read at most one byte beyond a strict caller-selected cap."""
        if type(max_bytes) is not int or max_bytes < 0:
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        with target.open("rb") as stream:
            content = stream.read(max_bytes + 1)
        if len(content) > max_bytes:
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        return content

    def _write_immutable(self, target: Path, content: bytes) -> None:  # noqa: C901, PLR0912
        temp_path: Path | None = None
        try:
            if target.exists():
                try:
                    if (
                        self._read_file_bounded(target, max_bytes=len(content))
                        == content
                    ):
                        self._fsync_directory(target.parent)
                        return
                except OSError as error:
                    raise self.normalize_os_error(error) from None
                raise ArtifactError(ArtifactErrorCode.IMMUTABLE_CONFLICT)  # noqa: TRY301
            temp_path = self._write_temp(target, content)
            self._fault_at(FaultPoint.BEFORE_PUBLISH, target)
            try:
                if os.name == "nt":
                    _windows_move_write_through(temp_path, target, replace=False)
                    temp_path = None
                else:
                    os.link(temp_path, target)
            except OSError as publish_error:
                if not (
                    isinstance(publish_error, FileExistsError)
                    or getattr(publish_error, "winerror", None)
                    in _WINDOWS_ALREADY_EXISTS
                ):
                    raise

                if target.is_symlink():
                    raise ArtifactError(ArtifactErrorCode.STORAGE_FAILURE) from None
                try:
                    if (
                        self._read_file_bounded(target, max_bytes=len(content))
                        != content
                    ):
                        raise ArtifactError(
                            ArtifactErrorCode.IMMUTABLE_CONFLICT
                        ) from None
                except OSError as error:
                    raise self.normalize_os_error(error) from None
            self._fsync_directory(target.parent)
            self._fault_at(FaultPoint.AFTER_PUBLISH, target)
        except ArtifactError:
            raise
        except OSError as error:
            raise self.normalize_os_error(error) from None
        finally:
            if temp_path is not None:
                with suppress(OSError):
                    temp_path.unlink(missing_ok=True)

    def _replace_atomic(self, target: Path, content: bytes) -> None:
        temp_path: Path | None = None
        try:
            temp_path = self._write_temp(target, content)
            self._fault_at(FaultPoint.BEFORE_PUBLISH, target)
            if os.name == "nt":
                _windows_move_write_through(temp_path, target, replace=True)
            else:
                temp_path.replace(target)
            temp_path = None
            self._fsync_directory(target.parent)
            self._fault_at(FaultPoint.AFTER_PUBLISH, target)
        except ArtifactError:
            raise
        except OSError as error:
            raise self.normalize_os_error(error) from None
        finally:
            if temp_path is not None:
                with suppress(OSError):
                    temp_path.unlink(missing_ok=True)

    @contextmanager
    def _manifest_lock(self) -> Iterator[None]:
        target = self._safe_target("manifests/.latest.lock")
        descriptor: int | None = None
        try:
            descriptor = os.open(target, os.O_RDWR | os.O_CREAT, 0o600)
            if os.name == "nt":
                if os.fstat(descriptor).st_size == 0:
                    os.write(descriptor, b"0")
                    os.fsync(descriptor)
                os.lseek(descriptor, 0, os.SEEK_SET)
            _set_manifest_file_lock(descriptor, unlock=False)
            yield
        except ArtifactError:
            raise
        except OSError as error:
            raise self.normalize_os_error(error) from None
        finally:
            if descriptor is not None:
                with suppress(OSError):
                    if os.name == "nt":
                        os.lseek(descriptor, 0, os.SEEK_SET)
                    _set_manifest_file_lock(descriptor, unlock=True)
                    os.close(descriptor)

    @contextmanager
    def execution_lease(self) -> Iterator[None]:
        """Hold one OS-released exclusive execution lease for this suite root."""
        target = self._safe_target(".execution.lock")
        descriptor: int | None = None
        try:
            descriptor = os.open(target, os.O_RDWR | os.O_CREAT, 0o600)
            if os.name == "nt":
                if os.fstat(descriptor).st_size == 0:
                    os.write(descriptor, b"0")
                    os.fsync(descriptor)
                os.lseek(descriptor, 0, os.SEEK_SET)
            _set_manifest_file_lock(descriptor, unlock=False)
            yield
        except ArtifactError:
            raise
        except OSError as error:
            raise self.normalize_os_error(error) from None
        finally:
            if descriptor is not None:
                with suppress(OSError):
                    if os.name == "nt":
                        os.lseek(descriptor, 0, os.SEEK_SET)
                    _set_manifest_file_lock(descriptor, unlock=True)
                    os.close(descriptor)

    def _read_bytes(
        self, relative_path: str, *, max_bytes: int = MAX_ARTIFACT_RECORD_BYTES
    ) -> bytes:
        try:
            target = self._safe_target(relative_path, create_parent=False)
            return self._read_file_bounded(target, max_bytes=max_bytes)
        except FileNotFoundError:
            raise ArtifactError(ArtifactErrorCode.ARTIFACT_NOT_FOUND) from None
        except ArtifactError:
            raise
        except OSError as error:
            raise self.normalize_os_error(error) from None

    def _verify_episode_references(self, episode: EpisodeRecord) -> None:
        previous_time = None
        for expected_sequence, record_id in enumerate(episode.tool_event_record_ids, 1):
            event = parse_tool_event_record(
                self._read_bytes(
                    f"tool-events/{_run_segment(episode.run_id)}/{record_id}.json"
                )
            )
            if (
                event.run_id != episode.run_id
                or event.episode_id != episode.episode_id
                or event.event.sequence != expected_sequence
                or (previous_time is not None and event.occurred_at < previous_time)
                or event.occurred_at > episode.completed_at
            ):
                raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
            previous_time = event.occurred_at
        for record_id in episode.artifact_record_ids:
            artifact = parse_artifact_metadata_record(
                self._read_bytes(
                    f"artifacts/{_run_segment(episode.run_id)}/{record_id}.json"
                )
            )
            if (
                artifact.run_id != episode.run_id
                or artifact.episode_id != episode.episode_id
                or artifact.terminal_outcome is not episode.outcome
            ):
                raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)

    def _verify_unique_episode(self, episode: EpisodeRecord) -> None:
        storage = _record_storage(episode)
        target = self._config.root.joinpath(*PurePosixPath(storage.relative_path).parts)
        if not target.exists():
            return
        current = parse_episode_record(self._read_bytes(storage.relative_path))
        if current.record_id != episode.record_id:
            raise ArtifactError(ArtifactErrorCode.IMMUTABLE_CONFLICT)

    def _authoritative_episode(self, artifact: ArtifactRecord) -> EpisodeRecord:
        relative_path = (
            f"episodes/{_run_segment(artifact.run_id)}/"
            f"{_episode_segment(artifact.episode_id)}.json"
        )
        episode = parse_episode_record(self._read_bytes(relative_path))
        if (
            episode.run_id != artifact.run_id
            or artifact.record_id not in episode.artifact_record_ids
            or artifact.terminal_outcome is not episode.outcome
        ):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        return episode

    def _episode_by_record_id(self, run_id: str, record_id: str) -> EpisodeRecord:
        directory = self._config.root / "episodes" / _run_segment(run_id)
        if not directory.exists():
            raise ArtifactError(ArtifactErrorCode.ARTIFACT_NOT_FOUND)
        matches: list[EpisodeRecord] = []
        try:
            paths = tuple(directory.glob("*.json"))
        except OSError as error:
            raise self.normalize_os_error(error) from None
        for path in paths:
            episode = parse_episode_record(
                self._read_bytes(path.relative_to(self._config.root).as_posix())
            )
            if episode.record_id == record_id:
                matches.append(episode)
        if len(matches) != 1:
            raise ArtifactError(ArtifactErrorCode.ARTIFACT_NOT_FOUND)
        return matches[0]

    def _episodes_for_run(self, run_id: str) -> dict[str, EpisodeRecord]:
        directory = self._config.root / "episodes" / _run_segment(run_id)
        if not directory.exists():
            return {}
        try:
            paths = tuple(directory.glob("*.json"))
        except OSError as error:
            raise self.normalize_os_error(error) from None
        episodes: dict[str, EpisodeRecord] = {}
        for path in paths:
            episode = parse_episode_record(
                self._read_bytes(path.relative_to(self._config.root).as_posix())
            )
            if episode.run_id != run_id or episode.record_id in episodes:
                raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
            episodes[episode.record_id] = episode
        return episodes

    def _manifest_episodes_for_run(self, run_id: str) -> dict[str, EpisodeRecord]:
        """Return only episodes visible through the latest verified manifest."""
        latest = self.latest_manifest_id()
        if latest is None:
            return {}
        snapshot = self.load_latest_verified_snapshot()
        if snapshot.run is None or snapshot.run.run_id != run_id:
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        episodes = {
            item.record_id: item for item in snapshot.episodes if item.run_id == run_id
        }
        if len(episodes) != len(snapshot.episodes):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        return episodes

    def _verify_checkpoint(self, checkpoint: CheckpointRecord) -> None:
        all_episodes = self._manifest_episodes_for_run(checkpoint.run_id)
        expected_completed = tuple(
            sorted(
                record_id
                for record_id, episode in all_episodes.items()
                if episode.completed_at <= checkpoint.created_at
            )
        )
        if checkpoint.completed_episode_record_ids != expected_completed:
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        completed: dict[str, EpisodeRecord] = {}
        for record_id in checkpoint.completed_episode_record_ids:
            episode = all_episodes.get(record_id)
            if (
                episode is None
                or episode.run_id != checkpoint.run_id
                or episode.completed_at > checkpoint.created_at
            ):
                raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
            completed[record_id] = episode
        failures = sorted(
            (
                episode
                for episode in completed.values()
                if episode.outcome in {OutcomeClass.FAILURE, OutcomeClass.INCOMPLETE}
            ),
            key=lambda item: (item.completed_at, item.record_id),
        )
        expected_first = None if not failures else failures[0].record_id
        if checkpoint.first_failure_episode_record_id != expected_first:
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        directory = self._config.root / "checkpoints" / _run_segment(checkpoint.run_id)
        current_path = directory / f"{checkpoint.sequence:08d}.json"
        if current_path.exists():
            current = parse_checkpoint_record(
                self._read_bytes(current_path.relative_to(self._config.root).as_posix())
            )
            if current.record_id != checkpoint.record_id:
                raise ArtifactError(ArtifactErrorCode.IMMUTABLE_CONFLICT)
            return
        if checkpoint.sequence == 1:
            return
        previous = parse_checkpoint_record(
            self._read_bytes(
                f"checkpoints/{_run_segment(checkpoint.run_id)}/"
                f"{checkpoint.sequence - 1:08d}.json"
            )
        )
        if (
            previous.record_id != checkpoint.previous_checkpoint_id
            or previous.run_id != checkpoint.run_id
            or previous.sequence != checkpoint.sequence - 1
            or previous.created_at > checkpoint.created_at
            or not set(previous.completed_episode_record_ids).issubset(
                checkpoint.completed_episode_record_ids
            )
            or (
                previous.first_failure_episode_record_id is not None
                and checkpoint.first_failure_episode_record_id
                != previous.first_failure_episode_record_id
            )
        ):
            raise ArtifactError(ArtifactErrorCode.IMMUTABLE_CONFLICT)

    def _validate_payload(
        self,
        payload: SanitizedPayload,
        *,
        decision: PrivacyDecision,
    ) -> SanitizedPayload:
        if not isinstance(payload, SanitizedPayload):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        expected = self._sanitizer.sanitize(
            payload.to_json_value(),
            redact_business=decision is PrivacyDecision.REDACT,
        )
        if (
            payload.profile is not expected.profile
            or payload.sha256 != expected.sha256
            or payload.to_json_value() != expected.to_json_value()
        ):
            raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
        return expected

    def _validate_screenshot_attachment(
        self,
        record: ArtifactRecord,
        attachment: TrustedScreenshotAttachment,
    ) -> bytes:
        if (
            not isinstance(attachment, TrustedScreenshotAttachment)
            or not attachment._matches(record)  # noqa: SLF001
            or self._screenshot_source is None
        ):
            raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
        decision = privacy_decision(
            self._config.environment,
            record.terminal_outcome,
            record.artifact_kind,
            debug=self._config.debug,
        )
        allowed_profiles = (
            {SanitizationProfile.BUSINESS_REDACTED}
            if decision is PrivacyDecision.REDACT
            else {
                SanitizationProfile.CREDENTIAL_SAFE,
                SanitizationProfile.BUSINESS_REDACTED,
            }
        )
        if attachment.profile not in allowed_profiles:
            raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
        try:
            return self._screenshot_source._content_for(  # noqa: SLF001
                attachment,
                run_id=record.run_id,
                episode_id=record.episode_id,
            )
        except ArtifactError:
            raise
        except Exception:  # noqa: BLE001
            raise ArtifactError(ArtifactErrorCode.POLICY_DENIED) from None

    def _validate_run_binding(self, record: StoredRecord) -> None:
        """Enforce the one-run ledger identity for every record shape."""
        configured_hash = self._config.expected_configuration_hash
        if configured_hash is None:
            return
        expected_configuration_hash = require_hash(configured_hash)
        expected_run_id = self._config.expected_run_id
        if expected_run_id is None:
            expected_model = require_public_model_id(
                self._config.expected_public_model_id
            )
            conflict = (
                isinstance(record, AnonymousSummaryRecord)
                and (
                    record.configuration_hash != expected_configuration_hash
                    or record.model_id != expected_model
                )
            ) or (
                isinstance(record, ArtifactManifest)
                and record.configuration_hash != expected_configuration_hash
            )
            if conflict:
                raise ArtifactError(ArtifactErrorCode.IMMUTABLE_CONFLICT)
            return
        expected_record_id = require_hash(self._config.expected_run_record_id)
        conflict = False
        if isinstance(record, RunRecord):
            conflict = (
                record.run_id != expected_run_id
                or record.record_id != expected_record_id
                or record.configuration_hash != expected_configuration_hash
            )
        elif isinstance(
            record,
            (EpisodeRecord, ToolEventRecord, ArtifactRecord, CheckpointRecord),
        ):
            conflict = record.run_id != expected_run_id
        elif isinstance(record, AnonymousSummaryRecord):
            conflict = record.configuration_hash != expected_configuration_hash
        elif isinstance(record, ArtifactManifest):
            manifest_record_id = expected_record_id
            conflict = (
                record.run_record_id != manifest_record_id
                or record.configuration_hash != expected_configuration_hash
            )
        if conflict:
            raise ArtifactError(ArtifactErrorCode.IMMUTABLE_CONFLICT)

    def _validate_policy(
        self, record: StoredRecord, *, outcome: OutcomeClass
    ) -> tuple[_RecordStorage, PrivacyDecision]:
        storage = _record_storage(record)
        parsed_storage = _record_storage(
            _parse_stored_record(storage.schema_name, storage.canonical_bytes)
        )
        if parsed_storage != storage:
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        decision = privacy_decision(
            self._config.environment,
            outcome,
            storage.artifact_kind,
            debug=self._config.debug,
        )
        if decision is PrivacyDecision.OMIT:
            raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
        self._validate_run_binding(record)
        if (
            isinstance(record, RunRecord)
            and record.environment is not self._config.environment
        ):
            raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
        if (
            isinstance(record, ArtifactManifest)
            and record.environment is not self._config.environment
        ):
            raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
        if isinstance(record, EpisodeRecord) and record.outcome is not outcome:
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        if (
            isinstance(record, ArtifactRecord)
            and record.terminal_outcome is not outcome
        ):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        if isinstance(record, AnonymousSummaryRecord):
            record.assert_aggregate_safe()
        payload = _protected_payload(record)
        if payload is not None:
            self._validate_payload(payload, decision=decision)
        self._sanitizer.assert_safe_bytes(
            storage.canonical_bytes, redact_business=decision is PrivacyDecision.REDACT
        )
        return storage, decision

    def _publish_record(
        self, record: StoredRecord, *, outcome: OutcomeClass, verify_links: bool
    ) -> ManifestEntry:
        storage, _ = self._validate_policy(record, outcome=outcome)
        if verify_links:
            if isinstance(record, EpisodeRecord):
                self._verify_episode_references(record)
                self._verify_unique_episode(record)
            elif isinstance(record, ArtifactRecord):
                self._authoritative_episode(record)
            elif isinstance(record, CheckpointRecord):
                self._verify_checkpoint(record)
        self._write_immutable(
            self._safe_target(storage.relative_path), storage.canonical_bytes
        )
        return ManifestEntry(
            artifact_kind=storage.artifact_kind.value,
            record_id=storage.record_id,
            relative_path=storage.relative_path,
            sha256=sha256_bytes(storage.canonical_bytes),
            size_bytes=len(storage.canonical_bytes),
            schema_name=storage.schema_name,
            schema_version=SCHEMA_VERSION,
        )

    def write(self, record: StoredRecord, *, outcome: OutcomeClass) -> ManifestEntry:
        """Persist a standalone record when it has no content-cycle dependency."""
        if isinstance(record, ArtifactRecord):
            raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
        return self._publish_record(record, outcome=outcome, verify_links=True)

    def _bundle_content_bytes(
        self,
        record: ArtifactRecord,
        attachment: TrustedScreenshotAttachment | SanitizedPayload,
    ) -> bytes:
        if record.artifact_kind is ArtifactKind.SCREENSHOT:
            if not isinstance(attachment, TrustedScreenshotAttachment):
                raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
            return self._validate_screenshot_attachment(record, attachment)
        if (
            not isinstance(attachment, SanitizedPayload)
            or record.media_type != "application/json"
        ):
            raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
        decision = privacy_decision(
            self._config.environment,
            record.terminal_outcome,
            record.artifact_kind,
            debug=self._config.debug,
        )
        checked = self._validate_payload(attachment, decision=decision)
        return canonical_json_text(checked.to_json_value()).encode()

    @staticmethod
    def _screenshot_authorization_id(record: ArtifactRecord) -> str:
        proof = record.screenshot_reference
        if proof is None or record.artifact_kind is not ArtifactKind.SCREENSHOT:
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        return content_id(
            "trusted-screenshot-attachment",
            cast(
                "JsonValue",
                {
                    "episode_id": record.episode_id,
                    "proof": proof.to_json_value(),
                    "run_id": record.run_id,
                },
            ),
        )

    def _write_screenshot_authorization(
        self,
        record: ArtifactRecord,
        attachment: TrustedScreenshotAttachment,
    ) -> None:
        if (
            not attachment._matches(record)  # noqa: SLF001
            or attachment.attachment_id != self._screenshot_authorization_id(record)
        ):
            raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
        receipt = canonical_record_bytes(
            cast(
                "JsonValue",
                {
                    "artifact_record_id": record.record_id,
                    "attachment_id": attachment.attachment_id,
                    "content_sha256": record.content_sha256,
                    "schema_version": SCHEMA_VERSION,
                },
            )
        )
        self._write_immutable(
            self._safe_target(f"authorizations/{record.record_id}.json"),
            receipt,
        )

    def _has_screenshot_authorization(self, record: ArtifactRecord) -> bool:
        try:
            raw = self._read_bytes(f"authorizations/{record.record_id}.json")
        except ArtifactError as error:
            if error.reason_code is ArtifactErrorCode.ARTIFACT_NOT_FOUND:
                return False
            raise
        parsed_receipt = parse_canonical_record(raw)
        receipt_version = parsed_receipt.get("schema_version")
        if type(receipt_version) is not int:
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        if receipt_version != SCHEMA_VERSION:
            raise ArtifactError(ArtifactErrorCode.UNKNOWN_SCHEMA_VERSION)
        receipt = exact_object(
            parsed_receipt,
            frozenset(
                {
                    "artifact_record_id",
                    "attachment_id",
                    "content_sha256",
                    "schema_version",
                }
            ),
        )
        return (
            require_hash(receipt["artifact_record_id"]) == record.record_id
            and require_hash(receipt["content_sha256"]) == record.content_sha256
            and require_hash(receipt["attachment_id"])
            == self._screenshot_authorization_id(record)
        )

    def write_episode_bundle(  # noqa: C901
        self,
        episode: EpisodeRecord,
        *,
        tool_events: tuple[ToolEventRecord, ...],
        artifacts: tuple[ArtifactRecord, ...],
        artifact_contents: tuple[TrustedScreenshotAttachment | SanitizedPayload, ...],
    ) -> tuple[ManifestEntry, ...]:
        """Publish blobs, metadata/events, and finally the complete episode."""
        if (
            not isinstance(episode, EpisodeRecord)
            or type(tool_events) is not tuple
            or any(not isinstance(item, ToolEventRecord) for item in tool_events)
            or type(artifacts) is not tuple
            or any(not isinstance(item, ArtifactRecord) for item in artifacts)
            or type(artifact_contents) is not tuple
            or len(artifact_contents) != len(artifacts)
            or tuple(item.record_id for item in tool_events)
            != episode.tool_event_record_ids
            or tuple(sorted(item.record_id for item in artifacts))
            != episode.artifact_record_ids
        ):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        artifact_keys = tuple(
            (item.run_id, item.episode_id, item.artifact_id) for item in artifacts
        )
        if len(artifact_keys) != len(set(artifact_keys)):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        self._validate_policy(episode, outcome=episode.outcome)
        self._verify_unique_episode(episode)
        for event_record in tool_events:
            self._validate_policy(event_record, outcome=episode.outcome)
        for artifact_record in artifacts:
            self._validate_policy(artifact_record, outcome=episode.outcome)
        previous_time = None
        for expected_sequence, event in enumerate(tool_events, 1):
            if (
                event.run_id != episode.run_id
                or event.episode_id != episode.episode_id
                or event.event.sequence != expected_sequence
                or (previous_time is not None and event.occurred_at < previous_time)
                or event.occurred_at > episode.completed_at
            ):
                raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
            previous_time = event.occurred_at
        content_bytes: list[bytes] = []
        for artifact, attachment in zip(artifacts, artifact_contents, strict=True):
            if (
                artifact.run_id != episode.run_id
                or artifact.episode_id != episode.episode_id
                or artifact.terminal_outcome is not episode.outcome
            ):
                raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
            content = self._bundle_content_bytes(artifact, attachment)
            self._preflight_blob(artifact, content)
            content_bytes.append(content)
        for artifact, attachment in zip(artifacts, artifact_contents, strict=True):
            if isinstance(attachment, TrustedScreenshotAttachment):
                self._write_screenshot_authorization(artifact, attachment)
        entries = [
            self._write_blob(artifact, content)
            for artifact, content in zip(artifacts, content_bytes, strict=True)
        ]
        entries.extend(
            self._publish_record(item, outcome=episode.outcome, verify_links=False)
            for item in tool_events
        )
        entries.extend(
            self._publish_record(item, outcome=episode.outcome, verify_links=False)
            for item in artifacts
        )
        entries.append(
            self._publish_record(episode, outcome=episode.outcome, verify_links=True)
        )
        for artifact, attachment in zip(artifacts, artifact_contents, strict=True):
            if isinstance(attachment, TrustedScreenshotAttachment):
                self._pending_screenshots[artifact.record_id] = attachment
        return tuple(entries)

    def _verify_stored_artifact(self, record: ArtifactRecord) -> None:
        stored = parse_artifact_metadata_record(
            self._read_bytes(_record_storage(record).relative_path)
        )
        if (
            stored.record_id != record.record_id
            or stored.canonical_bytes() != record.canonical_bytes()
        ):
            raise ArtifactError(ArtifactErrorCode.IMMUTABLE_CONFLICT)
        self._authoritative_episode(record)

    def _preflight_blob(self, record: ArtifactRecord, content: bytes) -> str:
        decision = privacy_decision(
            self._config.environment,
            record.terminal_outcome,
            record.artifact_kind,
            debug=self._config.debug,
        )
        if decision is PrivacyDecision.OMIT:
            raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
        self._validate_run_binding(record)
        self._validate_payload(record.metadata, decision=decision)
        content_hash = sha256_bytes(content)
        if len(content) != record.size_bytes or content_hash != record.content_sha256:
            raise ArtifactError(ArtifactErrorCode.HASH_MISMATCH)
        self._sanitizer.assert_safe_bytes(
            content, redact_business=decision is PrivacyDecision.REDACT
        )
        if record.artifact_kind is ArtifactKind.SCREENSHOT:
            proof = record.screenshot_reference
            if proof is None:
                raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
            validate_screenshot_png(content, width=proof.width, height=proof.height)
        return content_hash

    def _write_blob(self, record: ArtifactRecord, content: bytes) -> ManifestEntry:
        content_hash = self._preflight_blob(record, content)
        relative_path = f"blobs/{content_hash[:2]}/{content_hash}.blob"
        self._write_immutable(self._safe_target(relative_path), content)
        return ManifestEntry(
            artifact_kind="screenshot_blob"
            if record.artifact_kind is ArtifactKind.SCREENSHOT
            else "artifact_blob",
            record_id=content_hash,
            relative_path=relative_path,
            sha256=content_hash,
            size_bytes=len(content),
            schema_name=BLOB_SCHEMA_NAME,
            schema_version=SCHEMA_VERSION,
        )

    def write_artifact_content(
        self,
        record: ArtifactRecord,
        attachment: TrustedScreenshotAttachment,
    ) -> ManifestEntry:
        """Persist an authoritative screenshot only from its live controller claim."""
        if not isinstance(record, ArtifactRecord) or not isinstance(
            attachment, TrustedScreenshotAttachment
        ):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        if record.artifact_kind is not ArtifactKind.SCREENSHOT:
            raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
        self._verify_stored_artifact(record)
        content = self._validate_screenshot_attachment(record, attachment)
        self._write_screenshot_authorization(record, attachment)
        return self._write_blob(record, content)

    def write_sanitized_json_content(
        self, record: ArtifactRecord, payload: SanitizedPayload
    ) -> ManifestEntry:
        """Persist generic content only as exact typed sanitized canonical JSON."""
        if (
            not isinstance(record, ArtifactRecord)
            or record.artifact_kind is not ArtifactKind.ARTIFACT
            or record.media_type != "application/json"
            or not isinstance(payload, SanitizedPayload)
        ):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        decision = privacy_decision(
            self._config.environment,
            record.terminal_outcome,
            record.artifact_kind,
            debug=self._config.debug,
        )
        checked = self._validate_payload(payload, decision=decision)
        self._verify_stored_artifact(record)
        return self._write_blob(
            record, canonical_json_text(checked.to_json_value()).encode()
        )

    def latest_manifest_id(self) -> str | None:
        """Return the verified mutable latest pointer, if present."""
        try:
            raw = self._read_bytes("manifests/latest.json")
        except ArtifactError as error:
            if error.reason_code is ArtifactErrorCode.ARTIFACT_NOT_FOUND:
                return None
            raise
        parsed_record = parse_canonical_record(raw)
        pointer_version = parsed_record.get("schema_version")
        if type(pointer_version) is not int:
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        if pointer_version != SCHEMA_VERSION:
            raise ArtifactError(ArtifactErrorCode.UNKNOWN_SCHEMA_VERSION)
        record = exact_object(
            parsed_record,
            frozenset({"manifest_id", "schema_version"}),
        )
        return require_hash(record["manifest_id"])

    def _verify_manifest_entry(
        self,
        entry: ManifestEntry,
    ) -> StoredRecord | None:
        if entry.schema_version != SCHEMA_VERSION:
            raise ArtifactError(ArtifactErrorCode.UNKNOWN_SCHEMA_VERSION)
        max_bytes = (
            MAX_ARTIFACT_BLOB_BYTES
            if entry.schema_name == BLOB_SCHEMA_NAME
            else MAX_ARTIFACT_RECORD_BYTES
        )
        if entry.size_bytes > max_bytes:
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        raw = self._read_bytes(
            entry.relative_path,
            max_bytes=max_bytes,
        )
        if len(raw) != entry.size_bytes or sha256_bytes(raw) != entry.sha256:
            raise ArtifactError(ArtifactErrorCode.HASH_MISMATCH)
        if entry.schema_name == BLOB_SCHEMA_NAME:
            if (
                entry.artifact_kind not in {"artifact_blob", "screenshot_blob"}
                or entry.record_id != entry.sha256
                or entry.relative_path
                != f"blobs/{entry.record_id[:2]}/{entry.record_id}.blob"
            ):
                raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
            return None
        record = _parse_stored_record(entry.schema_name, raw)
        storage = _record_storage(record)
        record_outcome = (
            record.outcome
            if isinstance(record, (EpisodeRecord, AnonymousSummaryRecord))
            else record.terminal_outcome
            if isinstance(record, ArtifactRecord)
            else OutcomeClass.INCOMPLETE
        )
        self._validate_policy(record, outcome=record_outcome)
        if (
            entry.artifact_kind != storage.artifact_kind.value
            or entry.record_id != storage.record_id
            or entry.relative_path != storage.relative_path
        ):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        return record

    def _verify_manifest_graph(  # noqa: C901, PLR0912, PLR0915
        self,
        manifest: ArtifactManifest,
        verified: tuple[tuple[ManifestEntry, StoredRecord | None], ...],
    ) -> None:
        records = tuple(record for _, record in verified if record is not None)
        blobs = tuple(entry for entry, record in verified if record is None)
        summaries = tuple(
            item for item in records if isinstance(item, AnonymousSummaryRecord)
        )
        summary_keys = tuple(
            (
                item.anonymous_ids.profile_id,
                item.anonymous_ids.scenario_id,
                item.model_id,
                item.configuration_hash,
            )
            for item in summaries
        )
        if len(summary_keys) != len(set(summary_keys)):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        if manifest.environment is Environment.PRODUCTION:
            if (
                blobs
                or not summaries
                or any(
                    not isinstance(item, (AnonymousSummaryRecord, ArtifactManifest))
                    for item in records
                )
            ):
                raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
            return
        if manifest.run_record_id is None:
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        runs = tuple(item for item in records if isinstance(item, RunRecord))
        if len(runs) != 1 or runs[0].record_id != manifest.run_record_id:
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        run_id = runs[0].run_id
        episodes = {
            item.record_id: item for item in records if isinstance(item, EpisodeRecord)
        }
        events = {
            item.record_id: item
            for item in records
            if isinstance(item, ToolEventRecord)
        }
        artifacts = {
            item.record_id: item for item in records if isinstance(item, ArtifactRecord)
        }
        artifact_keys = tuple(
            (item.run_id, item.episode_id, item.artifact_id)
            for item in artifacts.values()
        )
        if len(artifact_keys) != len(set(artifact_keys)):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        checkpoints = tuple(
            item for item in records if isinstance(item, CheckpointRecord)
        )
        run_bound: tuple[
            EpisodeRecord | ToolEventRecord | ArtifactRecord | CheckpointRecord,
            ...,
        ] = (
            *episodes.values(),
            *events.values(),
            *artifacts.values(),
            *checkpoints,
        )
        if any(item.run_id != run_id for item in run_bound):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        timestamps = (
            runs[0].started_at,
            *(item.completed_at for item in episodes.values()),
            *(item.occurred_at for item in events.values()),
            *(item.created_at for item in checkpoints),
        )
        if any(
            value < runs[0].started_at or value > manifest.created_at
            for value in timestamps
        ):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        referenced_events: set[str] = set()
        referenced_artifacts: set[str] = set()
        for episode in episodes.values():
            previous_time = None
            for expected_sequence, record_id in enumerate(
                episode.tool_event_record_ids, 1
            ):
                event = events.get(record_id)
                if (
                    event is None
                    or event.episode_id != episode.episode_id
                    or event.event.sequence != expected_sequence
                    or (previous_time is not None and event.occurred_at < previous_time)
                    or event.occurred_at > episode.completed_at
                ):
                    raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
                previous_time = event.occurred_at
                referenced_events.add(record_id)
            for record_id in episode.artifact_record_ids:
                artifact = artifacts.get(record_id)
                if (
                    artifact is None
                    or artifact.episode_id != episode.episode_id
                    or artifact.terminal_outcome is not episode.outcome
                ):
                    raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
                referenced_artifacts.add(record_id)
        if referenced_events != set(events) or referenced_artifacts != set(artifacts):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        blob_by_hash = {entry.record_id: entry for entry in blobs}
        if len(blob_by_hash) != len(blobs):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        used_blobs: set[str] = set()
        for artifact in artifacts.values():
            blob = blob_by_hash.get(artifact.content_sha256)
            expected_kind = (
                "screenshot_blob"
                if artifact.artifact_kind is ArtifactKind.SCREENSHOT
                else "artifact_blob"
            )
            if (
                blob is None
                or blob.artifact_kind != expected_kind
                or blob.size_bytes != artifact.size_bytes
            ):
                raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
            blob_bytes = self._read_bytes(
                blob.relative_path, max_bytes=MAX_ARTIFACT_BLOB_BYTES
            )
            decision = privacy_decision(
                self._config.environment,
                artifact.terminal_outcome,
                artifact.artifact_kind,
                debug=self._config.debug,
            )
            self._sanitizer.assert_safe_bytes(
                blob_bytes,
                redact_business=decision is PrivacyDecision.REDACT,
            )
            if artifact.artifact_kind is ArtifactKind.SCREENSHOT:
                proof = artifact.screenshot_reference
                if proof is None:
                    raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
                required_profile = (
                    SanitizationProfile.BUSINESS_REDACTED
                    if decision is PrivacyDecision.REDACT
                    else None
                )
                if (
                    required_profile is not None
                    and proof.profile is not required_profile
                ):
                    raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
                validate_screenshot_png(
                    blob_bytes,
                    width=proof.width,
                    height=proof.height,
                )
            if artifact.artifact_kind is ArtifactKind.ARTIFACT:
                try:
                    decoded = blob_bytes.decode()
                except UnicodeError:
                    raise ArtifactError(ArtifactErrorCode.POLICY_DENIED) from None
                sanitized = self._sanitizer.sanitize(
                    parse_json_text(decoded),
                    redact_business=decision is PrivacyDecision.REDACT,
                )
                if (
                    canonical_json_text(sanitized.to_json_value()).encode()
                    != blob_bytes
                ):
                    raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
            used_blobs.add(blob.record_id)
        if used_blobs != set(blob_by_hash):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        ordered_checkpoints = tuple(sorted(checkpoints, key=lambda item: item.sequence))
        if tuple(item.sequence for item in ordered_checkpoints) != tuple(
            range(1, len(ordered_checkpoints) + 1)
        ):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        previous_checkpoint: CheckpointRecord | None = None
        for checkpoint in ordered_checkpoints:
            expected_completed = tuple(
                sorted(
                    record_id
                    for record_id, episode in episodes.items()
                    if episode.completed_at <= checkpoint.created_at
                )
            )
            if checkpoint.completed_episode_record_ids != expected_completed:
                raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
            completed = [
                episodes.get(record_id)
                for record_id in checkpoint.completed_episode_record_ids
            ]
            if any(item is None for item in completed):
                raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
            typed_completed = cast("list[EpisodeRecord]", completed)
            failures = sorted(
                (
                    item
                    for item in typed_completed
                    if item.outcome in {OutcomeClass.FAILURE, OutcomeClass.INCOMPLETE}
                ),
                key=lambda item: (item.completed_at, item.record_id),
            )
            expected_first = None if not failures else failures[0].record_id
            if checkpoint.first_failure_episode_record_id != expected_first:
                raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
            if previous_checkpoint is None:
                if checkpoint.previous_checkpoint_id is not None:
                    raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
            elif (
                checkpoint.previous_checkpoint_id != previous_checkpoint.record_id
                or checkpoint.created_at < previous_checkpoint.created_at
                or not set(previous_checkpoint.completed_episode_record_ids).issubset(
                    checkpoint.completed_episode_record_ids
                )
                or (
                    previous_checkpoint.first_failure_episode_record_id is not None
                    and checkpoint.first_failure_episode_record_id
                    != previous_checkpoint.first_failure_episode_record_id
                )
            ):
                raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
            previous_checkpoint = checkpoint

    def _manifest_history(
        self,
        manifest: ArtifactManifest,
    ) -> tuple[ArtifactManifest, ...]:
        history: list[ArtifactManifest] = []
        seen: set[str] = {manifest.manifest_id}
        child = manifest
        while child.previous_manifest_id is not None:
            expected = child.previous_manifest_id
            if expected in seen:
                raise ArtifactError(ArtifactErrorCode.IMMUTABLE_CONFLICT)
            previous = parse_artifact_manifest(
                self._read_bytes(f"manifests/{expected}.json")
            )
            if (
                previous.manifest_id != expected
                or previous.environment is not manifest.environment
                or previous.configuration_hash != manifest.configuration_hash
                or previous.run_record_id != manifest.run_record_id
                or previous.created_at > child.created_at
                or not set(previous.entries).issubset(child.entries)
            ):
                raise ArtifactError(ArtifactErrorCode.IMMUTABLE_CONFLICT)
            seen.add(expected)
            history.append(previous)
            child = previous
        return tuple(history)

    def _verify_manifest(  # noqa: C901, PLR0912
        self,
        manifest: ArtifactManifest,
    ) -> tuple[tuple[ManifestEntry, StoredRecord | None], ...]:
        if manifest.environment is not self._config.environment:
            raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
        history = self._manifest_history(manifest)
        if manifest.previous_manifest_id is not None:
            previous = parse_artifact_manifest(
                self._read_bytes(f"manifests/{manifest.previous_manifest_id}.json")
            )
            if (
                previous.manifest_id != manifest.previous_manifest_id
                or previous.environment is not manifest.environment
                or previous.configuration_hash != manifest.configuration_hash
                or previous.run_record_id != manifest.run_record_id
                or not set(previous.entries).issubset(manifest.entries)
                or previous.created_at > manifest.created_at
            ):
                raise ArtifactError(ArtifactErrorCode.IMMUTABLE_CONFLICT)
        if manifest.environment is not Environment.PRODUCTION:
            if manifest.run_record_id is None:
                raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
            run = parse_run_record(
                self._read_bytes(f"runs/{manifest.run_record_id}.json")
            )
            if (
                run.environment is not manifest.environment
                or run.configuration_hash != manifest.configuration_hash
            ):
                raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        verified = tuple(
            (entry, self._verify_manifest_entry(entry)) for entry in manifest.entries
        )
        if history:
            previous_entries = set(history[0].entries)
            for entry, record in verified:
                if entry in previous_entries:
                    continue
                timestamp = (
                    record.completed_at
                    if isinstance(record, EpisodeRecord)
                    else record.occurred_at
                    if isinstance(record, ToolEventRecord)
                    else record.created_at
                    if isinstance(record, CheckpointRecord)
                    else None
                )
                if timestamp is not None and timestamp <= history[0].created_at:
                    raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        for _, record in verified:
            if (
                isinstance(record, RunRecord)
                and record.configuration_hash != manifest.configuration_hash
            ):
                raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
            if isinstance(record, AnonymousSummaryRecord):
                record.assert_aggregate_safe()
                if record.configuration_hash != manifest.configuration_hash:
                    raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
            if isinstance(record, ArtifactManifest) and (
                record.environment is not manifest.environment
                or record.configuration_hash != manifest.configuration_hash
            ):
                raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        manifest_records = {
            record.manifest_id: record
            for _, record in verified
            if isinstance(record, ArtifactManifest)
        }
        if set(manifest_records) != {item.manifest_id for item in history} or any(
            manifest_records[item.manifest_id].canonical_bytes()
            != item.canonical_bytes()
            for item in history
        ):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        self._verify_manifest_graph(manifest, verified)
        return verified

    def load_latest_verified_snapshot(self) -> VerifiedArtifactSnapshot:
        """Load latest, verify its chain and graph, and return typed metadata."""
        latest = self.latest_manifest_id()
        if latest is None:
            raise ArtifactError(ArtifactErrorCode.ARTIFACT_NOT_FOUND)
        manifest = parse_artifact_manifest(self._read_bytes(f"manifests/{latest}.json"))
        if manifest.manifest_id != latest:
            raise ArtifactError(ArtifactErrorCode.IMMUTABLE_CONFLICT)
        self._manifest_history(manifest)
        verified = self._verify_manifest(manifest)
        records = tuple(record for _, record in verified if record is not None)
        runs = tuple(item for item in records if isinstance(item, RunRecord))
        return VerifiedArtifactSnapshot(
            manifest=manifest,
            run=None if not runs else runs[0],
            episodes=tuple(
                sorted(
                    (item for item in records if isinstance(item, EpisodeRecord)),
                    key=lambda item: (
                        item.completed_at,
                        item.episode_id,
                        item.record_id,
                    ),
                )
            ),
            tool_events=tuple(
                sorted(
                    (item for item in records if isinstance(item, ToolEventRecord)),
                    key=lambda item: (
                        item.episode_id,
                        item.event.sequence,
                        item.occurred_at,
                        item.record_id,
                    ),
                )
            ),
            artifacts=tuple(
                sorted(
                    (item for item in records if isinstance(item, ArtifactRecord)),
                    key=lambda item: (
                        item.episode_id,
                        item.artifact_id,
                        item.record_id,
                    ),
                )
            ),
            checkpoints=tuple(
                sorted(
                    (item for item in records if isinstance(item, CheckpointRecord)),
                    key=lambda item: (item.sequence, item.created_at, item.record_id),
                )
            ),
            summaries=tuple(
                sorted(
                    (
                        item
                        for item in records
                        if isinstance(item, AnonymousSummaryRecord)
                    ),
                    key=lambda item: (
                        item.anonymous_ids.profile_id,
                        item.anonymous_ids.scenario_id,
                        item.model_id,
                        item.configuration_hash,
                        item.record_id,
                    ),
                )
            ),
            graph_verified=True,
            _marker=_VERIFIED_SNAPSHOT_MARKER,
        )

    @classmethod
    def open_latest_verified(
        cls,
        *,
        root: Path,
        sanitizer: ArtifactSanitizer,
        source_root: Path | None = None,
        debug: bool = False,
    ) -> tuple[ArtifactStore, VerifiedArtifactSnapshot]:
        """Discover a non-production ledger environment, then fully verify it."""
        if not isinstance(root, Path) or not isinstance(sanitizer, ArtifactSanitizer):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        probe_config = ArtifactOutputConfig.create(
            environment=Environment.BENCHMARK,
            root=root,
            source_root=source_root,
            debug=debug,
        )
        probe = cls(probe_config, sanitizer)
        latest = probe.latest_manifest_id()
        if latest is None:
            raise ArtifactError(ArtifactErrorCode.ARTIFACT_NOT_FOUND)
        manifest = parse_artifact_manifest(
            probe._read_bytes(f"manifests/{latest}.json")
        )
        if manifest.manifest_id != latest or manifest.environment not in {
            Environment.BENCHMARK,
            Environment.STAGING,
        }:
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        config = ArtifactOutputConfig.create(
            environment=manifest.environment,
            root=root,
            source_root=source_root,
            debug=debug,
        )
        store = cls(config, sanitizer)
        snapshot = store.load_latest_verified_snapshot()
        if snapshot.manifest.manifest_id != latest:
            raise ArtifactError(ArtifactErrorCode.IMMUTABLE_CONFLICT)
        return store, snapshot

    def load_verified_json_artifact(
        self,
        snapshot: VerifiedArtifactSnapshot,
        artifact_record_id: str,
    ) -> SanitizedPayload:
        """Load one current generic JSON blob only through its verified metadata."""
        if not isinstance(snapshot, VerifiedArtifactSnapshot):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        record_id = require_hash(artifact_record_id)
        current = self.load_latest_verified_snapshot()
        if (
            snapshot.manifest.manifest_id != current.manifest.manifest_id
            or snapshot.manifest.canonical_bytes() != current.manifest.canonical_bytes()
        ):
            raise ArtifactError(ArtifactErrorCode.IMMUTABLE_CONFLICT)
        matches = tuple(
            record for record in current.artifacts if record.record_id == record_id
        )
        if len(matches) != 1:
            raise ArtifactError(ArtifactErrorCode.ARTIFACT_NOT_FOUND)
        record = matches[0]
        if (
            record.artifact_kind is not ArtifactKind.ARTIFACT
            or record.media_type != "application/json"
        ):
            raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
        blob_entries = tuple(
            entry
            for entry in current.manifest.entries
            if entry.schema_name == BLOB_SCHEMA_NAME
            and entry.record_id == record.content_sha256
            and entry.artifact_kind == "artifact_blob"
        )
        if len(blob_entries) != 1:
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        blob = blob_entries[0]
        raw = self._read_bytes(blob.relative_path, max_bytes=MAX_ARTIFACT_BLOB_BYTES)
        if len(raw) != blob.size_bytes or sha256_bytes(raw) != blob.sha256:
            raise ArtifactError(ArtifactErrorCode.HASH_MISMATCH)
        try:
            value = parse_json_text(raw.decode())
        except UnicodeError:
            raise ArtifactError(ArtifactErrorCode.POLICY_DENIED) from None
        decision = privacy_decision(
            self._config.environment,
            record.terminal_outcome,
            record.artifact_kind,
            debug=self._config.debug,
        )
        payload = self._sanitizer.sanitize(
            value,
            redact_business=decision is PrivacyDecision.REDACT,
        )
        if canonical_json_text(payload.to_json_value()).encode() != raw:
            raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
        return payload

    def _authorize_manifest_screenshots(
        self,
        manifest: ArtifactManifest,
        verified: tuple[tuple[ManifestEntry, StoredRecord | None], ...],
        *,
        require_pending: bool,
    ) -> tuple[TrustedScreenshotAttachment, ...]:
        previous_entries: set[ManifestEntry] = set()
        if manifest.previous_manifest_id is not None:
            previous = parse_artifact_manifest(
                self._read_bytes(f"manifests/{manifest.previous_manifest_id}.json")
            )
            previous_entries = set(previous.entries)
        new_entry_ids = {
            entry.record_id
            for entry in manifest.entries
            if entry not in previous_entries
        }
        screenshots = tuple(
            record
            for _, record in verified
            if isinstance(record, ArtifactRecord)
            and record.artifact_kind is ArtifactKind.SCREENSHOT
            and record.record_id in new_entry_ids
        )
        authorized: list[TrustedScreenshotAttachment] = []
        for record in screenshots:
            attachment = self._pending_screenshots.get(record.record_id)
            live_authorized = (
                attachment is not None
                and attachment._matches(record)  # noqa: SLF001
                and self._screenshot_source is not None
            )
            if live_authorized:
                source = self._screenshot_source
                if source is None:
                    raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
                source.validate_persisted(record)
            durable_authorized = self._has_screenshot_authorization(record)
            if require_pending and not (live_authorized or durable_authorized):
                raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
            if attachment is not None:
                authorized.append(attachment)
        return tuple(authorized)

    def _acknowledge_manifest_screenshots(
        self,
        attachments: tuple[TrustedScreenshotAttachment, ...],
    ) -> None:
        if not attachments:
            return
        if self._screenshot_source is None:
            raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
        try:
            for attachment in attachments:
                self._screenshot_source.acknowledge(attachment)
        except ArtifactError:
            raise
        except Exception:  # noqa: BLE001
            raise ArtifactError(ArtifactErrorCode.WRITE_INTERRUPTED) from None
        for record_id, pending in tuple(self._pending_screenshots.items()):
            if pending in attachments:
                del self._pending_screenshots[record_id]
        if not self._pending_screenshots:
            self._screenshot_source.close()
            self._screenshot_source = None

    def recover_unpublished_successor(self) -> bool:
        """Atomically adopt the sole fully verified direct manifest successor.

        Immutable records may be published before a crash prevents the mutable
        latest pointer from advancing. Only one direct successor is unambiguous;
        a fork fails closed and unrelated historical manifests are ignored.
        """
        with self._manifest_lock():
            latest = self.latest_manifest_id()
            directory = self._config.root / "manifests"
            try:
                paths = tuple(
                    sorted(
                        (
                            path
                            for path in directory.iterdir()
                            if path.suffix == ".json" and path.name != "latest.json"
                        ),
                        key=lambda path: path.name,
                    )
                )
            except FileNotFoundError:
                return False
            except OSError as error:
                raise self.normalize_os_error(error) from None
            candidates: list[ArtifactManifest] = []
            for path in paths:
                manifest_id = require_hash(path.stem)
                manifest = parse_artifact_manifest(
                    self._read_bytes(f"manifests/{path.name}")
                )
                if manifest.manifest_id != manifest_id:
                    raise ArtifactError(ArtifactErrorCode.IMMUTABLE_CONFLICT)
                if (
                    manifest.manifest_id != latest
                    and manifest.previous_manifest_id == latest
                ):
                    candidates.append(manifest)
            if len(candidates) > 1:
                raise ArtifactError(ArtifactErrorCode.IMMUTABLE_CONFLICT)
            if not candidates:
                return False
            candidate = candidates[0]
            verified = self._verify_manifest(candidate)
            attachments = self._authorize_manifest_screenshots(
                candidate,
                verified,
                require_pending=True,
            )
            self._publish_record(
                candidate,
                outcome=OutcomeClass.INCOMPLETE,
                verify_links=False,
            )
            pointer = canonical_record_bytes(
                cast(
                    "JsonValue",
                    {
                        "manifest_id": candidate.manifest_id,
                        "schema_version": SCHEMA_VERSION,
                    },
                )
            )
            self._replace_atomic(
                self._safe_target("manifests/latest.json"),
                pointer,
            )
            self._acknowledge_manifest_screenshots(attachments)
            return True

    def recover_unpublished_episode_bundle(  # noqa: C901, PLR0912, PLR0915
        self,
        *,
        run_id: str,
        episode_id: str,
    ) -> bool:
        """Adopt the sole complete unpublished bundle expected by a reservation.

        The final EpisodeRecord is the bundle commit marker. Every referenced
        event, artifact, and blob must be present and must account for every
        unpublished non-manifest file. An existing direct manifest successor is
        left for ``recover_unpublished_successor`` so recovery cannot fork it.
        """
        run_segment = _run_segment(run_id)
        episode_segment = _episode_segment(episode_id)
        with self._manifest_lock():
            snapshot = self.load_latest_verified_snapshot()
            if snapshot.run is None or snapshot.run.run_id != run_id:
                raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
            latest = snapshot.manifest.manifest_id
            manifest_root = self._config.root / "manifests"
            try:
                manifest_paths = tuple(
                    path
                    for path in manifest_root.glob("*.json")
                    if path.name != "latest.json"
                )
            except OSError as error:
                raise self.normalize_os_error(error) from None
            direct_successors = []
            for path in manifest_paths:
                candidate = parse_artifact_manifest(
                    self._read_bytes(f"manifests/{path.name}")
                )
                if (
                    candidate.manifest_id != latest
                    and candidate.previous_manifest_id == latest
                ):
                    direct_successors.append(candidate)
            if len(direct_successors) > 1:
                raise ArtifactError(ArtifactErrorCode.IMMUTABLE_CONFLICT)
            if direct_successors:
                return False

            visible_paths = {entry.relative_path for entry in snapshot.manifest.entries}
            extra_records: set[str] = set()
            extra_blobs: set[str] = set()
            try:
                for root_name in (
                    "episodes",
                    "tool-events",
                    "artifacts",
                    "checkpoints",
                ):
                    root = self._config.root / root_name
                    if root.exists():
                        extra_records.update(
                            path.relative_to(self._config.root).as_posix()
                            for path in root.rglob("*.json")
                            if path.relative_to(self._config.root).as_posix()
                            not in visible_paths
                        )
                blob_root = self._config.root / "blobs"
                if blob_root.exists():
                    extra_blobs.update(
                        path.relative_to(self._config.root).as_posix()
                        for path in blob_root.rglob("*.blob")
                        if path.relative_to(self._config.root).as_posix()
                        not in visible_paths
                    )
            except OSError as error:
                raise self.normalize_os_error(error) from None
            expected_episode_path = f"episodes/{run_segment}/{episode_segment}.json"
            if expected_episode_path not in extra_records:
                return False
            episode = parse_episode_record(self._read_bytes(expected_episode_path))
            if (
                episode.run_id != run_id
                or episode.episode_id != episode_id
                or episode.completed_at <= snapshot.manifest.created_at
            ):
                raise ArtifactError(ArtifactErrorCode.IMMUTABLE_CONFLICT)
            self._validate_policy(episode, outcome=episode.outcome)
            self._verify_episode_references(episode)

            event_records = tuple(
                parse_tool_event_record(
                    self._read_bytes(f"tool-events/{run_segment}/{record_id}.json")
                )
                for record_id in episode.tool_event_record_ids
            )
            artifact_records = tuple(
                parse_artifact_metadata_record(
                    self._read_bytes(f"artifacts/{run_segment}/{record_id}.json")
                )
                for record_id in episode.artifact_record_ids
            )
            expected_record_paths = {
                expected_episode_path,
                *(
                    f"tool-events/{run_segment}/{record.record_id}.json"
                    for record in event_records
                ),
                *(
                    f"artifacts/{run_segment}/{record.record_id}.json"
                    for record in artifact_records
                ),
            }
            expected_blob_paths = {
                f"blobs/{record.content_sha256[:2]}/{record.content_sha256}.blob"
                for record in artifact_records
            }
            if (
                extra_records != expected_record_paths
                or not extra_blobs.issubset(expected_blob_paths)
                or any(
                    path not in visible_paths and path not in extra_blobs
                    for path in expected_blob_paths
                )
            ):
                raise ArtifactError(ArtifactErrorCode.IMMUTABLE_CONFLICT)

            bundle_entries: list[ManifestEntry] = []
            for record in sorted(
                artifact_records,
                key=lambda item: (item.artifact_id, item.record_id),
            ):
                blob_path = (
                    f"blobs/{record.content_sha256[:2]}/{record.content_sha256}.blob"
                )
                blob = self._read_bytes(
                    blob_path,
                    max_bytes=MAX_ARTIFACT_BLOB_BYTES,
                )
                self._preflight_blob(record, blob)
                if blob_path not in visible_paths:
                    bundle_entries.append(
                        ManifestEntry(
                            artifact_kind=(
                                "screenshot_blob"
                                if record.artifact_kind is ArtifactKind.SCREENSHOT
                                else "artifact_blob"
                            ),
                            record_id=record.content_sha256,
                            relative_path=blob_path,
                            sha256=record.content_sha256,
                            size_bytes=len(blob),
                            schema_name=BLOB_SCHEMA_NAME,
                            schema_version=SCHEMA_VERSION,
                        )
                    )
            bundle_entries.extend(
                self._publish_record(
                    record,
                    outcome=episode.outcome,
                    verify_links=False,
                )
                for record in event_records
            )
            bundle_entries.extend(
                self._publish_record(
                    record,
                    outcome=episode.outcome,
                    verify_links=False,
                )
                for record in artifact_records
            )
            bundle_entries.append(
                self._publish_record(
                    episode,
                    outcome=episode.outcome,
                    verify_links=True,
                )
            )
            previous_entry = self._publish_record(
                snapshot.manifest,
                outcome=OutcomeClass.INCOMPLETE,
                verify_links=False,
            )
            manifest = ArtifactManifest.create(
                environment=snapshot.manifest.environment,
                run_record_id=snapshot.manifest.run_record_id,
                configuration_hash=snapshot.manifest.configuration_hash,
                previous_manifest_id=snapshot.manifest.manifest_id,
                entries=(
                    *snapshot.manifest.entries,
                    previous_entry,
                    *bundle_entries,
                ),
                created_at=episode.completed_at + timedelta(microseconds=1),
            )
            verified = self._verify_manifest(manifest)
            attachments = self._authorize_manifest_screenshots(
                manifest,
                verified,
                require_pending=True,
            )
            self._publish_record(
                manifest,
                outcome=OutcomeClass.INCOMPLETE,
                verify_links=False,
            )
            pointer = canonical_record_bytes(
                cast(
                    "JsonValue",
                    {
                        "manifest_id": manifest.manifest_id,
                        "schema_version": SCHEMA_VERSION,
                    },
                )
            )
            self._replace_atomic(
                self._safe_target("manifests/latest.json"),
                pointer,
            )
            self._acknowledge_manifest_screenshots(attachments)
            return True

    def recover_unpublished_checkpoint(self) -> bool:
        """Adopt the sole canonical next checkpoint record after a crash.

        A checkpoint is replayable metadata, unlike an unpublished episode
        bundle. Adoption is allowed only when it is the only unpublished
        record, has no orphan blobs, and is the exact next checkpoint in the
        currently verified run. Runner-specific state is validated by the
        caller immediately after adoption.
        """
        with self._manifest_lock():
            snapshot = self.load_latest_verified_snapshot()
            visible_paths = {entry.relative_path for entry in snapshot.manifest.entries}
            extra_records: list[Path] = []
            try:
                for root_name in (
                    "episodes",
                    "tool-events",
                    "artifacts",
                    "checkpoints",
                ):
                    root = self._config.root / root_name
                    if root.exists():
                        extra_records.extend(
                            path
                            for path in root.rglob("*.json")
                            if path.relative_to(self._config.root).as_posix()
                            not in visible_paths
                        )
                blob_root = self._config.root / "blobs"
                extra_blobs = (
                    tuple(
                        path
                        for path in blob_root.rglob("*.blob")
                        if path.relative_to(self._config.root).as_posix()
                        not in visible_paths
                    )
                    if blob_root.exists()
                    else ()
                )
            except OSError as error:
                raise self.normalize_os_error(error) from None
            if not extra_records and not extra_blobs:
                return False
            if (
                extra_blobs
                or len(extra_records) != 1
                or extra_records[0].relative_to(self._config.root).parts[0]
                != "checkpoints"
            ):
                return False
            relative = extra_records[0].relative_to(self._config.root).as_posix()
            checkpoint = parse_checkpoint_record(self._read_bytes(relative))
            latest_checkpoint = (
                None if not snapshot.checkpoints else snapshot.checkpoints[-1]
            )
            expected_sequence = (
                1 if latest_checkpoint is None else latest_checkpoint.sequence + 1
            )
            expected_previous = (
                None if latest_checkpoint is None else latest_checkpoint.record_id
            )
            if (
                snapshot.run is None
                or checkpoint.run_id != snapshot.run.run_id
                or checkpoint.sequence != expected_sequence
                or checkpoint.previous_checkpoint_id != expected_previous
                or checkpoint.created_at < snapshot.manifest.created_at
            ):
                raise ArtifactError(ArtifactErrorCode.IMMUTABLE_CONFLICT)
            self._verify_checkpoint(checkpoint)
            checkpoint_entry = self._publish_record(
                checkpoint,
                outcome=OutcomeClass.INCOMPLETE,
                verify_links=True,
            )
            previous_entry = self._publish_record(
                snapshot.manifest,
                outcome=OutcomeClass.INCOMPLETE,
                verify_links=False,
            )
            manifest = ArtifactManifest.create(
                environment=snapshot.manifest.environment,
                run_record_id=snapshot.manifest.run_record_id,
                configuration_hash=snapshot.manifest.configuration_hash,
                previous_manifest_id=snapshot.manifest.manifest_id,
                entries=(
                    *snapshot.manifest.entries,
                    previous_entry,
                    checkpoint_entry,
                ),
                created_at=max(
                    checkpoint.created_at,
                    snapshot.manifest.created_at + timedelta(microseconds=1),
                ),
            )
            self._verify_manifest(manifest)
            self._publish_record(
                manifest,
                outcome=OutcomeClass.INCOMPLETE,
                verify_links=False,
            )
            pointer = canonical_record_bytes(
                cast(
                    "JsonValue",
                    {
                        "manifest_id": manifest.manifest_id,
                        "schema_version": SCHEMA_VERSION,
                    },
                )
            )
            self._replace_atomic(
                self._safe_target("manifests/latest.json"),
                pointer,
            )
            return True

    def assert_no_unpublished_records(self) -> None:  # noqa: C901, PLR0912
        """Fail closed when immutable records exist outside the latest manifest.

        Episode records are the final bundle marker. Their complete reference
        graph is verified before failing so a partial, foreign, or forked bundle
        can never be mistaken for a resumable absence and executed again.
        """
        snapshot = self.load_latest_verified_snapshot()
        visible_paths = {entry.relative_path for entry in snapshot.manifest.entries}
        record_roots = ("episodes", "tool-events", "artifacts", "checkpoints")
        extra_record_paths: list[Path] = []
        try:
            for root_name in record_roots:
                root = self._config.root / root_name
                if root.exists():
                    extra_record_paths.extend(
                        path
                        for path in root.rglob("*.json")
                        if path.relative_to(self._config.root).as_posix()
                        not in visible_paths
                    )
            blob_root = self._config.root / "blobs"
            extra_blob_paths = (
                tuple(
                    path
                    for path in blob_root.rglob("*.blob")
                    if path.relative_to(self._config.root).as_posix()
                    not in visible_paths
                )
                if blob_root.exists()
                else ()
            )
        except OSError as error:
            raise self.normalize_os_error(error) from None
        if not extra_record_paths and not extra_blob_paths:
            return

        orphan_artifacts: dict[str, ArtifactRecord] = {}
        orphan_episodes: list[EpisodeRecord] = []
        for path in sorted(extra_record_paths):
            relative = path.relative_to(self._config.root).as_posix()
            root_name = PurePosixPath(relative).parts[0]
            raw = self._read_bytes(relative)
            if root_name == "episodes":
                episode = parse_episode_record(raw)
                self._validate_policy(episode, outcome=episode.outcome)
                self._verify_episode_references(episode)
                orphan_episodes.append(episode)
            elif root_name == "tool-events":
                parse_tool_event_record(raw)
            elif root_name == "artifacts":
                artifact = parse_artifact_metadata_record(raw)
                orphan_artifacts[artifact.record_id] = artifact
            elif root_name == "checkpoints":
                checkpoint = parse_checkpoint_record(raw)
                self._verify_checkpoint(checkpoint)
            else:  # pragma: no cover - roots above are closed
                raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)

        for episode in orphan_episodes:
            for record_id in episode.artifact_record_ids:
                referenced_artifact = orphan_artifacts.get(record_id)
                if referenced_artifact is None:
                    referenced_artifact = parse_artifact_metadata_record(
                        self._read_bytes(
                            f"artifacts/{_run_segment(episode.run_id)}/{record_id}.json"
                        )
                    )
                blob_path = (
                    f"blobs/{referenced_artifact.content_sha256[:2]}/"
                    f"{referenced_artifact.content_sha256}.blob"
                )
                blob = self._read_bytes(
                    blob_path,
                    max_bytes=MAX_ARTIFACT_BLOB_BYTES,
                )
                self._preflight_blob(referenced_artifact, blob)

        for path in extra_blob_paths:
            relative = path.relative_to(self._config.root).as_posix()
            digest = require_hash(path.stem)
            raw = self._read_bytes(relative, max_bytes=MAX_ARTIFACT_BLOB_BYTES)
            if sha256_bytes(raw) != digest:
                raise ArtifactError(ArtifactErrorCode.HASH_MISMATCH)
        raise ArtifactError(ArtifactErrorCode.IMMUTABLE_CONFLICT)

    def write_manifest(
        self, manifest: ArtifactManifest, *, outcome: OutcomeClass
    ) -> ManifestEntry:
        """CAS-append one verified manifest and atomically advance latest."""
        if not isinstance(manifest, ArtifactManifest):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        with self._manifest_lock():
            latest = self.latest_manifest_id()
            if latest not in {manifest.previous_manifest_id, manifest.manifest_id}:
                raise ArtifactError(ArtifactErrorCode.IMMUTABLE_CONFLICT)
            retry_after_pointer = latest == manifest.manifest_id
            if retry_after_pointer:
                stored = parse_artifact_manifest(
                    self._read_bytes(f"manifests/{manifest.manifest_id}.json")
                )
                if stored.canonical_bytes() != manifest.canonical_bytes():
                    raise ArtifactError(ArtifactErrorCode.IMMUTABLE_CONFLICT)
            verified = self._verify_manifest(manifest)
            attachments = (
                tuple(
                    attachment
                    for record_id, attachment in self._pending_screenshots.items()
                    if any(
                        isinstance(record, ArtifactRecord)
                        and record.record_id == record_id
                        for _, record in verified
                    )
                )
                if retry_after_pointer
                else self._authorize_manifest_screenshots(
                    manifest,
                    verified,
                    require_pending=True,
                )
            )
            entry = self._publish_record(
                manifest,
                outcome=outcome,
                verify_links=False,
            )
            if not retry_after_pointer:
                pointer = canonical_record_bytes(
                    cast(
                        "JsonValue",
                        {
                            "manifest_id": manifest.manifest_id,
                            "schema_version": SCHEMA_VERSION,
                        },
                    )
                )
                self._replace_atomic(
                    self._safe_target("manifests/latest.json"),
                    pointer,
                )
            self._acknowledge_manifest_screenshots(attachments)
            return entry


__all__ = [
    "ArtifactOutputConfig",
    "ArtifactStore",
    "FaultPoint",
    "StorageFaultInjector",
    "VerifiedArtifactSnapshot",
    "default_output_root",
]
