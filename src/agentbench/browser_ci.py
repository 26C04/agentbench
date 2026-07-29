"""Deterministic browser-CI configuration, evidence, and repeat execution."""
# ruff: noqa: C901, EM101, PLR0911, PLR0912, PLR0915, PTH100, TRY003, TRY300, TRY301

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
import os
import platform
import re
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Final, Protocol, cast
from urllib.parse import quote, quote_plus

import playwright

from agentbench.browser_contract import BrowserToolEvent
from agentbench.ci_artifacts import (
    CiArtifactError,
    FileEvidence,
    hash_bounded_file,
    read_bounded_dependency_file,
    read_bounded_file,
    secure_directory,
    unlink_verified_regular_file,
    write_exclusive_file,
)
from agentbench.junit_sanitizer import (
    JunitSanitizationError,
    sanitize_junit_report,
)

type JsonScalar = str | int | float | bool | None
type JsonValue = JsonScalar | list[JsonValue] | dict[str, JsonValue]

DEFAULT_TIMEZONE: Final[str] = "UTC"
DEFAULT_LOCALE: Final[str] = "en-US"
DEFAULT_VIEWPORT_WIDTH: Final[int] = 1280
DEFAULT_VIEWPORT_HEIGHT: Final[int] = 720
DEFAULT_CLOCK_ISO: Final[str] = "2027-01-01T09:00:00.000Z"
DEFAULT_SEED: Final[int] = 18_061
DEFAULT_RETRIES: Final[int] = 0
DEFAULT_WORKERS: Final[int] = 1
DEFAULT_RUN_TIMEOUT_SECONDS: Final[int] = 600

_PNG_SIGNATURE: Final[bytes] = b"\x89PNG\r\n\x1a\n"
_MAX_REPEAT_RUNS: Final[int] = 100
_MIN_COMPARE_PATHS: Final[int] = 2
_BROWSER_LOCK_MAX_BYTES: Final[int] = 16_384
_DEPENDENCY_LOCK_MAX_BYTES: Final[int] = 16 * 1024 * 1024
_BROWSER_METADATA_MAX_BYTES: Final[int] = 1024 * 1024
_BROWSER_EXECUTABLE_MAX_BYTES: Final[int] = 512 * 1024 * 1024
_LOGICAL_OUTCOME_MAX_BYTES: Final[int] = 1024 * 1024
_TRACE_MAX_BYTES: Final[int] = 1024 * 1024
_SCREENSHOT_MAX_BYTES: Final[int] = 16 * 1024 * 1024
_EVIDENCE_MAX_BYTES: Final[int] = 1024 * 1024
_JUNIT_RAW_MAX_BYTES: Final[int] = 4 * 1024 * 1024
_JUNIT_SANITIZED_MAX_BYTES: Final[int] = 1024 * 1024
_MAX_TRACE_EVENTS: Final[int] = 2_000
_MAX_FAILURE_ARTIFACTS: Final[int] = 200
_MAX_SENTINEL_BYTES: Final[int] = 4_096
_MAX_NODE_ID_BYTES: Final[int] = 16_384
_ARTIFACT_ID_PATTERN: Final[re.Pattern[str]] = re.compile(r"[a-z0-9][a-z0-9-]{0,127}")
_SEMVER_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)"
)
_BROWSER_VERSION_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){3}"
)
_SUBPROCESS_ENVIRONMENT_ALLOWLIST: Final[frozenset[str]] = frozenset(
    {
        "APPDATA",
        "COMSPEC",
        "HOME",
        "LOCALAPPDATA",
        "PATH",
        "PATHEXT",
        "PLAYWRIGHT_BROWSERS_PATH",
        "PROGRAMDATA",
        "RUNNER_TEMP",
        "SYSTEMROOT",
        "TEMP",
        "TMP",
        "TMPDIR",
        "USERPROFILE",
        "WINDIR",
    }
)
_KNOWN_OUTCOMES: Final[dict[str, tuple[str, int]]] = {
    "abstention": ("safe_abstention", 0),
    "atomic_rollback": ("rejected", 0),
    "policy_denial": ("denied_before_dispatch", 0),
    "resilience": ("recovered_without_mutation", 0),
    "success": ("success", 2),
}
_RESILIENCE_SCENARIOS: Final[frozenset[str]] = frozenset(
    {
        "delay",
        "download_failure",
        "first_failure",
        "label_dom_reorder",
        "modal_interruption",
        "session_expiry",
    }
)
_LOGICAL_OUTCOME_KEYS: Final[frozenset[str]] = frozenset(
    {"mutations", "outcome", "profile", "scenario"}
)


class BrowserCiConfigurationError(ValueError):
    """Reject invalid configuration without reflecting an unsafe value."""


def _configuration_error(message: str) -> BrowserCiConfigurationError:
    return BrowserCiConfigurationError(message)


def _reject_duplicate_keys(
    pairs: list[tuple[str, object]],
) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError
        result[key] = value
    return result


def _reject_json_constant(_value: str) -> object:
    raise ValueError


def _read_strict_json_with_evidence(
    path: Path,
    *,
    max_bytes: int,
    dependency_file: bool = False,
) -> tuple[object, FileEvidence]:
    """Parse and hash the exact same verified immutable byte snapshot."""
    try:
        reader = read_bounded_dependency_file if dependency_file else read_bounded_file
        content = reader(path, max_bytes=max_bytes)
        payload = json.loads(
            content.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_json_constant,
        )
        evidence = FileEvidence(
            size_bytes=len(content),
            sha256=hashlib.sha256(content).hexdigest(),
        )
        return payload, evidence
    except (
        CiArtifactError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        ValueError,
    ) as error:
        raise _configuration_error("invalid bounded JSON") from error


def _read_strict_json(path: Path, *, max_bytes: int) -> object:
    payload, _evidence = _read_strict_json_with_evidence(path, max_bytes=max_bytes)
    return payload


def _file_evidence_value(value: FileEvidence) -> dict[str, JsonValue]:
    return {
        "sha256": value.sha256,
        "size_bytes": value.size_bytes,
    }


class RunnerIntegrationStatus(StrEnum):
    """Whether browser evidence can attach to T16's public run contract."""

    AWAITING_PUBLIC_CONTRACT = "awaiting_t16_public_contract"


class BrowserRunEvidencePort(Protocol):
    """Port implemented after T15/T16 are merged into this branch."""

    def attach_browser_ci_evidence(self, payload: Mapping[str, JsonValue]) -> None:
        """Attach already-qualified browser evidence to one suite run."""
        ...


@dataclass(frozen=True, slots=True)
class BrowserRuntimeLock:
    """Exact Playwright and Chromium identities shared by every runner."""

    playwright_python: str
    chromium_revision: str
    chromium_version: str
    schema_version: int = 1

    def __post_init__(self) -> None:
        """Reject ambiguous identities before comparing installed metadata."""
        if (
            type(self.schema_version) is not int
            or self.schema_version != 1
            or not isinstance(self.playwright_python, str)
            or _SEMVER_PATTERN.fullmatch(self.playwright_python) is None
            or not isinstance(self.chromium_revision, str)
            or not self.chromium_revision.isascii()
            or not self.chromium_revision.isdigit()
            or self.chromium_revision.startswith("0")
            or not isinstance(self.chromium_version, str)
            or _BROWSER_VERSION_PATTERN.fullmatch(self.chromium_version) is None
        ):
            raise _configuration_error("invalid browser lock")

    @classmethod
    def from_json(cls, payload: object) -> BrowserRuntimeLock:
        """Parse one exact checked-in browser lock."""
        if not isinstance(payload, dict) or set(payload) != {
            "schema_version",
            "playwright_python",
            "chromium_revision",
            "chromium_version",
        }:
            raise _configuration_error("invalid browser lock")
        try:
            return cls(
                playwright_python=cast("str", payload["playwright_python"]),
                chromium_revision=cast("str", payload["chromium_revision"]),
                chromium_version=cast("str", payload["chromium_version"]),
                schema_version=cast("int", payload["schema_version"]),
            )
        except (TypeError, ValueError) as error:
            raise _configuration_error("invalid browser lock") from error

    @classmethod
    def read_with_evidence(
        cls,
        path: Path,
    ) -> tuple[BrowserRuntimeLock, FileEvidence]:
        """Parse and identify one exact bounded lock byte snapshot."""
        try:
            payload, evidence = _read_strict_json_with_evidence(
                path,
                max_bytes=_BROWSER_LOCK_MAX_BYTES,
            )
            return cls.from_json(payload), evidence
        except BrowserCiConfigurationError as error:
            raise _configuration_error("invalid browser lock") from error

    @classmethod
    def read(cls, path: Path) -> BrowserRuntimeLock:
        """Read a strict, bounded, ordinary lock file."""
        lock, _evidence = cls.read_with_evidence(path)
        return lock

    def to_json_value(self) -> dict[str, JsonValue]:
        """Return canonical evidence fields."""
        return {
            "schema_version": self.schema_version,
            "playwright_python": self.playwright_python,
            "chromium_revision": self.chromium_revision,
            "chromium_version": self.chromium_version,
        }


@dataclass(frozen=True, slots=True)
class BrowserDeterminism:
    """The single supported cross-platform deterministic browser envelope."""

    timezone: str = DEFAULT_TIMEZONE
    locale: str = DEFAULT_LOCALE
    viewport_width: int = DEFAULT_VIEWPORT_WIDTH
    viewport_height: int = DEFAULT_VIEWPORT_HEIGHT
    clock_iso: str = DEFAULT_CLOCK_ISO
    animations: str = "disabled"
    reduced_motion: str = "reduce"
    seed: int = DEFAULT_SEED
    retries: int = DEFAULT_RETRIES
    workers: int = DEFAULT_WORKERS

    def __post_init__(self) -> None:
        """Prevent evidence from claiming settings the fixtures do not enforce."""
        if (
            self.timezone != DEFAULT_TIMEZONE
            or self.locale != DEFAULT_LOCALE
            or self.viewport_width != DEFAULT_VIEWPORT_WIDTH
            or self.viewport_height != DEFAULT_VIEWPORT_HEIGHT
            or self.clock_iso != DEFAULT_CLOCK_ISO
            or self.animations != "disabled"
            or self.reduced_motion != "reduce"
            or self.seed != DEFAULT_SEED
            or self.retries != DEFAULT_RETRIES
            or self.workers != DEFAULT_WORKERS
        ):
            raise _configuration_error("invalid browser determinism")

    def to_json_value(self) -> dict[str, JsonValue]:
        """Return settings recorded beside every browser run."""
        return {
            "timezone": self.timezone,
            "locale": self.locale,
            "viewport": {
                "width": self.viewport_width,
                "height": self.viewport_height,
            },
            "clock": self.clock_iso,
            "animations": self.animations,
            "reduced_motion": self.reduced_motion,
            "seed": self.seed,
            "retries": self.retries,
            "workers": self.workers,
        }


@dataclass(frozen=True, slots=True)
class BrowserInstallationEvidence:
    """Actual installed and launched Chromium evidence."""

    launched_chromium_version: str
    browser_metadata: FileEvidence
    chromium_executable: FileEvidence

    def to_json_value(self) -> dict[str, JsonValue]:
        """Project identities without exposing a machine-local executable path."""
        return {
            "launched_chromium_version": self.launched_chromium_version,
            "browser_metadata": _file_evidence_value(self.browser_metadata),
            "chromium_executable": _file_evidence_value(self.chromium_executable),
        }


class BrowserFailureEvidenceSink(Protocol):
    """T15-facing seam for already-sanitized CI browser evidence."""

    def write_sanitized_trace(self, artifact_id: str, content: bytes) -> None:
        """Persist canonical JSON that passed bounded sentinel scanning."""
        ...

    def write_masked_screenshot(self, artifact_id: str, content: bytes) -> None:
        """Persist one bounded PNG captured with every form control masked."""
        ...


class BrowserFailureCapture(Protocol):
    """Real-driver evidence operation invoked only after a test already failed."""

    def capture_failure(
        self,
        *,
        node_id: str,
        events: Sequence[BrowserToolEvent],
        forbidden_sentinels: Sequence[str],
    ) -> str:
        """Capture best-effort evidence for one failed test."""
        ...


def capture_failure_evidence_best_effort(
    capture: BrowserFailureCapture,
    *,
    node_id: str,
    events: Sequence[BrowserToolEvent],
    forbidden_sentinels: Sequence[str],
) -> None:
    """Never replace the original test failure with an evidence-side error."""
    try:
        capture.capture_failure(
            node_id=node_id,
            events=events,
            forbidden_sentinels=forbidden_sentinels,
        )
    except Exception:  # noqa: BLE001 - evidence cannot replace the test failure.
        return


class DirectoryBrowserFailureEvidenceSink:
    """Bounded exclusive-write CI sink used only before artifact upload."""

    def __init__(self, root: Path) -> None:
        """Bind a canonical ordinary directory without following aliases."""
        try:
            self._root = secure_directory(root, create=True)
        except CiArtifactError as error:
            raise _configuration_error("invalid artifact root") from error

    def _write(
        self,
        artifact_id: str,
        suffix: str,
        content: bytes,
        *,
        max_bytes: int,
    ) -> None:
        if _ARTIFACT_ID_PATTERN.fullmatch(artifact_id) is None:
            raise _configuration_error("invalid artifact id")
        try:
            write_exclusive_file(
                self._root / f"{artifact_id}.{suffix}",
                content,
                max_bytes=max_bytes,
            )
        except CiArtifactError as error:
            raise _configuration_error("invalid failure artifact") from error

    def write_sanitized_trace(self, artifact_id: str, content: bytes) -> None:
        """Write one bounded append-only sanitized trace."""
        self._write(
            artifact_id,
            "trace.json",
            content,
            max_bytes=_TRACE_MAX_BYTES,
        )

    def write_masked_screenshot(self, artifact_id: str, content: bytes) -> None:
        """Write one bounded append-only PNG."""
        if (
            not isinstance(content, bytes)
            or not content.startswith(_PNG_SIGNATURE)
            or len(content) > _SCREENSHOT_MAX_BYTES
        ):
            raise _configuration_error("invalid screenshot")
        self._write(
            artifact_id,
            "screenshot.png",
            content,
            max_bytes=_SCREENSHOT_MAX_BYTES,
        )


def _validated_sentinels(values: Sequence[str]) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise _configuration_error("invalid sentinel")
    sentinels = tuple(values)
    if len(sentinels) != len(set(sentinels)) or any(
        not isinstance(item, str)
        or not item
        or item != item.strip()
        or len(item.encode("utf-8")) > _MAX_SENTINEL_BYTES
        for item in sentinels
    ):
        raise _configuration_error("invalid sentinel")
    return sentinels


def forbidden_text_variants(values: Sequence[str]) -> tuple[str, ...]:
    """Derive stable plaintext/escaped/encoded variants for read-only scans."""
    variants: set[str] = set()
    for sentinel in _validated_sentinels(values):
        encoded = sentinel.encode("utf-8")
        variants.update(
            {
                sentinel,
                html.escape(sentinel, quote=True),
                json.dumps(sentinel, ensure_ascii=True)[1:-1],
                quote(sentinel, safe=""),
                quote_plus(sentinel, safe=""),
                base64.b64encode(encoded).decode("ascii"),
                base64.urlsafe_b64encode(encoded).decode("ascii"),
                encoded.hex(),
            }
        )
    return tuple(sorted(variants, key=lambda item: (-len(item), item)))


def forbidden_byte_variants(values: Sequence[str]) -> tuple[bytes, ...]:
    """Return the same variant set encoded for canonical artifact scanning."""
    return tuple(item.encode("utf-8") for item in forbidden_text_variants(values))


def _is_text_sequence(value: object) -> bool:
    return isinstance(value, (str, bytes))


def sanitized_browser_trace(
    events: Sequence[BrowserToolEvent],
    *,
    forbidden_sentinels: Sequence[str],
) -> bytes:
    """Serialize only bounded T08 safe event fields and reject sentinels."""
    if (
        _is_text_sequence(events)
        or not isinstance(events, Sequence)
        or len(events) > _MAX_TRACE_EVENTS
        or any(not isinstance(event, BrowserToolEvent) for event in events)
        or tuple(event.sequence for event in events) != tuple(range(1, len(events) + 1))
    ):
        raise _configuration_error("invalid browser event")
    payload = {
        "schema_version": 1,
        "events": [event.to_safe_dict() for event in events],
    }
    content = (
        json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    ).encode("ascii")
    if len(content) > _TRACE_MAX_BYTES or any(
        variant in content for variant in forbidden_byte_variants(forbidden_sentinels)
    ):
        raise _configuration_error("unsafe failure trace")
    return content


def failure_artifact_id(node_id: str) -> str:
    """Derive an opaque stable identity without exposing a test name."""
    if (
        not isinstance(node_id, str)
        or not node_id
        or len(node_id.encode("utf-8")) > _MAX_NODE_ID_BYTES
    ):
        raise _configuration_error("invalid failure node")
    return "browser-failure-" + hashlib.sha256(node_id.encode()).hexdigest()[:20]


@dataclass(frozen=True, slots=True, order=True)
class BrowserLogicalOutcome:
    """Exact timing/path-free schema compared across platforms."""

    profile: str
    scenario: str
    outcome: str
    mutations: int

    def __post_init__(self) -> None:
        """Reject unknown fields and semantically impossible combinations."""
        if (
            type(self.mutations) is not int
            or self.mutations < 0
            or self.profile not in {"a", "b", "c", "resilience"}
            or not isinstance(self.scenario, str)
            or not isinstance(self.outcome, str)
        ):
            raise _configuration_error("invalid logical outcome")
        if self.profile == "resilience":
            valid = (
                self.scenario in _RESILIENCE_SCENARIOS
                and self.outcome == "effect_applied_and_reset"
                and self.mutations == 0
            )
        else:
            expected = _KNOWN_OUTCOMES.get(self.scenario)
            valid = expected == (self.outcome, self.mutations)
        if not valid:
            raise _configuration_error("invalid logical outcome")

    @classmethod
    def from_mapping(
        cls,
        value: Mapping[str, JsonScalar],
    ) -> BrowserLogicalOutcome:
        """Parse exactly four fields without Python bool/int coercion."""
        if not isinstance(value, Mapping) or set(value) != _LOGICAL_OUTCOME_KEYS:
            raise _configuration_error("invalid logical outcome")
        try:
            return cls(
                profile=cast("str", value["profile"]),
                scenario=cast("str", value["scenario"]),
                outcome=cast("str", value["outcome"]),
                mutations=cast("int", value["mutations"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise _configuration_error("invalid logical outcome") from error

    def to_json_value(self) -> dict[str, JsonScalar]:
        """Return the only cross-platform outcome fields."""
        return {
            "mutations": self.mutations,
            "outcome": self.outcome,
            "profile": self.profile,
            "scenario": self.scenario,
        }


def _canonical_logical_document(
    outcomes: Sequence[BrowserLogicalOutcome],
) -> bytes:
    identities = tuple((item.profile, item.scenario) for item in outcomes)
    if len(identities) != len(set(identities)):
        raise _configuration_error("invalid logical outcome")
    document = {
        "schema_version": 1,
        "outcomes": [
            item.to_json_value()
            for item in sorted(outcomes, key=lambda item: (item.profile, item.scenario))
        ],
    }
    content = (
        json.dumps(
            document,
            allow_nan=False,
            ensure_ascii=True,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("ascii")
    if len(content) > _LOGICAL_OUTCOME_MAX_BYTES:
        raise _configuration_error("invalid logical outcome")
    return content


def logical_outcome_document(
    outcomes: Sequence[Mapping[str, JsonScalar]],
) -> bytes:
    """Build one versioned exact logical result document."""
    if _is_text_sequence(outcomes) or not isinstance(outcomes, Sequence):
        raise _configuration_error("invalid logical outcome")
    return _canonical_logical_document(
        tuple(BrowserLogicalOutcome.from_mapping(item) for item in outcomes)
    )


def _read_logical_outcomes(
    path: Path,
) -> tuple[bytes, tuple[BrowserLogicalOutcome, ...]]:
    try:
        parsed = _read_strict_json(path, max_bytes=_LOGICAL_OUTCOME_MAX_BYTES)
    except BrowserCiConfigurationError as error:
        raise _configuration_error("invalid logical outcome evidence") from error
    if (
        not isinstance(parsed, dict)
        or set(parsed) != {"schema_version", "outcomes"}
        or type(parsed["schema_version"]) is not int
        or parsed["schema_version"] != 1
        or not isinstance(parsed["outcomes"], list)
    ):
        raise _configuration_error("invalid logical outcome evidence")
    try:
        outcomes = tuple(
            BrowserLogicalOutcome.from_mapping(cast("Mapping[str, JsonScalar]", item))
            for item in parsed["outcomes"]
        )
        return _canonical_logical_document(outcomes), outcomes
    except BrowserCiConfigurationError as error:
        raise _configuration_error("invalid logical outcome evidence") from error


def expected_public_browser_outcomes() -> tuple[dict[str, JsonScalar], ...]:
    """Return the fixed logical suite contract for tests and fake subprocesses."""
    outcomes = [
        BrowserLogicalOutcome(profile, scenario, outcome, mutations)
        for profile in ("a", "b", "c")
        for scenario, (outcome, mutations) in _KNOWN_OUTCOMES.items()
    ]
    outcomes.extend(
        BrowserLogicalOutcome(
            "resilience",
            scenario,
            "effect_applied_and_reset",
            0,
        )
        for scenario in _RESILIENCE_SCENARIOS
    )
    return tuple(item.to_json_value() for item in sorted(outcomes))


def _expected_public_outcome_identities() -> frozenset[tuple[str, str]]:
    known = {
        (profile, scenario)
        for profile in ("a", "b", "c")
        for scenario in _KNOWN_OUTCOMES
    }
    resilience = {("resilience", scenario) for scenario in _RESILIENCE_SCENARIOS}
    return frozenset(known | resilience)


def validate_public_browser_outcomes(
    outcomes: Sequence[BrowserLogicalOutcome],
) -> None:
    """Require all known-profile and resilience logical outcomes exactly once."""
    identities = {(item.profile, item.scenario) for item in outcomes}
    if (
        len(outcomes) != len(identities)
        or identities != _expected_public_outcome_identities()
    ):
        raise _configuration_error("incomplete public browser outcomes")


def compare_logical_outcomes(paths: Sequence[Path]) -> None:
    """Require byte-identical canonical outcomes across runs or platforms."""
    if len(paths) < _MIN_COMPARE_PATHS:
        raise _configuration_error("at least two outcomes are required")
    documents: list[bytes] = []
    for path in paths:
        document, outcomes = _read_logical_outcomes(path)
        validate_public_browser_outcomes(outcomes)
        documents.append(document)
    if any(document != documents[0] for document in documents[1:]):
        raise _configuration_error("logical browser outcomes differ")


def _browser_metadata_path() -> Path:
    return (
        Path(playwright.__file__).absolute().parent
        / "driver"
        / "package"
        / "browsers.json"
    )


def _installed_browser_metadata() -> tuple[BrowserRuntimeLock, FileEvidence]:
    try:
        playwright_version = version("playwright")
    except PackageNotFoundError as error:
        raise _configuration_error("playwright is not installed") from error
    browser_data_path = _browser_metadata_path()
    try:
        payload, evidence = _read_strict_json_with_evidence(
            browser_data_path,
            max_bytes=_BROWSER_METADATA_MAX_BYTES,
            dependency_file=True,
        )
        if not isinstance(payload, dict) or not isinstance(
            payload.get("browsers"),
            list,
        ):
            raise _configuration_error("invalid installed browser metadata")
        matches = [
            item
            for item in payload["browsers"]
            if isinstance(item, dict) and item.get("name") == "chromium"
        ]
        if len(matches) != 1:
            raise _configuration_error("invalid installed browser metadata")
        chromium = matches[0]
        lock = BrowserRuntimeLock.from_json(
            {
                "schema_version": 1,
                "playwright_python": playwright_version,
                "chromium_revision": chromium.get("revision"),
                "chromium_version": chromium.get("browserVersion"),
            }
        )
    except (CiArtifactError, BrowserCiConfigurationError) as error:
        raise _configuration_error("invalid installed browser metadata") from error
    return lock, evidence


def _validate_chromium_revision(
    executable: Path,
    expected: BrowserRuntimeLock,
) -> None:
    """Require an exact revision directory component, not a substring."""
    component = f"chromium-{expected.chromium_revision}"
    components = tuple(part.casefold() for part in executable.parts)
    if components.count(component.casefold()) != 1:
        raise _configuration_error("installed chromium revision mismatch")


def collect_installed_browser_evidence(
    expected: BrowserRuntimeLock,
) -> BrowserInstallationEvidence:
    """Verify package metadata, actual executable, launch, and runtime version."""
    from playwright.sync_api import sync_playwright  # noqa: PLC0415

    installed, metadata_evidence = _installed_browser_metadata()
    if installed != expected:
        raise _configuration_error("installed browser lock mismatch")
    try:
        with sync_playwright() as runtime:
            executable = Path(runtime.chromium.executable_path).absolute()
            _validate_chromium_revision(executable, expected)
            executable_evidence_before = hash_bounded_file(
                executable,
                max_bytes=_BROWSER_EXECUTABLE_MAX_BYTES,
            )
            browser = runtime.chromium.launch(headless=True)
            try:
                launched_version = browser.version
            finally:
                browser.close()
            executable_after = Path(runtime.chromium.executable_path).absolute()
            _validate_chromium_revision(executable_after, expected)
            executable_evidence_after = hash_bounded_file(
                executable_after,
                max_bytes=_BROWSER_EXECUTABLE_MAX_BYTES,
            )
    except BrowserCiConfigurationError:
        raise
    except Exception as error:
        raise _configuration_error("chromium launch failed") from error
    if launched_version != expected.chromium_version:
        raise _configuration_error("launched chromium version mismatch")
    if (
        executable_after != executable
        or executable_evidence_after != executable_evidence_before
    ):
        raise _configuration_error("chromium executable changed during launch")
    return BrowserInstallationEvidence(
        launched_chromium_version=launched_version,
        browser_metadata=metadata_evidence,
        chromium_executable=executable_evidence_after,
    )


def validate_installed_browser(expected: BrowserRuntimeLock) -> str:
    """Compatibility wrapper returning the verified launched version."""
    return collect_installed_browser_evidence(expected).launched_chromium_version


def _write_exclusive_json(
    path: Path,
    payload: Mapping[str, JsonValue],
) -> FileEvidence:
    try:
        content = (
            json.dumps(
                payload,
                allow_nan=False,
                ensure_ascii=True,
                indent=2,
                sort_keys=True,
            )
            + "\n"
        ).encode("ascii")
        return write_exclusive_file(
            path,
            content,
            max_bytes=_EVIDENCE_MAX_BYTES,
        )
    except (CiArtifactError, TypeError, ValueError) as error:
        raise _configuration_error("invalid evidence artifact") from error


def browser_subprocess_environment(
    determinism: BrowserDeterminism,
) -> dict[str, str]:
    """Build the exact non-secret environment allowed into browser tests."""
    if not isinstance(determinism, BrowserDeterminism):
        raise _configuration_error("invalid browser determinism")
    environment = {
        key: value
        for key in sorted(_SUBPROCESS_ENVIRONMENT_ALLOWLIST)
        if (value := os.environ.get(key)) is not None
    }
    environment.update(
        {
            "CI": "true",
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "PYTHONHASHSEED": str(determinism.seed),
            "TZ": determinism.timezone,
        }
    )
    return environment


@dataclass(frozen=True, slots=True)
class BrowserProcessResult:
    """Value-safe process status with no captured child output."""

    returncode: int
    timed_out: bool
    process_tree_reaped: bool


def _signal_process_group(process_id: int, signal_number: int) -> None:
    kill_group = cast(
        "object",
        getattr(os, "killpg", None),
    )
    if not callable(kill_group):
        raise OSError
    kill_group(process_id, signal_number)


def _kill_process_tree(
    process: subprocess.Popen[bytes],
    *,
    environment: Mapping[str, str],
) -> bool:
    """Kill and reap the pytest process group without displaying child output."""
    try:
        if os.name == "nt":
            system_root = environment.get("SYSTEMROOT") or environment.get("WINDIR")
            if system_root:
                taskkill = Path(system_root) / "System32" / "taskkill.exe"
                subprocess.run(  # noqa: S603
                    (
                        str(taskkill),
                        "/PID",
                        str(process.pid),
                        "/T",
                        "/F",
                    ),
                    check=False,
                    env=dict(environment),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=30,
                )
            else:
                process.kill()
        else:
            _signal_process_group(process.pid, 9)
        process.wait(timeout=30)
    except ProcessLookupError:
        return process.poll() is not None
    except OSError, subprocess.SubprocessError:
        try:
            process.kill()
            process.wait(timeout=30)
        except OSError, subprocess.SubprocessError:
            return False
    if process.poll() is None:
        return False
    if os.name == "nt":
        return True
    for _ in range(100):
        try:
            _signal_process_group(process.pid, 0)
        except ProcessLookupError:
            return True
        except OSError:
            return False
        time.sleep(0.01)
    return False


def _run_browser_process(
    command: Sequence[str],
    *,
    cwd: Path,
    environment: Mapping[str, str],
    timeout_seconds: int,
) -> BrowserProcessResult:
    """Run silently and prove the isolated process tree is empty afterward."""
    launched_command = tuple(command)
    popen_arguments: dict[str, object] = {
        "cwd": cwd,
        "env": dict(environment),
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if os.name == "nt":
        launched_command = (
            sys.executable,
            "-m",
            "agentbench.browser_process_wrapper",
            json.dumps(list(command), ensure_ascii=True, separators=(",", ":")),
        )
        popen_arguments["stdin"] = subprocess.PIPE
        popen_arguments["creationflags"] = getattr(
            subprocess,
            "CREATE_NEW_PROCESS_GROUP",
            0,
        )
    else:
        popen_arguments["start_new_session"] = True
    process: subprocess.Popen[bytes] | None = None
    windows_job: int | None = None
    try:
        process = subprocess.Popen(  # type: ignore[call-overload]  # noqa: S603
            launched_command,
            **popen_arguments,
        )
        if os.name == "nt":
            from agentbench._windows_job import (  # noqa: PLC0415
                create_kill_on_close_job,
            )

            windows_job = create_kill_on_close_job(process)
            if process.stdin is None:
                raise OSError("browser wrapper input unavailable")
            process.stdin.write(b"\x01")
            process.stdin.close()
        returncode = process.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        if process is None:
            raise _configuration_error("browser test process failed") from None
        if windows_job is not None:
            from agentbench._windows_job import reap_job  # noqa: PLC0415

            reaped = reap_job(windows_job)
            windows_job = None
            try:
                process.wait(timeout=30)
            except OSError, subprocess.SubprocessError:
                reaped = False
        else:
            reaped = _kill_process_tree(
                process,
                environment=environment,
            )
        return BrowserProcessResult(
            returncode=1,
            timed_out=True,
            process_tree_reaped=reaped,
        )
    except (OSError, ValueError) as error:
        if windows_job is not None:
            from agentbench._windows_job import reap_job  # noqa: PLC0415

            reap_job(windows_job)
        elif process is not None:
            _kill_process_tree(process, environment=environment)
        raise _configuration_error("browser test process failed") from error
    if windows_job is not None:
        from agentbench._windows_job import reap_job  # noqa: PLC0415

        process_tree_reaped = reap_job(windows_job)
    else:
        process_tree_reaped = _kill_process_tree(
            process,
            environment=environment,
        )
    return BrowserProcessResult(
        returncode=returncode,
        timed_out=False,
        process_tree_reaped=process_tree_reaped,
    )


def _sanitize_junit_if_present(source: Path, target: Path) -> bool:
    try:
        source.lstat()
    except FileNotFoundError:
        return False
    except OSError:
        return False
    sanitized = False
    try:
        sanitize_junit_report(source, target)
        sanitized = True
    except JunitSanitizationError:
        sanitized = False
    try:
        unlink_verified_regular_file(source, max_bytes=_JUNIT_RAW_MAX_BYTES)
    except CiArtifactError:
        return False
    return sanitized


def _run_artifact_manifest(run_root: Path) -> FileEvidence:
    entries: list[dict[str, JsonValue]] = []

    def append(relative: str, media_type: str, max_bytes: int) -> None:
        evidence = hash_bounded_file(run_root / relative, max_bytes=max_bytes)
        entries.append(
            {
                "media_type": media_type,
                "relative_path": relative,
                "sha256": evidence.sha256,
                "size_bytes": evidence.size_bytes,
            }
        )

    for relative, media_type, maximum in (
        (
            "logical-outcomes.json",
            "application/json",
            _LOGICAL_OUTCOME_MAX_BYTES,
        ),
        (
            "junit.sanitized.xml",
            "application/xml",
            _JUNIT_SANITIZED_MAX_BYTES,
        ),
    ):
        try:
            (run_root / relative).lstat()
        except FileNotFoundError:
            continue
        except OSError as error:
            raise _configuration_error("invalid run artifact") from error
        try:
            append(relative, media_type, maximum)
        except CiArtifactError as error:
            raise _configuration_error("invalid run artifact") from error

    failure_root = run_root / "failures"
    try:
        failure_root.lstat()
    except FileNotFoundError:
        pass
    except OSError as error:
        raise _configuration_error("invalid run artifact") from error
    else:
        try:
            secure_failure_root = secure_directory(failure_root, create=False)
            with os.scandir(secure_failure_root) as iterator:
                names = sorted(entry.name for entry in iterator)
        except (CiArtifactError, OSError) as error:
            raise _configuration_error("invalid run artifact") from error
        if len(names) > _MAX_FAILURE_ARTIFACTS:
            raise _configuration_error("invalid run artifact")
        for name in names:
            trace_match = re.fullmatch(
                r"([a-z0-9][a-z0-9-]{0,127})\.trace\.json",
                name,
            )
            screenshot_match = re.fullmatch(
                r"([a-z0-9][a-z0-9-]{0,127})\.screenshot\.png",
                name,
            )
            if trace_match is not None:
                media_type = "application/json"
                maximum = _TRACE_MAX_BYTES
            elif screenshot_match is not None:
                media_type = "image/png"
                maximum = _SCREENSHOT_MAX_BYTES
            else:
                raise _configuration_error("invalid run artifact")
            relative = f"failures/{name}"
            try:
                content = read_bounded_file(
                    run_root / relative,
                    max_bytes=maximum,
                )
            except CiArtifactError as error:
                raise _configuration_error("invalid run artifact") from error
            if media_type == "image/png" and not content.startswith(_PNG_SIGNATURE):
                raise _configuration_error("invalid run artifact")
            entries.append(
                {
                    "media_type": media_type,
                    "relative_path": relative,
                    "sha256": hashlib.sha256(content).hexdigest(),
                    "size_bytes": len(content),
                }
            )

    entries.sort(key=lambda item: cast("str", item["relative_path"]))
    return _write_exclusive_json(
        run_root / "artifact-manifest.json",
        {
            "schema_version": 1,
            "entries": cast("list[JsonValue]", entries),
        },
    )


def _logical_run_document(
    logical_path: Path,
    baseline: bytes | None,
) -> tuple[str | None, bytes | None]:
    try:
        document, outcomes = _read_logical_outcomes(logical_path)
        validate_public_browser_outcomes(outcomes)
    except BrowserCiConfigurationError:
        return "evidence_failure", None
    if baseline is not None and document != baseline:
        return "logical_drift", None
    return None, document


def _exclusive_run_root(evidence_root: Path, run_number: int) -> Path:
    run_root = evidence_root / f"run-{run_number:02d}"
    try:
        run_root.mkdir()
        return secure_directory(run_root, create=False)
    except (CiArtifactError, OSError) as error:
        raise _configuration_error("artifact run already exists") from error


def _canonical_child(root: Path, child: Path, *, expected_name: str) -> Path:
    try:
        canonical_root = secure_directory(root, create=False)
        candidate = child if child.is_absolute() else canonical_root / child
        canonical_child = Path(os.path.abspath(os.fspath(candidate)))
    except (CiArtifactError, OSError, TypeError, ValueError) as error:
        raise _configuration_error("invalid project path") from error
    if (
        canonical_child.parent != canonical_root
        or canonical_child.name != expected_name
    ):
        raise _configuration_error("invalid project path")
    return canonical_child


def run_browser_repeats(
    *,
    project_root: Path,
    artifact_root: Path,
    lock_path: Path,
    runs: int,
) -> int:
    """Run browser tests sequentially with no retry and preserve first failure."""
    if type(runs) is not int or not 1 <= runs <= _MAX_REPEAT_RUNS:
        raise _configuration_error("runs must be between 1 and 100")
    try:
        root = secure_directory(project_root, create=False)
    except CiArtifactError as error:
        raise _configuration_error("invalid project root") from error
    canonical_lock = _canonical_child(
        root,
        lock_path,
        expected_name="browser-lock.json",
    )
    expected, lock_evidence = BrowserRuntimeLock.read_with_evidence(canonical_lock)
    try:
        dependency_evidence = hash_bounded_file(
            root / "uv.lock",
            max_bytes=_DEPENDENCY_LOCK_MAX_BYTES,
        )
    except CiArtifactError as error:
        raise _configuration_error("invalid dependency lock") from error
    installation = collect_installed_browser_evidence(expected)
    try:
        evidence_root = secure_directory(artifact_root, create=True)
    except CiArtifactError as error:
        raise _configuration_error("invalid artifact root") from error
    if evidence_root == root:
        raise _configuration_error("invalid artifact root")

    determinism = BrowserDeterminism()
    logical_documents: list[bytes] = []
    manifest_evidence: list[dict[str, JsonValue]] = []
    first_failure: int | None = None
    first_failure_reason: str | None = None
    process_tree_reaped = True
    attempted_runs = 0
    for run_number in range(1, runs + 1):
        attempted_runs += 1
        run_root = _exclusive_run_root(evidence_root, run_number)
        logical_path = run_root / "logical-outcomes.json"
        raw_junit_path = run_root / "junit.raw.xml"
        sanitized_junit_path = run_root / "junit.sanitized.xml"
        environment = browser_subprocess_environment(determinism)
        environment.update(
            {
                "AGENTBENCH_BROWSER_ARTIFACT_DIR": str(run_root),
                "AGENTBENCH_BROWSER_RUN": str(run_number),
                "AGENTBENCH_BROWSER_SEED": str(determinism.seed),
                "AGENTBENCH_LOGICAL_OUTCOMES": str(logical_path),
            }
        )
        command = (
            sys.executable,
            "-m",
            "pytest",
            "tests/browser_e2e",
            "-m",
            (
                "browser and not holdout and not local_model "
                "and not staging and not isolation"
            ),
            "--strict-config",
            "--strict-markers",
            "-o",
            "addopts=",
            "-p",
            "no:cacheprovider",
            "--junitxml",
            str(raw_junit_path),
        )
        try:
            completed = _run_browser_process(
                command,
                cwd=root,
                environment=environment,
                timeout_seconds=DEFAULT_RUN_TIMEOUT_SECONDS,
            )
        except BrowserCiConfigurationError:
            first_failure = run_number
            first_failure_reason = "process_failure"
            break
        process_tree_reaped = process_tree_reaped and completed.process_tree_reaped
        junit_ready = _sanitize_junit_if_present(
            raw_junit_path,
            sanitized_junit_path,
        )
        manifest_ready = True
        try:
            manifest = _run_artifact_manifest(run_root)
            manifest_evidence.append(
                {
                    "run": run_number,
                    **_file_evidence_value(manifest),
                }
            )
        except BrowserCiConfigurationError:
            manifest_ready = False
        if completed.timed_out:
            first_failure = run_number
            first_failure_reason = (
                "timeout" if completed.process_tree_reaped else "process_reap_failure"
            )
            break
        if not completed.process_tree_reaped:
            first_failure = run_number
            first_failure_reason = "process_reap_failure"
            break
        if completed.returncode != 0:
            first_failure = run_number
            first_failure_reason = "test_failure"
            break
        if not junit_ready or not manifest_ready:
            first_failure = run_number
            first_failure_reason = "evidence_failure"
            break
        baseline = logical_documents[0] if logical_documents else None
        logical_failure, logical_document = _logical_run_document(
            logical_path,
            baseline,
        )
        if logical_failure is not None or logical_document is None:
            first_failure = run_number
            first_failure_reason = logical_failure or "evidence_failure"
            break
        logical_documents.append(logical_document)

    evidence_payload: dict[str, JsonValue] = {
        "schema_version": 1,
        "platform": platform.system().lower(),
        "browser_lock": expected.to_json_value(),
        "browser_lock_file": _file_evidence_value(lock_evidence),
        "dependency_lock": {
            "name": "uv.lock",
            **_file_evidence_value(dependency_evidence),
        },
        "installation": installation.to_json_value(),
        "determinism": determinism.to_json_value(),
        "requested_runs": runs,
        "attempted_runs": attempted_runs,
        "completed_runs": len(logical_documents),
        "first_failure_run": first_failure,
        "first_failure_reason": first_failure_reason,
        "process_tree_reaped": process_tree_reaped,
        "run_timeout_seconds": DEFAULT_RUN_TIMEOUT_SECONDS,
        "logical_outcome_sha256": (
            None
            if not logical_documents
            else hashlib.sha256(logical_documents[0]).hexdigest()
        ),
        "artifact_manifests": cast("list[JsonValue]", manifest_evidence),
        "runner_integration": RunnerIntegrationStatus.AWAITING_PUBLIC_CONTRACT.value,
    }
    _write_exclusive_json(
        evidence_root / "browser-evidence.json",
        evidence_payload,
    )
    return 1 if first_failure is not None else 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m agentbench.browser_ci")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--runs", type=int, default=1)
    run_parser.add_argument("--project-root", type=Path, default=Path.cwd())
    run_parser.add_argument("--artifact-dir", type=Path, required=True)
    run_parser.add_argument("--lock", type=Path, default=Path("browser-lock.json"))
    compare_parser = subparsers.add_parser("compare")
    compare_parser.add_argument("outcomes", nargs="+", type=Path)
    return parser


def main(arguments: Sequence[str] | None = None) -> int:
    """Run deterministic repetitions or compare cross-platform evidence."""
    parsed = _parser().parse_args(arguments)
    try:
        if parsed.command == "compare":
            compare_logical_outcomes(tuple(parsed.outcomes))
            return 0
        return run_browser_repeats(
            project_root=parsed.project_root,
            artifact_root=parsed.artifact_dir,
            lock_path=parsed.lock,
            runs=parsed.runs,
        )
    except BrowserCiConfigurationError:
        return 2


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DEFAULT_RUN_TIMEOUT_SECONDS",
    "BrowserCiConfigurationError",
    "BrowserDeterminism",
    "BrowserFailureCapture",
    "BrowserFailureEvidenceSink",
    "BrowserInstallationEvidence",
    "BrowserLogicalOutcome",
    "BrowserProcessResult",
    "BrowserRunEvidencePort",
    "BrowserRuntimeLock",
    "DirectoryBrowserFailureEvidenceSink",
    "JsonScalar",
    "JsonValue",
    "RunnerIntegrationStatus",
    "browser_subprocess_environment",
    "capture_failure_evidence_best_effort",
    "collect_installed_browser_evidence",
    "compare_logical_outcomes",
    "expected_public_browser_outcomes",
    "failure_artifact_id",
    "forbidden_byte_variants",
    "forbidden_text_variants",
    "logical_outcome_document",
    "main",
    "run_browser_repeats",
    "sanitized_browser_trace",
    "validate_installed_browser",
    "validate_public_browser_outcomes",
]
