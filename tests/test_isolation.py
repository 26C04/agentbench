"""Tests for the sealed-run process and NTFS ACL boundary."""

from __future__ import annotations

import base64
import ctypes
import hashlib
import json
import os
import stat
import subprocess
from dataclasses import FrozenInstanceError
from io import BytesIO
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from urllib.parse import quote

import pytest

from agentbench import isolation
from agentbench.isolation import (
    AccessChkResult,
    AclCheck,
    AclVerificationReport,
    AgentProbeIssueCode,
    AgentProcessLaunch,
    AgentProcessProbe,
    EffectiveAccess,
    IsolationConfiguration,
    IsolationError,
    IsolationReasonCode,
    IsolationResource,
    IsolationRole,
    ResourceIdentityBindings,
    acl_policy,
    build_agent_environment,
    isolation_configuration_from_mapping,
    load_isolation_configuration,
    load_isolation_configuration_file,
    parse_accesschk_output,
    probe_agent_process_launch,
    run_accesschk,
    verify_accesschk_executable,
    verify_effective_access,
    verify_resource_directories,
    verify_resource_directory,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

FIXTURE_PATH = PureWindowsPath(r"C:\AgentBenchFixture\resource")
FIXTURES = Path(__file__).parent / "fixtures" / "accesschk"
PRIVATE_ACCOUNT_SENTINEL = "SEALED-HOST\\PrivateRunner"
PRIVATE_PATH_SENTINEL = r"Q:\sealed-private\holdout"
ACCESSCHK_SHA256 = "0" * 64


def valid_configuration() -> dict[str, object]:
    """Return one complete private-shaped configuration."""
    return {
        "schema_version": 1,
        "accounts": {
            "runner": PRIVATE_ACCOUNT_SENTINEL,
            "agent": "SEALED-HOST\\PrivateAgent",
            "reviewer": "SEALED-HOST\\PrivateReviewer",
        },
        "resources": {
            resource.value: (
                PRIVATE_PATH_SENTINEL
                if resource is IsolationResource.HOLDOUT_PACKAGE
                else rf"Q:\sealed-private\{resource.value}"
            )
            for resource in IsolationResource
        },
    }


def trust_test_executable(
    executable: PureWindowsPath,
    expected_sha256: str,
) -> None:
    """Explicitly replace the real executable verifier in pure seam tests."""
    assert executable == PureWindowsPath(r"C:\Approved Tools\accesschk.exe")
    assert expected_sha256 == ACCESSCHK_SHA256


class TrustTestResources:
    """Pure trusted resource seam with canonical synthetic identities."""

    def __init__(self) -> None:
        """Create one complete deterministic binding."""
        self.bindings = ResourceIdentityBindings(
            tuple(
                (resource, (1, index + 1))
                for index, resource in enumerate(IsolationResource)
            )
        )

    def bind(
        self,
        configuration: IsolationConfiguration,
    ) -> ResourceIdentityBindings:
        """Return a complete synthetic identity binding."""
        assert isinstance(configuration, IsolationConfiguration)
        return self.bindings

    def verify(
        self,
        configuration: IsolationConfiguration,
        *,
        resource: IsolationResource,
        expected_identity: tuple[int, int],
    ) -> None:
        """Assert the verifier supplies the exact target and bound identity."""
        assert isinstance(configuration, IsolationConfiguration)
        assert expected_identity == self.bindings.identity_for(resource)


TRUST_TEST_RESOURCES = TrustTestResources()


class FakeAccessChkProcess:
    """Deterministic binary-pipe process used to test bounded capture."""

    def __init__(
        self,
        *,
        stdout: bytes = b"",
        stderr: bytes = b"",
        running: bool = False,
    ) -> None:
        """Create one process with controllable streams and liveness."""
        self.stdout = BytesIO(stdout)
        self.stderr = BytesIO(stderr)
        self.running = running
        self.killed = False
        self.reaped = False
        self.wait_calls = 0
        self.arguments: tuple[str, ...] = ()
        self.options: dict[str, object] = {}

    def poll(self) -> int | None:
        """Return completion unless configured to stay alive."""
        return None if self.running else (-9 if self.killed else 0)

    def kill(self) -> None:
        """Record termination and make the process complete."""
        self.killed = True
        self.running = False

    def wait(self, timeout: float | None = None) -> int:
        """Record deterministic child reaping."""
        del timeout
        self.wait_calls += 1
        self.reaped = True
        return -9 if self.killed else 0


def install_fake_accesschk_process(
    monkeypatch: pytest.MonkeyPatch,
    *,
    stdout: bytes = b"",
    stderr: bytes = b"",
    running: bool = False,
) -> FakeAccessChkProcess:
    """Install a fake binary Popen and return its observable process."""
    process = FakeAccessChkProcess(stdout=stdout, stderr=stderr, running=running)

    def popen(arguments: Sequence[str], **options: object) -> subprocess.Popen[bytes]:
        process.arguments = tuple(arguments)
        process.options = options
        return cast("subprocess.Popen[bytes]", process)

    monkeypatch.setattr(subprocess, "Popen", popen)
    return process


def map_test_windows_paths(
    monkeypatch: pytest.MonkeyPatch,
    paths: Mapping[PureWindowsPath, Path],
) -> None:
    """Map canonical fake Windows paths to portable native test paths."""
    monkeypatch.setattr(
        isolation,
        "_native_path_for_windows_path",
        lambda path: paths[path],
    )


def mapped_resource_configuration(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    is_ntfs: bool = True,
) -> tuple[IsolationConfiguration, dict[PureWindowsPath, Path]]:
    """Create portable resource directories behind canonical Windows paths."""
    configuration = isolation_configuration_from_mapping(valid_configuration())
    native_paths: dict[PureWindowsPath, Path] = {}
    for resource in IsolationResource:
        directory = root / resource.value
        directory.mkdir()
        native_paths[configuration.path_for(resource)] = directory
    map_test_windows_paths(monkeypatch, native_paths)
    monkeypatch.setattr(isolation, "_is_ntfs_path", lambda _: is_ntfs)
    return configuration, native_paths


@pytest.mark.parametrize(
    ("fixture", "expected"),
    [
        ("read-write.txt", EffectiveAccess(readable=True, writable=True)),
        ("read-only.txt", EffectiveAccess(readable=True, writable=False)),
        ("no-access.txt", EffectiveAccess(readable=False, writable=False)),
    ],
)
def test_captured_accesschk_compact_output_is_parsed(
    fixture: str,
    expected: EffectiveAccess,
) -> None:
    """Captured R/W columns map to exact effective access."""
    raw = (FIXTURES / fixture).read_text(encoding="utf-8")
    assert parse_accesschk_output(raw, expected_path=FIXTURE_PATH) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "AccessChk v6.15\nRW C:\\AgentBenchFixture\\resource",
        "RW C:\\different\\resource",
        "RX C:\\AgentBenchFixture\\resource",
        "RW C:\\AgentBenchFixture\\resource\nRW C:\\AgentBenchFixture\\resource",
        "\x00RW C:\\AgentBenchFixture\\resource",
    ],
)
def test_accesschk_parser_rejects_ambiguous_or_unexpected_output(raw: str) -> None:
    """A banner, wrong object, extra row, or invalid flag cannot become a pass."""
    with pytest.raises(
        IsolationError,
        match=IsolationReasonCode.INVALID_ACCESSCHK_OUTPUT.value,
    ):
        parse_accesschk_output(raw, expected_path=FIXTURE_PATH)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: AccessChkResult(cast("int", object()), ""),
        lambda: AccessChkResult(0, cast("str", b"")),
        lambda: AccessChkResult(0, "\U0001f642" * 20_000),
        lambda: AccessChkResult(0, "", "\U0001f642" * 20_000),
        lambda: AccessChkResult(0, "\ud800"),
    ],
)
def test_accesschk_result_rejects_forged_or_oversized_output(
    factory: Callable[[], AccessChkResult],
) -> None:
    """The process seam bounds both streams and rejects type impostors."""
    with pytest.raises(
        IsolationError,
        match=IsolationReasonCode.INVALID_ACCESSCHK_OUTPUT.value,
    ):
        factory()


def test_configuration_is_complete_canonical_and_immutable() -> None:
    """All roles/resources are required and exposed through immutable tuples."""
    configuration = isolation_configuration_from_mapping(valid_configuration())
    assert configuration.account_for(IsolationRole.RUNNER) == PRIVATE_ACCOUNT_SENTINEL
    assert configuration.path_for(IsolationResource.HOLDOUT_PACKAGE) == PureWindowsPath(
        PRIVATE_PATH_SENTINEL
    )
    with pytest.raises(FrozenInstanceError):
        configuration.accounts = ()  # type: ignore[misc]
    assert (
        load_isolation_configuration(json.dumps(valid_configuration())) == configuration
    )


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (
            lambda value: value.update(schema_version=2),
            IsolationReasonCode.INVALID_SCHEMA_VERSION,
        ),
        (
            lambda value: value.update(extra=True),
            IsolationReasonCode.UNKNOWN_FIELD,
        ),
        (
            lambda value: cast("dict[str, str]", value["accounts"]).pop("agent"),
            IsolationReasonCode.MISSING_ROLE,
        ),
        (
            lambda value: cast("dict[str, str]", value["resources"]).pop("raw_traces"),
            IsolationReasonCode.MISSING_RESOURCE,
        ),
        (
            lambda value: cast("dict[str, str]", value["accounts"]).update(
                agent=PRIVATE_ACCOUNT_SENTINEL
            ),
            IsolationReasonCode.DUPLICATE_ACCOUNT,
        ),
        (
            lambda value: cast("dict[str, str]", value["accounts"]).update(
                agent="-nobanner"
            ),
            IsolationReasonCode.INVALID_ACCOUNT,
        ),
        (
            lambda value: cast("dict[str, str]", value["resources"]).update(
                browser_profile="relative"
            ),
            IsolationReasonCode.INVALID_PATH,
        ),
        (
            lambda value: cast("dict[str, str]", value["resources"]).update(
                browser_profile=PRIVATE_PATH_SENTINEL
            ),
            IsolationReasonCode.DUPLICATE_PATH,
        ),
    ],
)
def test_configuration_fails_closed(
    mutate: Callable[[dict[str, object]], object],
    reason: IsolationReasonCode,
) -> None:
    """Partial, injected, duplicate, and unsafe verifier inputs are rejected."""
    values = valid_configuration()
    mutate(values)
    with pytest.raises(IsolationError, match=reason.value):
        isolation_configuration_from_mapping(values)


@pytest.mark.parametrize("raw", ["", "{", "[]", '{"schema_version":1}'])
def test_invalid_json_configuration_has_value_hiding_error(raw: str) -> None:
    """Parser errors do not echo input content."""
    with pytest.raises(IsolationError) as raised:
        load_isolation_configuration(raw)
    assert raw not in str(raised.value) or not raw


@pytest.mark.parametrize(
    "path",
    [
        r"\\server\share\holdout",
        r"\\?\Q:\sealed-private\holdout",
        r"\\.\Q:\sealed-private\holdout",
        r"Q:sealed-private\holdout",
        r"\sealed-private\holdout",
        r"Q:\sealed-private\..\holdout",
        r"Q:\sealed-private\.\holdout",
        r"Q:\sealed-private\holdout:stream",
        "Q:\\sealed-private\\holdout.",
        "Q:\\sealed-private\\holdout ",
        r"Q:\sealed-private\CON",
        r"Q:\sealed-private\con.txt",
        r"Q:\sealed-private\CON .txt",
        r"Q:\sealed-private\\holdout",
        r"Q:/sealed-private/holdout",
        "\uff31:\\sealed-private\\holdout",
    ],
)
def test_configuration_rejects_ntfs_alias_and_nonlocal_paths(path: str) -> None:
    """UNC, device, ADS, relative, reserved, and normalization aliases fail."""
    values = valid_configuration()
    cast("dict[str, str]", values["resources"])["browser_profile"] = path
    with pytest.raises(IsolationError, match=IsolationReasonCode.INVALID_PATH.value):
        isolation_configuration_from_mapping(values)


def test_ntfs_probe_fails_closed_without_runtime_windll(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-Windows ctypes modules remain importable and fail closed."""
    path = Path(r"C:\sealed-private\holdout")
    monkeypatch.setattr(os, "name", "nt")
    monkeypatch.delitem(vars(ctypes), "WinDLL", raising=False)

    assert not isolation._is_ntfs_path(path)  # noqa: SLF001


def test_ntfs_probe_preserves_windows_windll_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The runtime lookup preserves the exact Windows loader and API call."""
    path = Path(r"C:\sealed-private\holdout")
    calls: list[tuple[str, bool]] = []

    def get_volume_information(*arguments: object) -> int:
        assert arguments[0] == "C:\\"
        assert arguments[1:6] == (None, 0, None, None, None)
        filesystem_name = cast("SimpleNamespace", arguments[6])
        assert arguments[7] == len(filesystem_name)
        filesystem_name.value = "NTFS"
        return 1

    def fake_win_dll(
        library_name: str,
        *,
        use_last_error: bool,
    ) -> SimpleNamespace:
        calls.append((library_name, use_last_error))
        return SimpleNamespace(GetVolumeInformationW=get_volume_information)

    monkeypatch.setattr(os, "name", "nt")
    monkeypatch.setitem(vars(ctypes), "WinDLL", fake_win_dll)

    assert isolation._is_ntfs_path(path)  # noqa: SLF001
    assert calls == [("kernel32", True)]


def test_configuration_canonicalizes_drive_case_and_rejects_case_aliases() -> None:
    """Local drive spelling is canonical while Windows case aliases collide."""
    values = valid_configuration()
    resources = cast("dict[str, str]", values["resources"])
    resources["browser_profile"] = r"q:\sealed-private\browser-profile"
    configuration = isolation_configuration_from_mapping(values)
    assert str(configuration.path_for(IsolationResource.BROWSER_PROFILE)).startswith(
        "Q:"
    )
    resources["browser_profile"] = PRIVATE_PATH_SENTINEL.swapcase()
    with pytest.raises(IsolationError, match=IsolationReasonCode.DUPLICATE_PATH.value):
        isolation_configuration_from_mapping(values)


@pytest.mark.parametrize(
    "raw",
    [
        '{"schema_version":1,"schema_version":1}',
        '{"schema_version":NaN}',
        '{"schema_version":Infinity}',
        '{"schema_version":1e999}',
        '{"schema_version":true,"accounts":{},"resources":{}}',
        '{"schema_version":1,"accounts":{"runner":"a","runner":"b"}}',
    ],
)
def test_json_configuration_rejects_duplicates_nonfinite_and_bool(raw: str) -> None:
    """JSON extensions and duplicate keys cannot alter the trusted mapping."""
    with pytest.raises(IsolationError) as raised:
        load_isolation_configuration(raw)
    assert raw not in str(raised.value)


def test_configuration_file_is_bounded_and_strict_utf8(tmp_path: Path) -> None:
    """The file reader rejects oversized and malformed bytes before parsing."""
    config = tmp_path / "isolation.json"
    config.write_bytes(b" " * (131_072 + 1))
    with pytest.raises(OSError, match=r"^$"):
        load_isolation_configuration_file(config)
    config.write_bytes(b'{"schema_version":\xff}')
    with pytest.raises(IsolationError) as raised:
        load_isolation_configuration_file(config)
    assert raised.value.reason_code is IsolationReasonCode.INVALID_CONFIGURATION


@pytest.mark.parametrize("blocked_part", ["final", "ancestor"])
def test_configuration_file_rejects_final_and_ancestor_reparse_points(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    blocked_part: str,
) -> None:
    """A final symlink or ancestor junction is rejected before file traversal."""
    directory = tmp_path / "private"
    directory.mkdir()
    config = directory / "isolation.json"
    config.write_text(json.dumps(valid_configuration()), encoding="utf-8")
    blocked = config if blocked_part == "final" else directory

    def fake_probe(path: Path) -> bool:
        return path == blocked.absolute()

    monkeypatch.setattr(isolation, "_is_reparse_point", fake_probe)
    with pytest.raises(OSError, match=r"^$"):
        load_isolation_configuration_file(config)


def test_direct_configuration_cannot_bypass_path_validation() -> None:
    """Direct dataclass construction enforces the same canonical path boundary."""
    valid = isolation_configuration_from_mapping(valid_configuration())
    resources = list(valid.resources)
    resources[0] = (
        IsolationResource.HOLDOUT_PACKAGE,
        PureWindowsPath(r"\\server\share\holdout"),
    )
    with pytest.raises(IsolationError):
        IsolationConfiguration(valid.accounts, tuple(resources))


def test_acl_policy_is_defensive_and_matches_normative_aggregate_access() -> None:
    """Aggregate output is runner-RW, reviewer-R, and unavailable to agent."""
    first = acl_policy()
    assert first[IsolationResource.AGGREGATE_OUTPUT] == {
        IsolationRole.RUNNER: EffectiveAccess(readable=True, writable=True),
        IsolationRole.AGENT: EffectiveAccess(readable=False, writable=False),
        IsolationRole.REVIEWER: EffectiveAccess(readable=True, writable=False),
    }
    cast("dict[IsolationRole, EffectiveAccess]", first[IsolationResource.RAW_TRACES])[
        IsolationRole.AGENT
    ] = EffectiveAccess(readable=True, writable=True)
    assert not acl_policy()[IsolationResource.RAW_TRACES][IsolationRole.AGENT].readable


def complete_acl_checks() -> tuple[AclCheck, ...]:
    """Return the complete normative matrix with matching effective access."""
    policy = acl_policy()
    return tuple(
        AclCheck(resource, role, policy[resource][role], policy[resource][role])
        for resource in IsolationResource
        for role in IsolationRole
    )


def test_acl_report_requires_complete_normative_matrix() -> None:
    """Partial, duplicate, reordered, or forged-positive evidence is rejected."""
    checks = complete_acl_checks()
    assert AclVerificationReport(checks).passed
    for malformed in (
        checks[:-1],
        (*checks[:-1], checks[0]),
        (checks[1], checks[0], *checks[2:]),
    ):
        with pytest.raises(
            IsolationError,
            match=IsolationReasonCode.INVALID_CONFIGURATION.value,
        ):
            AclVerificationReport(tuple(malformed))
    with pytest.raises(
        IsolationError,
        match=IsolationReasonCode.INVALID_CONFIGURATION.value,
    ):
        AclCheck(
            IsolationResource.HOLDOUT_PACKAGE,
            IsolationRole.AGENT,
            EffectiveAccess(readable=True, writable=True),
            EffectiveAccess(readable=True, writable=True),
        )


def test_acl_report_rejects_non_check_entries() -> None:
    """Runtime type impostors cannot satisfy report coordinates."""
    checks = list(complete_acl_checks())
    checks[0] = cast("AclCheck", object())
    with pytest.raises(
        IsolationError,
        match=IsolationReasonCode.INVALID_CONFIGURATION.value,
    ):
        AclVerificationReport(tuple(checks))


def test_verifier_queries_all_effective_access_without_reflecting_values() -> None:
    """The verifier uses fixed args and emits only logical labels."""
    configuration = isolation_configuration_from_mapping(valid_configuration())
    expected = acl_policy()
    calls: list[tuple[str, ...]] = []

    def runner(arguments: Sequence[str]) -> AccessChkResult:
        args = tuple(arguments)
        calls.append(args)
        account = args[2]
        path = PureWindowsPath(args[3])
        role = next(
            role for role in IsolationRole if configuration.account_for(role) == account
        )
        resource = next(
            resource
            for resource in IsolationResource
            if configuration.path_for(resource) == path
        )
        access = expected[resource][role]
        flags = ("R" if access.readable else " ") + ("W" if access.writable else " ")
        return AccessChkResult(0, f"{flags} {path}\r\n")

    report = verify_effective_access(
        configuration,
        accesschk_executable=r"C:\Approved Tools\accesschk.exe",
        accesschk_sha256=ACCESSCHK_SHA256,
        executable_verifier=trust_test_executable,
        resource_verifier=TRUST_TEST_RESOURCES,
        runner=runner,
    )
    assert report.passed
    assert len(calls) == len(IsolationResource) * len(IsolationRole)
    assert all(
        call[:2] == (r"C:\Approved Tools\accesschk.exe", "-nobanner") for call in calls
    )
    rendered = json.dumps(report.to_safe_dict())
    assert PRIVATE_ACCOUNT_SENTINEL not in rendered
    assert PRIVATE_PATH_SENTINEL not in rendered
    assert "stderr sentinel" not in rendered


def test_verifier_reports_mismatch_and_hides_tool_failure() -> None:
    """Access differences are safe data; tool text never escapes an error."""
    configuration = isolation_configuration_from_mapping(valid_configuration())

    def none_runner(arguments: Sequence[str]) -> AccessChkResult:
        return AccessChkResult(0, f"   {arguments[3]}\n")

    report = verify_effective_access(
        configuration,
        accesschk_executable=r"C:\Approved Tools\accesschk.exe",
        accesschk_sha256=ACCESSCHK_SHA256,
        executable_verifier=trust_test_executable,
        resource_verifier=TRUST_TEST_RESOURCES,
        runner=none_runner,
    )
    assert not report.passed
    assert any(not check.passed for check in report.checks)
    assert "stderr sentinel" not in json.dumps(report.to_safe_dict())

    def failed_runner(arguments: Sequence[str]) -> AccessChkResult:
        del arguments
        return AccessChkResult(5, PRIVATE_PATH_SENTINEL, PRIVATE_ACCOUNT_SENTINEL)

    with pytest.raises(IsolationError) as raised:
        verify_effective_access(
            configuration,
            accesschk_executable=r"C:\Approved Tools\accesschk.exe",
            accesschk_sha256=ACCESSCHK_SHA256,
            executable_verifier=trust_test_executable,
            resource_verifier=TRUST_TEST_RESOURCES,
            runner=failed_runner,
        )
    assert raised.value.reason_code is IsolationReasonCode.ACCESSCHK_FAILED
    assert PRIVATE_PATH_SENTINEL not in str(raised.value)
    assert PRIVATE_ACCOUNT_SENTINEL not in str(raised.value)


def test_verifier_rejects_success_with_nonempty_stderr() -> None:
    """A nominal exit zero cannot hide an unexpected diagnostic stream."""

    def runner(arguments: Sequence[str]) -> AccessChkResult:
        return AccessChkResult(0, f"   {arguments[3]}\n", "unexpected")

    with pytest.raises(
        IsolationError, match=IsolationReasonCode.ACCESSCHK_FAILED.value
    ):
        verify_effective_access(
            isolation_configuration_from_mapping(valid_configuration()),
            accesschk_executable=r"C:\Approved Tools\accesschk.exe",
            accesschk_sha256=ACCESSCHK_SHA256,
            executable_verifier=trust_test_executable,
            resource_verifier=TRUST_TEST_RESOURCES,
            runner=runner,
        )


def test_pinned_accesschk_identity_verifier_accepts_exact_regular_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real verifier binds an absolute regular file to its pinned digest."""
    executable = tmp_path / "accesschk.exe"
    windows_path = PureWindowsPath(r"C:\Approved Tools\accesschk.exe")
    payload = b"neutral-accesschk-fixture"
    executable.write_bytes(payload)
    map_test_windows_paths(monkeypatch, {windows_path: executable})
    verify_accesschk_executable(
        windows_path,
        hashlib.sha256(payload).hexdigest(),
    )


def test_pinned_accesschk_identity_verifier_rejects_hash_and_inode_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A substituted file cannot pass digest or opened/path identity checks."""
    executable = tmp_path / "accesschk.exe"
    payload = b"neutral-accesschk-fixture"
    executable.write_bytes(payload)
    windows_path = PureWindowsPath(r"C:\Approved Tools\accesschk.exe")
    map_test_windows_paths(monkeypatch, {windows_path: executable})
    with pytest.raises(
        IsolationError,
        match=IsolationReasonCode.ACCESSCHK_FAILED.value,
    ):
        verify_accesschk_executable(windows_path, "0" * 64)

    metadata = executable.stat()
    monkeypatch.setattr(
        os,
        "fstat",
        lambda _: SimpleNamespace(
            st_mode=stat.S_IFREG,
            st_dev=metadata.st_dev,
            st_ino=metadata.st_ino + 1,
        ),
    )
    with pytest.raises(
        IsolationError,
        match=IsolationReasonCode.ACCESSCHK_FAILED.value,
    ):
        verify_accesschk_executable(
            windows_path,
            hashlib.sha256(payload).hexdigest(),
        )


def test_pinned_accesschk_identity_verifier_rejects_reparse_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A final symlink or ancestor junction cannot select the trusted tool."""
    executable = tmp_path / "accesschk.exe"
    windows_path = PureWindowsPath(r"C:\Approved Tools\accesschk.exe")
    map_test_windows_paths(monkeypatch, {windows_path: executable})
    executable.write_bytes(b"neutral-accesschk-fixture")
    monkeypatch.setattr(
        isolation,
        "_is_reparse_point",
        lambda path: path == executable.absolute(),
    )
    with pytest.raises(
        IsolationError,
        match=IsolationReasonCode.ACCESSCHK_NOT_AVAILABLE.value,
    ):
        verify_accesschk_executable(
            windows_path,
            hashlib.sha256(b"neutral-accesschk-fixture").hexdigest(),
        )


def test_resource_directories_bind_distinct_real_identities(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All six resources bind to distinct directory identities and recheck."""
    configuration, _ = mapped_resource_configuration(tmp_path, monkeypatch)
    bindings = verify_resource_directories(configuration)
    assert tuple(resource for resource, _ in bindings.identities) == tuple(
        IsolationResource
    )
    for resource in IsolationResource:
        verify_resource_directory(
            configuration,
            resource=resource,
            expected_identity=bindings.identity_for(resource),
        )


def test_resource_directory_verifier_rejects_non_directory_and_reparse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A regular file, final reparse point, or reparse ancestor fails closed."""
    configuration, native_paths = mapped_resource_configuration(tmp_path, monkeypatch)
    target = native_paths[configuration.path_for(IsolationResource.HOLDOUT_PACKAGE)]
    target.rmdir()
    target.write_text("neutral", encoding="utf-8")
    with pytest.raises(IsolationError, match=IsolationReasonCode.INVALID_PATH.value):
        verify_resource_directories(configuration)

    target.unlink()
    target.mkdir()
    monkeypatch.setattr(
        isolation,
        "_is_reparse_point",
        lambda path: path == target.absolute(),
    )
    with pytest.raises(IsolationError, match=IsolationReasonCode.INVALID_PATH.value):
        verify_resource_directories(configuration)


def test_resource_directory_verifier_rejects_non_ntfs_volume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A local drive with a non-NTFS filesystem cannot enter the ACL matrix."""
    configuration, _ = mapped_resource_configuration(
        tmp_path,
        monkeypatch,
        is_ntfs=False,
    )
    with pytest.raises(IsolationError, match=IsolationReasonCode.INVALID_PATH.value):
        verify_resource_directories(configuration)


def test_resource_directory_verifier_rejects_identity_alias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Different spellings that reach one directory identity cannot coexist."""
    configuration, native_paths = mapped_resource_configuration(tmp_path, monkeypatch)
    holdout_path = configuration.path_for(IsolationResource.HOLDOUT_PACKAGE)
    ground_truth_path = configuration.path_for(IsolationResource.GROUND_TRUTH)
    native_paths[ground_truth_path] = native_paths[holdout_path]
    with pytest.raises(IsolationError, match=IsolationReasonCode.DUPLICATE_PATH.value):
        verify_resource_directories(configuration)


def test_resource_identity_bindings_reject_partial_reordered_and_duplicate() -> None:
    """Direct construction cannot weaken the complete unique identity binding."""
    identities = TRUST_TEST_RESOURCES.bindings.identities
    for malformed in (
        identities[:-1],
        (identities[1], identities[0], *identities[2:]),
        (*identities[:-1], (identities[-1][0], identities[0][1])),
    ):
        with pytest.raises(IsolationError):
            ResourceIdentityBindings(tuple(malformed))
    with pytest.raises(IsolationError):
        ResourceIdentityBindings(
            cast(
                "tuple[tuple[IsolationResource, tuple[int, int]], ...]",
                list(identities),
            )
        )


def test_query_boundary_rejects_swap_before_runner() -> None:
    """A resource identity change before a query prevents AccessChk execution."""

    class SwappedResources(TrustTestResources):
        def verify(
            self,
            configuration: IsolationConfiguration,
            *,
            resource: IsolationResource,
            expected_identity: tuple[int, int],
        ) -> None:
            super().verify(
                configuration,
                resource=resource,
                expected_identity=expected_identity,
            )
            raise IsolationError(IsolationReasonCode.INVALID_PATH)

    runner_called = False

    def runner(arguments: Sequence[str]) -> AccessChkResult:
        nonlocal runner_called
        del arguments
        runner_called = True
        return AccessChkResult(0, "")

    with pytest.raises(IsolationError, match=IsolationReasonCode.INVALID_PATH.value):
        verify_effective_access(
            isolation_configuration_from_mapping(valid_configuration()),
            accesschk_executable=r"C:\Approved Tools\accesschk.exe",
            accesschk_sha256=ACCESSCHK_SHA256,
            executable_verifier=trust_test_executable,
            resource_verifier=SwappedResources(),
            runner=runner,
        )
    assert not runner_called


def test_query_boundary_rejects_swap_during_query_even_if_restored() -> None:
    """A trusted seam can retain a transient-swap observation until postcheck."""

    class ObservedSwapResources(TrustTestResources):
        swapped = False

        def verify(
            self,
            configuration: IsolationConfiguration,
            *,
            resource: IsolationResource,
            expected_identity: tuple[int, int],
        ) -> None:
            super().verify(
                configuration,
                resource=resource,
                expected_identity=expected_identity,
            )
            if self.swapped:
                raise IsolationError(IsolationReasonCode.INVALID_PATH)

    verifier = ObservedSwapResources()
    calls = 0

    def runner(arguments: Sequence[str]) -> AccessChkResult:
        nonlocal calls
        del arguments
        calls += 1
        verifier.swapped = True
        return AccessChkResult(0, "")

    with pytest.raises(IsolationError, match=IsolationReasonCode.INVALID_PATH.value):
        verify_effective_access(
            isolation_configuration_from_mapping(valid_configuration()),
            accesschk_executable=r"C:\Approved Tools\accesschk.exe",
            accesschk_sha256=ACCESSCHK_SHA256,
            executable_verifier=trust_test_executable,
            resource_verifier=verifier,
            runner=runner,
        )
    assert calls == 1


@pytest.mark.parametrize(("failure_call", "expected_runner_calls"), [(1, 0), (2, 1)])
def test_query_boundary_rejects_executable_change_before_or_after_runner(
    failure_call: int,
    expected_runner_calls: int,
) -> None:
    """The pinned executable is reverified on both sides of every query."""
    verification_calls = 0
    runner_calls = 0

    def executable_verifier(
        executable: PureWindowsPath,
        expected_sha256: str,
    ) -> None:
        nonlocal verification_calls
        trust_test_executable(executable, expected_sha256)
        verification_calls += 1
        if verification_calls == failure_call:
            raise IsolationError(IsolationReasonCode.ACCESSCHK_FAILED)

    def runner(arguments: Sequence[str]) -> AccessChkResult:
        nonlocal runner_calls
        del arguments
        runner_calls += 1
        return AccessChkResult(0, "")

    with pytest.raises(
        IsolationError, match=IsolationReasonCode.ACCESSCHK_FAILED.value
    ):
        verify_effective_access(
            isolation_configuration_from_mapping(valid_configuration()),
            accesschk_executable=r"C:\Approved Tools\accesschk.exe",
            accesschk_sha256=ACCESSCHK_SHA256,
            executable_verifier=executable_verifier,
            resource_verifier=TRUST_TEST_RESOURCES,
            runner=runner,
        )
    assert runner_calls == expected_runner_calls


def test_effective_access_uses_real_identity_verifier_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Production identities are bound once and rechecked around all queries."""
    configuration = isolation_configuration_from_mapping(valid_configuration())
    executable_verifications: list[tuple[PureWindowsPath, str]] = []
    resource_verifications: list[tuple[IsolationResource, tuple[int, int]]] = []
    monkeypatch.setattr(
        isolation,
        "verify_accesschk_executable",
        lambda path, digest: executable_verifications.append((path, digest)),
    )
    monkeypatch.setattr(
        isolation,
        "verify_resource_directories",
        lambda _: TRUST_TEST_RESOURCES.bindings,
    )

    def record_resource_verification(
        _: IsolationConfiguration,
        *,
        resource: IsolationResource,
        expected_identity: tuple[int, int],
    ) -> None:
        resource_verifications.append((resource, expected_identity))

    monkeypatch.setattr(
        isolation,
        "verify_resource_directory",
        record_resource_verification,
    )
    policy = acl_policy()

    def runner(arguments: Sequence[str]) -> AccessChkResult:
        account = arguments[2]
        path = PureWindowsPath(arguments[3])
        role = next(
            item for item in IsolationRole if configuration.account_for(item) == account
        )
        resource = next(
            item for item in IsolationResource if configuration.path_for(item) == path
        )
        access = policy[resource][role]
        flags = ("R" if access.readable else " ") + ("W" if access.writable else " ")
        return AccessChkResult(0, f"{flags} {path}\n")

    report = verify_effective_access(
        configuration,
        accesschk_executable=r"C:\Approved Tools\accesschk.exe",
        accesschk_sha256=ACCESSCHK_SHA256,
        runner=runner,
    )
    assert report.passed
    assert executable_verifications == [
        (PureWindowsPath(r"C:\Approved Tools\accesschk.exe"), ACCESSCHK_SHA256)
    ] * (len(IsolationResource) * len(IsolationRole) * 2)
    assert resource_verifications == [
        (resource, TRUST_TEST_RESOURCES.bindings.identity_for(resource))
        for resource in IsolationResource
        for _ in range(len(IsolationRole) * 2)
    ]


def test_accesschk_timeout_kills_reaps_and_hides_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hung binary is killed and reaped after the fixed timeout."""
    process = install_fake_accesschk_process(monkeypatch, running=True)
    monotonic_values = iter((0.0, 31.0))
    monkeypatch.setattr(
        isolation,
        "time",
        SimpleNamespace(monotonic=lambda: next(monotonic_values)),
    )
    with pytest.raises(IsolationError) as raised:
        run_accesschk(
            (
                "accesschk.exe",
                "-nobanner",
                PRIVATE_ACCOUNT_SENTINEL,
                PRIVATE_PATH_SENTINEL,
            )
        )
    assert raised.value.reason_code is IsolationReasonCode.ACCESSCHK_FAILED
    assert process.killed
    assert process.reaped
    assert process.wait_calls >= 1
    assert process.stdout.closed
    assert process.stderr.closed
    assert PRIVATE_PATH_SENTINEL not in str(raised.value)
    assert PRIVATE_ACCOUNT_SENTINEL not in str(raised.value)


@pytest.mark.parametrize("stream_name", ["stdout", "stderr"])
def test_accesschk_oversized_stream_kills_and_reaps(
    stream_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Either pipe exceeding 64 KiB terminates the child without deadlock."""
    streams = {"stdout": b"", "stderr": b""}
    streams[stream_name] = b"x" * 65_537
    process = install_fake_accesschk_process(
        monkeypatch,
        stdout=streams["stdout"],
        stderr=streams["stderr"],
        running=True,
    )
    with pytest.raises(
        IsolationError,
        match=IsolationReasonCode.INVALID_ACCESSCHK_OUTPUT.value,
    ):
        run_accesschk(("accesschk.exe", "-nobanner", "account", r"C:\resource"))
    assert process.killed
    assert process.reaped
    assert process.wait_calls >= 1
    assert process.stdout.closed
    assert process.stderr.closed


def test_accesschk_partial_utf8_is_rejected_after_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Malformed or partial UTF-8 cannot become a parsed compact row."""
    process = install_fake_accesschk_process(
        monkeypatch,
        stdout=b"RW C:\\resource\xe2\x82",
    )
    with pytest.raises(
        IsolationError,
        match=IsolationReasonCode.INVALID_ACCESSCHK_OUTPUT.value,
    ):
        run_accesschk(("accesschk.exe", "-nobanner", "account", r"C:\resource"))
    assert process.reaped
    assert process.wait_calls == 1
    assert process.stdout.closed
    assert process.stderr.closed


def test_accesschk_bounded_capture_returns_exact_utf8_and_reaps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valid bounded bytes are decoded exactly after both readers finish."""
    process = install_fake_accesschk_process(
        monkeypatch,
        stdout=b"RW C:\\resource\r\n",
    )
    result = run_accesschk(("accesschk.exe", "-nobanner", "account", r"C:\resource"))
    assert result == AccessChkResult(0, "RW C:\\resource\r\n")
    assert process.arguments == (
        "accesschk.exe",
        "-nobanner",
        "account",
        r"C:\resource",
    )
    assert process.reaped
    assert process.wait_calls == 1
    assert process.stdout.closed
    assert process.stderr.closed


@pytest.mark.parametrize(
    "executable",
    [
        "",
        " accesschk.exe",
        "-nobanner",
        "accesschk.exe",
        "accesschk.exe\n--evil",
        r"\\server\share\accesschk.exe",
        r"\\?\C:\Tools\accesschk.exe",
        r"C:\Tools\accesschk.exe:stream",
        r"C:\Tools\..\accesschk.exe",
        r"C:\Tools\accesschk.bat",
        r"C:\Tools\CON.exe",
    ],
)
def test_verifier_rejects_unsafe_executable_arguments(executable: str) -> None:
    """The executable boundary cannot inject options or split argv."""
    with pytest.raises(
        IsolationError,
        match=IsolationReasonCode.INVALID_CONFIGURATION.value,
    ):
        verify_effective_access(
            isolation_configuration_from_mapping(valid_configuration()),
            accesschk_executable=executable,
            accesschk_sha256=ACCESSCHK_SHA256,
            executable_verifier=trust_test_executable,
            runner=lambda _: AccessChkResult(0, ""),
        )


def clean_launch(
    *,
    arguments: tuple[str, ...] = ("--model", "candidate"),
    environment: tuple[tuple[str, str], ...] = (("PATH", r"C:\Tools"),),
) -> AgentProcessLaunch:
    """Return a launch fully outside the privileged boundary."""
    return AgentProcessLaunch(
        executable=r"C:\AgentRuntime\agent.exe",
        arguments=arguments,
        working_directory=PureWindowsPath(r"C:\AgentRuntime\work"),
        environment=environment,
    )


def complete_runner_environment(
    *,
    excluded_name: str = "AGENTBENCH_ORACLE_ROOT",
    excluded_value: str = "secret42",
    include_temp: bool = False,
) -> dict[str, str]:
    """Return the complete synthetic environment at the runner boundary."""
    source = {"PATH": r"C:\Tools"}
    if include_temp:
        source["TEMP"] = r"C:\AgentTemp"
    source[excluded_name] = excluded_value
    return source


@pytest.mark.parametrize(
    "factory",
    [
        lambda: AgentProcessLaunch(
            "agent.exe",
            (),
            PureWindowsPath(r"C:\AgentRuntime\work"),
            (),
        ),
        lambda: AgentProcessLaunch(
            "C:\\AgentRuntime\\agent.exe\x00",
            (),
            PureWindowsPath(r"C:\AgentRuntime\work"),
            (),
        ),
        lambda: clean_launch(arguments=("safe\nunsafe",)),
        lambda: AgentProcessLaunch(
            r"C:\AgentRuntime\agent.exe",
            (),
            PureWindowsPath("relative"),
            (),
        ),
        lambda: clean_launch(environment=(("BAD=NAME", "value"),)),
        lambda: clean_launch(environment=(("BAD\nNAME", "value"),)),
        lambda: clean_launch(environment=(("NAME", "bad\x00value"),)),
        lambda: clean_launch(
            environment=(("PATH", r"C:\Tools"), ("Path", r"C:\Other"))
        ),
        lambda: clean_launch(
            environment=cast("tuple[tuple[str, str], ...]", (("NAME",),))
        ),
    ],
)
def test_agent_launch_rejects_os_invalid_material(factory: object) -> None:
    """Executable, argv, cwd, and environment must be OS-safe and canonical."""
    with pytest.raises(
        IsolationError,
        match=IsolationReasonCode.INVALID_CONFIGURATION.value,
    ):
        cast("Callable[[], object]", factory)()


@pytest.mark.parametrize(
    ("encoded", "expected_issue"),
    [
        (
            "AGENTBENCH%5FORACLE%5FROOT",
            AgentProbeIssueCode.FORBIDDEN_ENVIRONMENT_NAME,
        ),
        (
            b"secret42".hex(),
            AgentProbeIssueCode.PRIVILEGED_ENVIRONMENT_VALUE,
        ),
        (
            base64.b64encode(b"secret42").decode("ascii").rstrip("="),
            AgentProbeIssueCode.PRIVILEGED_ENVIRONMENT_VALUE,
        ),
        (
            PRIVATE_PATH_SENTINEL.encode().hex(),
            AgentProbeIssueCode.PRIVILEGED_PATH,
        ),
        (
            base64.b64encode(PRIVATE_PATH_SENTINEL.encode())
            .decode("ascii")
            .rstrip("="),
            AgentProbeIssueCode.PRIVILEGED_PATH,
        ),
    ],
)
def test_agent_probe_inspects_encoded_excluded_material(
    encoded: str,
    expected_issue: AgentProbeIssueCode,
) -> None:
    """Excluded names, values, and paths cannot become encoded launch channels."""
    probe = probe_agent_process_launch(
        clean_launch(arguments=(f"--encoded={encoded}",)),
        configuration=isolation_configuration_from_mapping(valid_configuration()),
        runner_environment=complete_runner_environment(),
        allowed_environment_names=("PATH",),
    )
    assert expected_issue in probe.issues


def test_explicit_child_environment_does_not_inherit_privileged_values() -> None:
    """Only explicitly allowlisted variables cross into the exact child tuple."""
    source = complete_runner_environment(
        excluded_value=PRIVATE_PATH_SENTINEL,
        include_temp=True,
    )
    expected = (
        ("PATH", r"C:\Tools"),
        ("TEMP", r"C:\AgentTemp"),
    )
    assert build_agent_environment(source, allowed_names=("temp", "PATH")) == expected
    probe = probe_agent_process_launch(
        clean_launch(environment=expected),
        configuration=isolation_configuration_from_mapping(valid_configuration()),
        runner_environment=source,
        allowed_environment_names=("temp", "PATH"),
    )
    assert probe.passed


@pytest.mark.parametrize(
    "environment",
    [
        (),
        (("PATH", r"C:\Tools"),),
        (
            ("PATH", r"C:\Tools"),
            ("TEMP", r"C:\AgentTemp"),
            ("EXTRA", "value"),
        ),
        (("TEMP", r"C:\AgentTemp"), ("PATH", r"C:\Tools")),
        (("Path", r"C:\Tools"), ("TEMP", r"C:\AgentTemp")),
    ],
)
def test_agent_probe_requires_exact_child_environment(
    environment: tuple[tuple[str, str], ...],
) -> None:
    """Omitted, extra, reordered, or recased child environments fail closed."""
    with pytest.raises(
        IsolationError,
        match=IsolationReasonCode.INVALID_CONFIGURATION.value,
    ):
        probe_agent_process_launch(
            clean_launch(environment=environment),
            configuration=isolation_configuration_from_mapping(valid_configuration()),
            runner_environment=complete_runner_environment(include_temp=True),
            allowed_environment_names=("PATH", "TEMP"),
        )


def test_agent_process_probe_direct_invariants() -> None:
    """Direct verdict construction requires canonical unique enum issues."""
    canonical = (
        AgentProbeIssueCode.FORBIDDEN_ENVIRONMENT_NAME,
        AgentProbeIssueCode.PRIVILEGED_ENVIRONMENT_VALUE,
        AgentProbeIssueCode.PRIVILEGED_PATH,
    )
    assert AgentProcessProbe(()).passed
    assert AgentProcessProbe(canonical).issues == canonical
    for malformed in (
        (canonical[1], canonical[0], canonical[2]),
        (canonical[0], canonical[0]),
        cast("tuple[AgentProbeIssueCode, ...]", [canonical[0]]),
        cast("tuple[AgentProbeIssueCode, ...]", ("not-an-enum",)),
    ):
        with pytest.raises(
            IsolationError,
            match=IsolationReasonCode.INVALID_CONFIGURATION.value,
        ):
            AgentProcessProbe(malformed)


def test_agent_process_probe_passes_clean_launch_and_is_value_safe() -> None:
    """A clean prepared launch reports no private path, name, or value."""
    probe = probe_agent_process_launch(
        clean_launch(),
        configuration=isolation_configuration_from_mapping(valid_configuration()),
        runner_environment=complete_runner_environment(
            excluded_value="super-secret-value"
        ),
        allowed_environment_names=("PATH",),
    )
    assert probe.passed
    rendered = json.dumps(probe.to_safe_dict())
    assert PRIVATE_PATH_SENTINEL not in rendered
    assert "super-secret-value" not in rendered


def test_agent_process_probe_detects_names_embedded_and_normalized_values() -> None:
    """Secret substrings, URL encoding, and NFKC variants cannot bypass the probe."""
    launch = clean_launch(
        arguments=(
            "--name=AGENTBENCH%5FORACLE%5FROOT",
            (
                "--endpoint=https://example.test/?token="
                "prefix-%EF%BC%B3%EF%BC%A5%EF%BC%A3%EF%BC%B2"
                "%EF%BC%A5%EF%BC%B4%EF%BC%94%EF%BC%92-suffix"
            ),
            "--oracle=Q%3A%5Csealed-private%5Choldout%5Citem",
        ),
    )
    probe = probe_agent_process_launch(
        launch,
        configuration=isolation_configuration_from_mapping(valid_configuration()),
        runner_environment=complete_runner_environment(),
        allowed_environment_names=("PATH",),
    )
    assert set(probe.issues) == {
        AgentProbeIssueCode.FORBIDDEN_ENVIRONMENT_NAME,
        AgentProbeIssueCode.PRIVILEGED_ENVIRONMENT_VALUE,
        AgentProbeIssueCode.PRIVILEGED_PATH,
    }
    rendered = json.dumps(probe.to_safe_dict())
    assert "secret42" not in rendered
    assert PRIVATE_PATH_SENTINEL not in rendered


@pytest.mark.parametrize(
    ("encoded", "expected_issue"),
    [
        (
            (
                "%25EF%25BC%25B3%25EF%25BC%25A5%25EF%25BC%25A3"
                "%25EF%25BC%25B2%25EF%25BC%25A5%25EF%25BC%25B4"
                "%25EF%25BC%2594%25EF%25BC%2592"
            ),
            AgentProbeIssueCode.PRIVILEGED_ENVIRONMENT_VALUE,
        ),
        (
            "".join(f"\\u{ord(character):04x}" for character in "secret42"),
            AgentProbeIssueCode.PRIVILEGED_ENVIRONMENT_VALUE,
        ),
        (
            b"secret42".hex(),
            AgentProbeIssueCode.PRIVILEGED_ENVIRONMENT_VALUE,
        ),
        (
            base64.b64encode(b"secret42").decode("ascii"),
            AgentProbeIssueCode.PRIVILEGED_ENVIRONMENT_VALUE,
        ),
        (
            "".join(f"\\u{ord(character):04x}" for character in PRIVATE_PATH_SENTINEL),
            AgentProbeIssueCode.PRIVILEGED_PATH,
        ),
        (
            PRIVATE_PATH_SENTINEL.encode().hex(),
            AgentProbeIssueCode.PRIVILEGED_PATH,
        ),
        (
            base64.b64encode(PRIVATE_PATH_SENTINEL.encode()).decode("ascii"),
            AgentProbeIssueCode.PRIVILEGED_PATH,
        ),
    ],
)
def test_agent_process_probe_detects_reversible_encodings(
    encoded: str,
    expected_issue: AgentProbeIssueCode,
) -> None:
    """Nested URL, JSON escapes, hex, and base64 cannot conceal privilege."""
    probe = probe_agent_process_launch(
        clean_launch(arguments=(f"--encoded={encoded}",)),
        configuration=isolation_configuration_from_mapping(valid_configuration()),
        runner_environment=complete_runner_environment(),
        allowed_environment_names=("PATH",),
    )
    assert expected_issue in probe.issues
    rendered = json.dumps(probe.to_safe_dict())
    assert PRIVATE_PATH_SENTINEL not in rendered
    assert "secret42" not in rendered


def test_agent_process_probe_rejects_excessive_encoding_depth() -> None:
    """Encoding work is bounded and an over-nested launch fails closed."""
    encoded = "\uff33\uff25\uff23\uff32\uff25\uff34\uff14\uff12"
    for _ in range(9):
        encoded = quote(encoded, safe="")
    with pytest.raises(
        IsolationError,
        match=IsolationReasonCode.INVALID_CONFIGURATION.value,
    ):
        probe_agent_process_launch(
            clean_launch(arguments=(encoded,)),
            configuration=isolation_configuration_from_mapping(valid_configuration()),
            runner_environment=complete_runner_environment(),
            allowed_environment_names=("PATH",),
        )


@pytest.mark.parametrize(
    ("source", "allowed"),
    [
        ({}, ("PATH",)),
        ({"PATH": "one"}, ()),
        ({"PATH": "one", "Path": "two"}, ("PATH",)),
        ({"PATH": "one"}, ("PATH", "path")),
        ({"PATH": "one", "SECRET": "secret42"}, ("SECRET",)),
        ({"PATH": "one"}, ("TEMP",)),
        ({"BAD=NAME": "one"}, ("BAD=NAME",)),
        ({"BAD\nNAME": "one"}, ("BAD\nNAME",)),
        ({"PATH": "bad\x00value"}, ("PATH",)),
    ],
)
def test_agent_environment_rejects_invalid_or_duplicate_names(
    source: Mapping[str, str],
    allowed: tuple[str, ...],
) -> None:
    """Empty, secret, missing, invalid, or case-duplicate inputs fail closed."""
    with pytest.raises(IsolationError):
        build_agent_environment(source, allowed_names=allowed)


def test_agent_probe_requires_complete_canonical_six_resource_configuration() -> None:
    """Omitted, reordered, duplicate, or aliased resource inventory is impossible."""
    configuration = isolation_configuration_from_mapping(valid_configuration())
    resources = configuration.resources
    malformed = (
        resources[:-1],
        (resources[1], resources[0], *resources[2:]),
        (*resources[:-1], (resources[-1][0], resources[0][1])),
    )
    for candidate in malformed:
        with pytest.raises(IsolationError):
            IsolationConfiguration(configuration.accounts, tuple(candidate))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"configuration": object()},
        {"runner_environment": {}},
        {"allowed_environment_names": ()},
        {
            "runner_environment": {
                "PATH": r"C:\Tools",
                "Path": r"C:\Other",
                "AGENTBENCH_ORACLE_ROOT": "secret42",
            }
        },
        {"allowed_environment_names": ("AGENTBENCH_ORACLE_ROOT",)},
        {"allowed_environment_names": ("TEMP",)},
    ],
)
def test_agent_process_probe_rejects_invalid_boundaries(
    kwargs: Mapping[str, object],
) -> None:
    """Malformed or secret-relabeling runner boundaries cannot produce a pass."""
    values: dict[str, object] = {
        "configuration": isolation_configuration_from_mapping(valid_configuration()),
        "runner_environment": complete_runner_environment(),
        "allowed_environment_names": ("PATH",),
    }
    values.update(kwargs)
    with pytest.raises(IsolationError):
        probe_agent_process_launch(
            clean_launch(),
            configuration=cast("IsolationConfiguration", values["configuration"]),
            runner_environment=cast(
                "Mapping[str, str]",
                values["runner_environment"],
            ),
            allowed_environment_names=cast(
                "Sequence[str]",
                values["allowed_environment_names"],
            ),
        )
