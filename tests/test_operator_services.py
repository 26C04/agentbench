"""Concrete operator-service policy, key, and provenance boundaries."""
# ruff: noqa: D103, SLF001

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from agentbench import operator_services
from agentbench.operator_cli import (
    OperatorEnvironment,
    OperatorResponse,
    RunRequest,
    SmokeRequest,
)
from agentbench.operator_services import (
    RunnerExecutionBundle,
    RunnerExecutionService,
    VerifiedInputSnapshot,
    default_operator_service,
)
from agentbench.reporting import ReportError, ReportIssueCode

if TYPE_CHECKING:
    from pathlib import Path
    from typing import BinaryIO

    from agentbench.policy import Environment


@dataclass(slots=True)
class _ProbeOnlyProvider:
    probe_calls: int = 0
    load_calls: int = 0

    def probe(
        self,
        config: VerifiedInputSnapshot,
        environment: Environment,
    ) -> None:
        assert config.content == b"{}"
        del environment
        self.probe_calls += 1

    def load(
        self,
        plan: VerifiedInputSnapshot,
        environment: Environment,
    ) -> RunnerExecutionBundle:
        del plan, environment
        self.load_calls += 1
        message = "load must not be reached"
        raise AssertionError(message)


class _CountingEnvironment(Mapping[str, str]):
    def __init__(self, value: str) -> None:
        self.value = value
        self.reads = 0

    def __getitem__(self, key: str) -> str:
        assert key == "AGENTBENCH_CAMPAIGN_KEY_HEX"
        self.reads += 1
        return self.value

    def __iter__(self) -> Iterator[str]:
        yield "AGENTBENCH_CAMPAIGN_KEY_HEX"

    def __len__(self) -> int:
        return 1


class _MalformedEnvironment(Mapping[str, str]):
    def __getitem__(self, key: str) -> str:
        del key
        return "private-environment-value"

    def __iter__(self) -> Iterator[str]:
        yield 7  # type: ignore[misc]

    def __len__(self) -> int:
        return 1


def test_malformed_actual_environment_is_stably_rejected() -> None:
    with pytest.raises(ReportError) as raised:
        RunnerExecutionService(process_environment=_MalformedEnvironment())
    assert raised.value.reason_code is ReportIssueCode.INVALID_INPUT
    assert "private-environment-value" not in str(raised.value)


def test_snapshot_and_actual_environment_values_are_not_repr_channels() -> None:
    private_value = "credential-sentinel"
    content = private_value.encode()
    snapshot = VerifiedInputSnapshot(
        content=content,
        sha256=hashlib.sha256(content).hexdigest(),
    )
    service = RunnerExecutionService(
        process_environment={"PRIVATE_TOKEN": private_value}
    )

    assert private_value not in repr(snapshot)
    assert snapshot.sha256 not in repr(snapshot)
    assert private_value not in repr(service)


@pytest.mark.parametrize(
    "encoded",
    [
        "a" * 62,
        "a" * 66,
        "A" * 64,
        "g" * 64,
        "a" * 63,
    ],
)
def test_campaign_key_requires_exact_lowercase_32_byte_hex(encoded: str) -> None:
    service = default_operator_service(
        process_environment={"AGENTBENCH_CAMPAIGN_KEY_HEX": encoded}
    )
    assert service.anonymizer is None


def test_campaign_key_is_snapshotted_once_and_uses_t15_hmac() -> None:
    environment = _CountingEnvironment("a" * 64)
    service = default_operator_service(process_environment=environment)

    assert environment.reads == 1
    assert service.anonymizer is not None
    token = service.anonymizer.anonymize(
        namespace="campaign",
        identifier="campaign-private",
    )
    assert token.startswith("anon-")
    assert token == service.anonymizer.anonymize(
        namespace="campaign",
        identifier="campaign-private",
    )


def test_unknown_optional_measurement_reason_is_not_a_string_channel() -> None:
    private_reason = "credential-shaped-safe-identifier"
    with pytest.raises(ReportError) as raised:
        operator_services._measurement_availability(
            [
                {
                    "available": False,
                    "measurement": "retries",
                    "reason_code": private_reason,
                },
                {
                    "available": False,
                    "measurement": "steps",
                    "reason_code": "not_recorded",
                },
                {
                    "available": False,
                    "measurement": "token_usage",
                    "reason_code": "provider_not_reported",
                },
            ]
        )
    assert raised.value.reason_code is ReportIssueCode.INVALID_INPUT
    assert private_reason not in str(raised.value)


def test_smoke_is_probe_only_and_never_loads_or_mutates(tmp_path: Path) -> None:
    config = tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")
    provider = _ProbeOnlyProvider()
    response = RunnerExecutionService(provider=provider).execute(
        SmokeRequest(config, OperatorEnvironment.BENCHMARK)
    )

    assert isinstance(response, OperatorResponse)
    assert '"read_only":true' in response.content
    assert provider.probe_calls == 1
    assert provider.load_calls == 0


def test_staging_requires_external_approval_before_provider_load(
    tmp_path: Path,
) -> None:
    provider = _ProbeOnlyProvider()
    with pytest.raises(ReportError) as raised:
        RunnerExecutionService(provider=provider).execute(
            RunRequest(
                tmp_path / "plan.json",
                tmp_path / "output",
                OperatorEnvironment.STAGING,
            )
        )
    assert raised.value.reason_code is ReportIssueCode.SERVICE_UNAVAILABLE
    assert provider.load_calls == 0


def test_smoke_rejects_hard_linked_config_before_provider(
    tmp_path: Path,
) -> None:
    config = tmp_path / "config.json"
    alias = tmp_path / "config-alias.json"
    config.write_text("{}", encoding="utf-8")
    try:
        os.link(config, alias)
    except OSError:
        pytest.skip("hard-link creation is unavailable")
    provider = _ProbeOnlyProvider()
    with pytest.raises(ReportError) as raised:
        RunnerExecutionService(provider=provider).execute(
            SmokeRequest(alias, OperatorEnvironment.BENCHMARK)
        )
    assert raised.value.reason_code is ReportIssueCode.INPUT_OUTPUT_FAILED
    assert provider.probe_calls == 0


def test_smoke_rejects_same_size_in_place_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = tmp_path / "config.json"
    config.write_bytes(b"{}")
    provider = _ProbeOnlyProvider()
    real_read = operator_services._read_bounded_input
    read_count = 0

    def mutating_read(stream: BinaryIO) -> bytes:
        nonlocal read_count
        content = real_read(stream)
        read_count += 1
        if read_count == 1:
            with config.open("r+b") as writer:
                writer.write(b"[]")
                writer.flush()
                os.fsync(writer.fileno())
        return content

    monkeypatch.setattr(
        operator_services,
        "_read_bounded_input",
        mutating_read,
    )
    with pytest.raises(ReportError) as raised:
        RunnerExecutionService(provider=provider).execute(
            SmokeRequest(config, OperatorEnvironment.BENCHMARK)
        )

    assert raised.value.reason_code is ReportIssueCode.INPUT_OUTPUT_FAILED
    assert provider.probe_calls == 0
    assert read_count == 2


def test_smoke_accepts_windows_fstat_path_ctime_difference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = tmp_path / "config.json"
    config.write_bytes(b"{}")
    provider = _ProbeOnlyProvider()
    real_fstat = os.fstat
    path_ctime_ns = config.stat(follow_symlinks=False).st_ctime_ns
    handle_ctime_ns = path_ctime_ns + 1_000_000

    def windows_fstat(fd: int) -> SimpleNamespace:
        result = real_fstat(fd)
        return SimpleNamespace(
            st_mode=result.st_mode,
            st_nlink=result.st_nlink,
            st_dev=result.st_dev,
            st_ino=result.st_ino,
            st_size=result.st_size,
            st_mtime_ns=result.st_mtime_ns,
            st_ctime_ns=handle_ctime_ns,
        )

    monkeypatch.setattr(
        os,
        "fstat",
        windows_fstat,
    )
    response = RunnerExecutionService(provider=provider).execute(
        SmokeRequest(config, OperatorEnvironment.BENCHMARK)
    )

    assert isinstance(response, OperatorResponse)
    assert '"read_only":true' in response.content
    assert handle_ctime_ns != path_ctime_ns
    assert provider.probe_calls == 1
    assert provider.load_calls == 0


def test_production_run_is_always_fail_closed_before_provider(tmp_path: Path) -> None:
    provider = _ProbeOnlyProvider()
    with pytest.raises(ReportError) as raised:
        RunnerExecutionService(provider=provider).execute(
            RunRequest(
                tmp_path / "plan.json",
                tmp_path / "output",
                OperatorEnvironment.PRODUCTION,
            )
        )
    assert raised.value.reason_code is ReportIssueCode.SERVICE_UNAVAILABLE
    assert provider.load_calls == 0
