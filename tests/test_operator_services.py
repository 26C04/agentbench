"""Concrete operator-service policy, key, and provenance boundaries."""
# ruff: noqa: D103, SLF001

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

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
    RunnerInputProvider,
    default_operator_service,
)
from agentbench.reporting import ReportError, ReportIssueCode

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from agentbench.policy import Environment


@dataclass(slots=True)
class _ProbeOnlyProvider:
    probe_calls: int = 0
    load_calls: int = 0

    def probe(self, config: Path, environment: Environment) -> None:
        del config, environment
        self.probe_calls += 1

    def load(self, plan: Path, environment: Environment) -> RunnerExecutionBundle:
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
        message = "unrelated environment keys must not be enumerated"
        raise AssertionError(message)

    def __len__(self) -> int:
        return 1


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


@pytest.mark.parametrize(
    "approval",
    [
        lambda _request: 1,
        lambda _request: "true",
        lambda _request: None,
    ],
)
def test_staging_requires_exact_external_boolean_approval(
    approval: Callable[[RunRequest], object],
    tmp_path: Path,
) -> None:
    provider = _ProbeOnlyProvider()
    service = RunnerExecutionService(
        provider=cast("RunnerInputProvider", provider),
        staging_approval=cast("Callable[[RunRequest], bool]", approval),
    )
    with pytest.raises(ReportError) as raised:
        service.execute(
            RunRequest(
                tmp_path / "plan.json",
                tmp_path / "output",
                OperatorEnvironment.STAGING,
            )
        )
    assert raised.value.reason_code is ReportIssueCode.SERVICE_UNAVAILABLE
    assert provider.load_calls == 0


def test_staging_approval_exception_is_stable_and_provider_is_not_called(
    tmp_path: Path,
) -> None:
    def fail_approval(_request: RunRequest) -> bool:
        message = "private-approval-detail"
        raise RuntimeError(message)

    provider = _ProbeOnlyProvider()
    service = RunnerExecutionService(
        provider=provider,
        staging_approval=fail_approval,
    )
    with pytest.raises(ReportError) as raised:
        service.execute(
            RunRequest(
                tmp_path / "plan.json",
                tmp_path / "output",
                OperatorEnvironment.STAGING,
            )
        )
    assert raised.value.reason_code is ReportIssueCode.SERVICE_UNAVAILABLE
    assert "private" not in str(raised.value)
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
