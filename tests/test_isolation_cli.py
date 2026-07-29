"""CLI tests for value-safe effective ACL verification."""

from __future__ import annotations

import json
from io import StringIO
from typing import TYPE_CHECKING

import pytest

from agentbench import cli
from agentbench.isolation import (
    AclCheck,
    AclVerificationReport,
    EffectiveAccess,
    IsolationError,
    IsolationReasonCode,
    IsolationResource,
    IsolationRole,
    acl_policy,
)

if TYPE_CHECKING:
    from pathlib import Path

PRIVATE_ACCOUNT = "SEALED-HOST\\SensitiveRunner"
PRIVATE_PATH = r"Q:\sensitive-final\holdout"
ACCESSCHK = r"C:\Approved Tools\accesschk.exe"
ACCESSCHK_SHA256 = "0" * 64


def config_payload() -> dict[str, object]:
    """Return one complete private-shaped verifier input."""
    return {
        "schema_version": 1,
        "accounts": {
            "runner": PRIVATE_ACCOUNT,
            "agent": "SEALED-HOST\\SensitiveAgent",
            "reviewer": "SEALED-HOST\\SensitiveReviewer",
        },
        "resources": {
            resource.value: (
                PRIVATE_PATH
                if resource is IsolationResource.HOLDOUT_PACKAGE
                else rf"Q:\sensitive-final\{resource.value}"
            )
            for resource in IsolationResource
        },
    }


def safe_report(*, passed: bool = True) -> AclVerificationReport:
    """Return one complete value-safe report for CLI wiring tests."""
    policy = acl_policy()
    checks: list[AclCheck] = []
    for resource in IsolationResource:
        for role in IsolationRole:
            expected = policy[resource][role]
            effective = expected
            if (
                not passed
                and resource is IsolationResource.HOLDOUT_PACKAGE
                and role is IsolationRole.RUNNER
            ):
                effective = EffectiveAccess(readable=False, writable=False)
            checks.append(
                AclCheck(
                    resource,
                    role,
                    expected,
                    effective,
                )
            )
    return AclVerificationReport(tuple(checks))


def test_verify_acl_cli_emits_safe_json_and_passes_executable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The CLI passes private config inward but never serializes its values."""
    config = tmp_path / "private.json"
    config.write_text(json.dumps(config_payload()), encoding="utf-8")
    observed: dict[str, object] = {}

    def fake_verify(
        configuration: object,
        *,
        accesschk_executable: str,
        accesschk_sha256: str,
    ) -> AclVerificationReport:
        observed["configuration"] = configuration
        observed["accesschk_executable"] = accesschk_executable
        observed["accesschk_sha256"] = accesschk_sha256
        return safe_report()

    monkeypatch.setattr(cli, "verify_effective_access", fake_verify)
    stdout = StringIO()
    stderr = StringIO()
    exit_code = cli.main(
        [
            "isolation",
            "verify-acl",
            "--config",
            str(config),
            "--accesschk",
            ACCESSCHK,
            "--accesschk-sha256",
            ACCESSCHK_SHA256,
        ],
        stdout=stdout,
        stderr=stderr,
    )
    assert exit_code == 0
    assert observed["accesschk_executable"] == ACCESSCHK
    assert observed["accesschk_sha256"] == ACCESSCHK_SHA256
    rendered = stdout.getvalue()
    assert json.loads(rendered)["passed"] is True
    assert PRIVATE_ACCOUNT not in rendered
    assert PRIVATE_PATH not in rendered
    assert stderr.getvalue() == ""


def test_verify_acl_cli_distinguishes_mismatch_and_safe_tool_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Policy mismatch is exit 2; a tool failure is safe exit 1."""
    config = tmp_path / "private.json"
    config.write_text(json.dumps(config_payload()), encoding="utf-8")
    output = StringIO()

    def mismatch(*args: object, **kwargs: object) -> AclVerificationReport:
        del args, kwargs
        return safe_report(passed=False)

    monkeypatch.setattr(cli, "verify_effective_access", mismatch)
    assert (
        cli.main(
            [
                "isolation",
                "verify-acl",
                "--config",
                str(config),
                "--accesschk",
                ACCESSCHK,
                "--accesschk-sha256",
                ACCESSCHK_SHA256,
            ],
            stdout=output,
            stderr=StringIO(),
        )
        == 2
    )
    assert json.loads(output.getvalue())["passed"] is False

    def fail(*args: object, **kwargs: object) -> AclVerificationReport:
        del args, kwargs
        raise IsolationError(IsolationReasonCode.ACCESSCHK_FAILED)

    monkeypatch.setattr(cli, "verify_effective_access", fail)
    output = StringIO()
    assert (
        cli.main(
            [
                "isolation",
                "verify-acl",
                "--config",
                str(config),
                "--accesschk",
                ACCESSCHK,
                "--accesschk-sha256",
                ACCESSCHK_SHA256,
            ],
            stdout=output,
            stderr=StringIO(),
        )
        == 1
    )
    rendered = output.getvalue()
    assert json.loads(rendered)["error"] == "isolation.accesschk_failed"
    assert PRIVATE_ACCOUNT not in rendered
    assert PRIVATE_PATH not in rendered


def test_verify_acl_cli_hides_missing_input_path(tmp_path: Path) -> None:
    """An inaccessible config returns only a generic stderr message."""
    missing = tmp_path / "private-path-sentinel.json"
    stdout = StringIO()
    stderr = StringIO()
    assert (
        cli.main(
            [
                "isolation",
                "verify-acl",
                "--config",
                str(missing),
                "--accesschk",
                ACCESSCHK,
                "--accesschk-sha256",
                ACCESSCHK_SHA256,
            ],
            stdout=stdout,
            stderr=stderr,
        )
        == 1
    )
    assert stdout.getvalue() == ""
    assert str(missing) not in stderr.getvalue()


def test_verify_acl_help_requires_pinned_executable_identity(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Operator help exposes both absolute tool path and pinned SHA-256."""
    with pytest.raises(SystemExit) as raised:
        cli.build_parser().parse_args(["isolation", "verify-acl", "--help"])
    assert raised.value.code == 0
    rendered = capsys.readouterr().out
    assert "--accesschk ACCESSCHK" in rendered
    assert "--accesschk-sha256 ACCESSCHK_SHA256" in rendered
