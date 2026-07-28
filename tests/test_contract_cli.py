"""Tests for the ``agentbench contract validate`` command."""

import json
from io import StringIO
from typing import TYPE_CHECKING, cast

from agentbench.cli import main

if TYPE_CHECKING:
    from pathlib import Path

_VALIDATION_FAILED = 2


def valid_json() -> str:
    """Return one complete neutral contract payload."""
    return json.dumps(
        {
            "schema_version": 1,
            "document": {
                "customer_name": "Example Manufacturing",
                "order_no": "PO-1001",
                "delivery_date": "2026-08-01",
                "items": [
                    {
                        "part_no": "PART-001",
                        "material": "Steel",
                        "num_pieces": 10,
                    }
                ],
            },
        }
    )


def parse_output(output: StringIO) -> dict[str, object]:
    """Decode one machine-readable CLI result."""
    return cast("dict[str, object]", json.loads(output.getvalue()))


def test_contract_validate_reads_stdin_by_default() -> None:
    """A valid standard-input contract returns success and structured JSON."""
    stdout = StringIO()
    stderr = StringIO()

    exit_code = main(
        ["contract", "validate"],
        stdin=StringIO(valid_json()),
        stdout=stdout,
        stderr=stderr,
    )

    assert exit_code == 0
    assert parse_output(stdout) == {
        "errors": [],
        "schema_version": 1,
        "valid": True,
    }
    assert stderr.getvalue() == ""


def test_contract_validate_reports_stable_machine_error() -> None:
    """Contract rejection is distinct from invocation or file-read failure."""
    stdout = StringIO()

    exit_code = main(
        ["contract", "validate", "-"],
        stdin=StringIO('{"schema_version":2,"document":{}}'),
        stdout=stdout,
        stderr=StringIO(),
    )

    result = parse_output(stdout)
    errors = cast("list[dict[str, object]]", result["errors"])
    assert exit_code == _VALIDATION_FAILED
    assert result["valid"] is False
    assert errors[0]["code"] == "unsupported_schema_version"
    assert errors[0]["path"] == "/schema_version"


def test_contract_validate_reads_utf8_file(tmp_path: Path) -> None:
    """The positional argument accepts a UTF-8 JSON file."""
    input_path = tmp_path / "contract.json"
    input_path.write_text(valid_json(), encoding="utf-8")
    stdout = StringIO()

    exit_code = main(
        ["contract", "validate", str(input_path)],
        stdout=stdout,
        stderr=StringIO(),
    )

    assert exit_code == 0
    assert parse_output(stdout)["valid"] is True


def test_contract_validate_file_read_failure_uses_exit_one(
    tmp_path: Path,
) -> None:
    """Unreadable input is not mislabeled as a contract validation error."""
    missing_path = tmp_path / "missing.json"
    stdout = StringIO()
    stderr = StringIO()

    exit_code = main(
        ["contract", "validate", str(missing_path)],
        stdout=stdout,
        stderr=stderr,
    )

    assert exit_code == 1
    assert stdout.getvalue() == ""
    assert stderr.getvalue().startswith("agentbench: cannot read contract input:")
