"""Golden-schema, hash, and runtime/schema parity tests."""

import json
from hashlib import sha256
from pathlib import Path
from typing import TypedDict, cast

import pytest
from jsonschema import Draft202012Validator, FormatChecker

from agentbench.input_contract import (
    SCHEMA_FILENAME,
    SCHEMA_HASH_FILENAME,
    canonical_schema_text,
    input_contract_json_schema,
    parse_contract_json,
    schema_sha256,
    verify_checked_in_schema,
)

FIXTURES = Path(__file__).parent / "fixtures" / "contracts"
SCHEMAS = Path(__file__).parents[1] / "src" / "agentbench" / "schemas"
SHA256_HEX_LENGTH = 64


class ParityCase(TypedDict):
    """One neutral fixture and its expected acceptance result."""

    file: str
    valid: bool


class ParityManifest(TypedDict):
    """Shape of the checked-in parity fixture index."""

    cases: list[ParityCase]


def load_json(path: Path) -> object:
    """Read a neutral JSON fixture without importing sibling project models."""
    return json.loads(path.read_text(encoding="utf-8"))


def parity_cases() -> list[ParityCase]:
    """Return typed cases from the neutral fixture manifest."""
    manifest = cast(
        "ParityManifest",
        load_json(FIXTURES / "parity-cases.json"),
    )
    return manifest["cases"]


def test_generated_schema_is_canonical_and_matches_golden_file() -> None:
    """Runtime generation and the canonical wire artifact are byte-identical."""
    checked_in = (SCHEMAS / SCHEMA_FILENAME).read_text(encoding="utf-8")

    assert checked_in == canonical_schema_text()
    assert json.loads(checked_in) == input_contract_json_schema()
    assert verify_checked_in_schema()


def test_schema_hash_covers_exact_checked_in_utf8_bytes() -> None:
    """The visible digest changes whenever canonical schema bytes change."""
    checked_in_bytes = (SCHEMAS / SCHEMA_FILENAME).read_bytes()
    checked_in_hash = (
        (SCHEMAS / SCHEMA_HASH_FILENAME).read_text(encoding="ascii").strip()
    )

    assert checked_in_hash == sha256(checked_in_bytes).hexdigest()
    assert checked_in_hash == schema_sha256(checked_in_bytes.decode("utf-8"))
    assert len(checked_in_hash) == SHA256_HEX_LENGTH


@pytest.mark.parametrize(
    "case",
    parity_cases(),
    ids=lambda case: cast("ParityCase", case)["file"],
)
def test_runtime_and_checked_in_json_schema_agree_on_neutral_fixtures(
    case: ParityCase,
) -> None:
    """Both validators make the same decision for every shared fixture."""
    fixture_path = FIXTURES / case["file"]
    raw = fixture_path.read_text(encoding="utf-8")
    payload = load_json(fixture_path)
    checked_in_schema = cast(
        "dict[str, object]",
        load_json(SCHEMAS / SCHEMA_FILENAME),
    )
    validator = Draft202012Validator(
        checked_in_schema,
        format_checker=FormatChecker(),
    )

    runtime_valid = parse_contract_json(raw).is_valid
    schema_valid = not tuple(validator.iter_errors(payload))

    assert runtime_valid is case["valid"]
    assert schema_valid is case["valid"]
