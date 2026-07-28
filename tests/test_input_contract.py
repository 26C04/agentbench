"""Pure-function tests for the versioned OCR-to-agent input contract."""

import json
from copy import deepcopy
from typing import cast

import pytest
from pydantic import ValidationError

from agentbench.input_contract import (
    ContractErrorCode,
    ContractIssue,
    InputEnvelopeV1,
    LineItem,
    OrderDocument,
    parse_contract_json,
    serialize_contract,
    validate_contract,
)


def valid_payload() -> dict[str, object]:
    """Return a neutral, complete version 1 payload."""
    return {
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


def document_of(payload: dict[str, object]) -> dict[str, object]:
    """Return the mutable document mapping from a test payload."""
    return cast("dict[str, object]", payload["document"])


def first_item_of(payload: dict[str, object]) -> dict[str, object]:
    """Return the first mutable line-item mapping from a test payload."""
    items = cast("list[object]", document_of(payload)["items"])
    return cast("dict[str, object]", items[0])


def issue_codes(payload: object) -> tuple[ContractErrorCode, ...]:
    """Return only the stable error-code projection of validation."""
    return tuple(issue.code for issue in validate_contract(payload).issues)


def test_supported_version_dispatches_to_v1_and_round_trips() -> None:
    """A supported payload preserves every JSON value through the model."""
    payload = valid_payload()

    result = validate_contract(payload)

    assert result.is_valid
    assert isinstance(result.envelope, InputEnvelopeV1)
    assert result.envelope.model_dump(mode="json") == payload
    assert json.loads(serialize_contract(result.envelope)) == payload


@pytest.mark.parametrize("version", [0, 2, -1, 999])
def test_unknown_integer_versions_are_rejected(version: int) -> None:
    """Integer versions without a registered dispatcher fail predictably."""
    payload = valid_payload()
    payload["schema_version"] = version

    result = validate_contract(payload)

    assert issue_codes(payload) == (ContractErrorCode.UNSUPPORTED_SCHEMA_VERSION,)
    assert result.issues[0].json_pointer == "/schema_version"


@pytest.mark.parametrize("version", [True, 1.0, "1", None])
def test_non_integer_versions_are_not_coerced(version: object) -> None:
    """Strict dispatch rejects values that merely resemble version 1."""
    payload = valid_payload()
    payload["schema_version"] = version

    assert issue_codes(payload) == (ContractErrorCode.INVALID_FIELD_TYPE,)


def test_missing_version_is_a_missing_field() -> None:
    """A missing dispatch key remains distinguishable from an unknown one."""
    payload = valid_payload()
    del payload["schema_version"]

    result = validate_contract(payload)

    assert issue_codes(payload) == (ContractErrorCode.MISSING_FIELD,)
    assert result.issues[0].json_pointer == "/schema_version"


def test_all_ocrbench_nullable_fields_are_accepted() -> None:
    """Every OCR field that can be unreadable accepts explicit null."""
    payload = {
        "schema_version": 1,
        "document": {
            "customer_name": None,
            "order_no": None,
            "delivery_date": None,
            "items": [
                {
                    "part_no": None,
                    "material": None,
                    "num_pieces": None,
                }
            ],
        },
    }

    result = validate_contract(payload)

    assert result.is_valid
    assert result.envelope is not None
    assert result.envelope.document == OrderDocument(
        customer_name=None,
        order_no=None,
        delivery_date=None,
        items=[LineItem(part_no=None, material=None, num_pieces=None)],
    )


def test_empty_items_are_valid_at_ingestion() -> None:
    """Incomplete OCR data remains representable for later abstention policy."""
    payload = valid_payload()
    document_of(payload)["items"] = []

    result = validate_contract(payload)

    assert result.is_valid
    assert result.envelope is not None
    assert result.envelope.document.items == []


@pytest.mark.parametrize(
    ("delivery_date", "is_valid"),
    [
        (None, True),
        ("2026-01-01", True),
        ("2028-02-29", True),
        ("9999-12-31", True),
        ("2026-02-29", False),
        ("2026-02-30", False),
        ("2026-13-01", False),
        ("2026-00-01", False),
        ("2026-7-01", False),
        ("2026/07/01", False),
        (" 2026-07-01", False),
        ("２０２６-０７-０１", False),
    ],
)
def test_delivery_date_boundary_table(
    delivery_date: object,
    *,
    is_valid: bool,
) -> None:
    """Date validation accepts only real, zero-padded ASCII ISO dates."""
    payload = valid_payload()
    document_of(payload)["delivery_date"] = delivery_date

    result = validate_contract(payload)

    assert result.is_valid is is_valid
    if not is_valid:
        assert issue_codes(payload) == (ContractErrorCode.INVALID_DELIVERY_DATE,)


@pytest.mark.parametrize(
    ("num_pieces", "is_valid"),
    [
        (None, True),
        (1, True),
        (2, True),
        (10**50, True),
        (0, False),
        (-1, False),
        (True, False),
        (1.0, False),
        ("1", False),
    ],
)
def test_num_pieces_boundary_table(
    num_pieces: object,
    *,
    is_valid: bool,
) -> None:
    """Quantity validation is nullable, positive, integral, and strict."""
    payload = valid_payload()
    first_item_of(payload)["num_pieces"] = num_pieces

    result = validate_contract(payload)

    assert result.is_valid is is_valid
    if not is_valid:
        assert issue_codes(payload) == (ContractErrorCode.INVALID_NUM_PIECES,)


@pytest.mark.parametrize(
    ("level", "path"),
    [
        ("envelope", "/unexpected"),
        ("document", "/document/unexpected"),
        ("item", "/document/items/0/unexpected"),
    ],
)
def test_extra_fields_are_rejected_at_every_model_level(
    level: str,
    path: str,
) -> None:
    """The whole nested contract rejects undeclared properties."""
    payload = valid_payload()
    if level == "envelope":
        payload["unexpected"] = "value"
    elif level == "document":
        document_of(payload)["unexpected"] = "value"
    else:
        first_item_of(payload)["unexpected"] = "value"

    result = validate_contract(payload)

    assert issue_codes(payload) == (ContractErrorCode.EXTRA_FIELD,)
    assert result.issues[0].json_pointer == path


@pytest.mark.parametrize(
    ("items", "path"),
    [
        (None, "/document/items"),
        ({}, "/document/items"),
        ("not-an-array", "/document/items"),
        ([None], "/document/items/0"),
        (["not-an-object"], "/document/items/0"),
    ],
)
def test_malformed_item_arrays_have_a_specific_error(
    items: object,
    path: str,
) -> None:
    """Container and element shape failures use one stable machine code."""
    payload = valid_payload()
    document_of(payload)["items"] = items

    result = validate_contract(payload)

    assert issue_codes(payload) == (ContractErrorCode.INVALID_ITEM_ARRAY,)
    assert result.issues[0].json_pointer == path


def test_missing_and_wrong_typed_item_fields_remain_distinct() -> None:
    """Shape errors do not erase useful leaf-level field categories."""
    missing = valid_payload()
    del first_item_of(missing)["part_no"]
    wrong_type = valid_payload()
    first_item_of(wrong_type)["part_no"] = 123

    assert issue_codes(missing) == (ContractErrorCode.MISSING_FIELD,)
    assert issue_codes(wrong_type) == (ContractErrorCode.INVALID_FIELD_TYPE,)


def test_multiple_errors_have_stable_path_order() -> None:
    """Issue ordering does not depend on input object key order."""
    payload = valid_payload()
    document = document_of(payload)
    document["z-extra"] = "last"
    document["a-extra"] = "first"
    document["delivery_date"] = "invalid"

    pointers = tuple(issue.json_pointer for issue in validate_contract(payload).issues)

    assert pointers == (
        "/document/a-extra",
        "/document/delivery_date",
        "/document/z-extra",
    )


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "{",
        "null",
        '{"schema_version":1,"schema_version":1,"document":{}}',
        '{"schema_version":NaN,"document":{}}',
    ],
)
def test_strict_json_failures_have_stable_codes(raw: str) -> None:
    """Syntax extensions and ambiguous duplicate keys are never repaired."""
    result = parse_contract_json(raw)

    expected = (
        ContractErrorCode.INVALID_ENVELOPE
        if raw == "null"
        else ContractErrorCode.INVALID_JSON
    )
    assert tuple(issue.code for issue in result.issues) == (expected,)


def test_error_mapping_is_a_service_concern_not_cli_formatting() -> None:
    """Callers can branch on enum codes without parsing rendered messages."""
    payload = deepcopy(valid_payload())
    first_item_of(payload)["num_pieces"] = 0

    result = validate_contract(payload)
    issue = result.issues[0]

    assert issue == ContractIssue(
        code=ContractErrorCode.INVALID_NUM_PIECES,
        path=("document", "items", 0, "num_pieces"),
    )
    assert issue.as_dict() == {
        "code": "invalid_num_pieces",
        "message": "num_pieces must be null or an integer greater than or equal to 1.",
        "path": "/document/items/0/num_pieces",
    }


def test_direct_models_are_strict_even_outside_dispatch_service() -> None:
    """The public Pydantic models themselves keep the transport boundary strict."""
    with pytest.raises(ValidationError):
        LineItem.model_validate(
            {"part_no": "PART-001", "material": "Steel", "num_pieces": "10"}
        )
