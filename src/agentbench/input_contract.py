"""Versioned, transport-neutral OCR-to-agent input contract.

The models in this module intentionally mirror OCRBench's public order-document
semantics without importing OCRBench. Validation is strict: JSON values are
not coerced, unknown fields are rejected, and envelope versions are dispatched
before a version-specific model is selected.
"""

import json
import re
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from hashlib import sha256
from importlib.resources import files
from typing import Annotated, Literal, NoReturn, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from pydantic_core import ErrorDetails, PydanticCustomError

type JsonScalar = str | int | float | bool | None
type JsonValue = JsonScalar | list[JsonValue] | dict[str, JsonValue]
type ContractPathPart = str | int

SCHEMA_VERSION_V1 = 1
SUPPORTED_SCHEMA_VERSIONS = frozenset({SCHEMA_VERSION_V1})
SCHEMA_FILENAME = "ocr-agent-input-v1.schema.json"
SCHEMA_HASH_FILENAME = f"{SCHEMA_FILENAME}.sha256"

_ISO_DATE_PATTERN = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
_SCHEMA_PACKAGE = "agentbench.schemas"
_DELIVERY_DATE_ERROR_TYPE = "contract_delivery_date"
_DELIVERY_DATE_FORMAT_MESSAGE = "delivery_date must use YYYY-MM-DD format"
_DELIVERY_DATE_CALENDAR_MESSAGE = "delivery_date must be a real calendar date"
_SCHEMA_VERSION_ERROR_TYPE = "contract_schema_version"
_SCHEMA_VERSION_TYPE_MESSAGE = "schema_version must be an integer"


class _StrictJsonError(ValueError):
    """An intentionally detail-free failure from the strict JSON decoder."""


class _StrictContractModel(BaseModel):
    """Shared strict configuration for every model at the JSON boundary."""

    model_config = ConfigDict(extra="forbid", strict=True)


class LineItem(_StrictContractModel):
    """One OCR-extracted line item, preserving unreadable values as ``None``."""

    part_no: str | None
    material: str | None
    num_pieces: Annotated[int, Field(ge=1)] | None


class OrderDocument(_StrictContractModel):
    """One OCR-extracted order document."""

    customer_name: str | None
    order_no: str | None
    delivery_date: Annotated[
        str | None,
        Field(json_schema_extra={"format": "date"}),
    ]
    items: list[LineItem]

    @field_validator("delivery_date")
    @classmethod
    def validate_delivery_date(cls, value: str | None) -> str | None:
        """Accept only real Gregorian dates in canonical ISO form."""
        if value is None:
            return None
        if _ISO_DATE_PATTERN.fullmatch(value) is None:
            raise PydanticCustomError(
                _DELIVERY_DATE_ERROR_TYPE,
                _DELIVERY_DATE_FORMAT_MESSAGE,
            )
        try:
            date.fromisoformat(value)
        except ValueError as error:
            raise PydanticCustomError(
                _DELIVERY_DATE_ERROR_TYPE,
                _DELIVERY_DATE_CALENDAR_MESSAGE,
            ) from error
        return value


class InputEnvelopeV1(_StrictContractModel):
    """Version 1 envelope accepted at the OCR-to-agent boundary."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        json_schema_extra={
            "$id": "urn:agentbench:ocr-agent-input:1",
            "$schema": "https://json-schema.org/draft/2020-12/schema",
        },
    )

    schema_version: Literal[1]
    document: OrderDocument

    @field_validator("schema_version", mode="before")
    @classmethod
    def validate_schema_version(cls, value: object) -> object:
        """Reject booleans and other values that merely equal integer one."""
        if type(value) is not int:
            raise PydanticCustomError(
                _SCHEMA_VERSION_ERROR_TYPE,
                _SCHEMA_VERSION_TYPE_MESSAGE,
            )
        return value


type InputEnvelope = InputEnvelopeV1


class ContractErrorCode(StrEnum):
    """Stable machine-readable categories returned by contract validation."""

    INVALID_JSON = "invalid_json"
    INVALID_ENVELOPE = "invalid_envelope"
    UNSUPPORTED_SCHEMA_VERSION = "unsupported_schema_version"
    MISSING_FIELD = "missing_field"
    EXTRA_FIELD = "extra_field"
    INVALID_FIELD_TYPE = "invalid_field_type"
    INVALID_DELIVERY_DATE = "invalid_delivery_date"
    INVALID_NUM_PIECES = "invalid_num_pieces"
    INVALID_ITEM_ARRAY = "invalid_item_array"


_ERROR_MESSAGES: dict[ContractErrorCode, str] = {
    ContractErrorCode.INVALID_JSON: "Input is not valid JSON.",
    ContractErrorCode.INVALID_ENVELOPE: "The contract envelope must be a JSON object.",
    ContractErrorCode.UNSUPPORTED_SCHEMA_VERSION: (
        "The schema version is not supported."
    ),
    ContractErrorCode.MISSING_FIELD: "A required field is missing.",
    ContractErrorCode.EXTRA_FIELD: "Extra fields are not permitted.",
    ContractErrorCode.INVALID_FIELD_TYPE: "A field has an invalid JSON type.",
    ContractErrorCode.INVALID_DELIVERY_DATE: (
        "delivery_date must be a real date in YYYY-MM-DD form."
    ),
    ContractErrorCode.INVALID_NUM_PIECES: (
        "num_pieces must be null or an integer greater than or equal to 1."
    ),
    ContractErrorCode.INVALID_ITEM_ARRAY: (
        "items must be an array of line-item objects."
    ),
}


@dataclass(frozen=True, slots=True)
class ContractIssue:
    """One deterministic validation issue."""

    code: ContractErrorCode
    path: tuple[ContractPathPart, ...]

    @property
    def message(self) -> str:
        """Return a stable, non-input-reflecting description."""
        return _ERROR_MESSAGES[self.code]

    @property
    def json_pointer(self) -> str:
        """Return the issue path as an RFC 6901 JSON Pointer."""
        return "".join(
            f"/{str(part).replace('~', '~0').replace('/', '~1')}" for part in self.path
        )

    def as_dict(self) -> dict[str, str]:
        """Return the issue's machine-readable representation."""
        return {
            "code": self.code.value,
            "message": self.message,
            "path": self.json_pointer,
        }


@dataclass(frozen=True, slots=True)
class ContractValidationResult:
    """Outcome of version dispatch and strict contract validation."""

    envelope: InputEnvelope | None
    issues: tuple[ContractIssue, ...]

    @property
    def is_valid(self) -> bool:
        """Return whether validation produced a usable envelope."""
        return self.envelope is not None and not self.issues

    def as_dict(self) -> dict[str, JsonValue]:
        """Return a deterministic JSON-ready result for API or CLI callers."""
        return {
            "errors": [
                cast("dict[str, JsonValue]", issue.as_dict()) for issue in self.issues
            ],
            "schema_version": (
                self.envelope.schema_version if self.envelope is not None else None
            ),
            "valid": self.is_valid,
        }


def validate_contract(payload: object) -> ContractValidationResult:
    """Dispatch and validate an already-decoded contract payload."""
    if not isinstance(payload, dict):
        return _failure(ContractErrorCode.INVALID_ENVELOPE)

    if "schema_version" in payload:
        schema_version = payload["schema_version"]
        if type(schema_version) is not int:
            return _failure(
                ContractErrorCode.INVALID_FIELD_TYPE,
                ("schema_version",),
            )
        if schema_version not in SUPPORTED_SCHEMA_VERSIONS:
            return _failure(
                ContractErrorCode.UNSUPPORTED_SCHEMA_VERSION,
                ("schema_version",),
            )

    try:
        envelope = InputEnvelopeV1.model_validate(payload)
    except ValidationError as error:
        issues = tuple(
            sorted(
                (_issue_from_pydantic(detail) for detail in error.errors()),
                key=lambda issue: (issue.json_pointer, issue.code.value),
            )
        )
        return ContractValidationResult(envelope=None, issues=issues)

    return ContractValidationResult(envelope=envelope, issues=())


def parse_contract_json(raw: str | bytes | bytearray) -> ContractValidationResult:
    """Parse strict JSON and validate the versioned contract."""
    try:
        decoded = cast(
            "object",
            json.loads(
                raw,
                object_pairs_hook=_reject_duplicate_keys,
                parse_constant=_reject_non_json_constant,
            ),
        )
    except json.JSONDecodeError, UnicodeDecodeError, ValueError:
        return _failure(ContractErrorCode.INVALID_JSON)
    return validate_contract(decoded)


def serialize_contract(envelope: InputEnvelope) -> str:
    """Serialize an accepted envelope to canonical, compact JSON."""
    return json.dumps(
        envelope.model_dump(mode="json"),
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def input_contract_json_schema() -> dict[str, JsonValue]:
    """Return the runtime-generated JSON Schema for envelope version 1."""
    return cast("dict[str, JsonValue]", InputEnvelopeV1.model_json_schema())


def canonical_schema_text(schema: JsonValue | None = None) -> str:
    """Return the canonical checked-in representation of a JSON Schema."""
    value = input_contract_json_schema() if schema is None else schema
    return (
        json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


def schema_sha256(schema_text: str | None = None) -> str:
    """Return the SHA-256 digest of canonical UTF-8 schema bytes."""
    text = canonical_schema_text() if schema_text is None else schema_text
    return sha256(text.encode("utf-8")).hexdigest()


def verify_checked_in_schema() -> bool:
    """Return whether the packaged schema and hash match runtime generation."""
    schema_resource = files(_SCHEMA_PACKAGE).joinpath(SCHEMA_FILENAME)
    hash_resource = files(_SCHEMA_PACKAGE).joinpath(SCHEMA_HASH_FILENAME)
    checked_in_text = schema_resource.read_text(encoding="utf-8")
    checked_in_hash = hash_resource.read_text(encoding="ascii").strip()
    return (
        checked_in_text == canonical_schema_text()
        and checked_in_hash == schema_sha256(checked_in_text)
    )


def _failure(
    code: ContractErrorCode,
    path: tuple[ContractPathPart, ...] = (),
) -> ContractValidationResult:
    """Build a one-issue validation failure."""
    return ContractValidationResult(
        envelope=None,
        issues=(ContractIssue(code=code, path=path),),
    )


def _issue_from_pydantic(detail: ErrorDetails) -> ContractIssue:
    """Map a Pydantic error to the stable public contract taxonomy."""
    error_type = detail["type"]
    location = tuple(part for part in detail["loc"] if isinstance(part, (str, int)))

    if error_type == "missing":
        code = ContractErrorCode.MISSING_FIELD
    elif error_type == "extra_forbidden":
        code = ContractErrorCode.EXTRA_FIELD
    elif location == ("schema_version",) and error_type == "literal_error":
        code = ContractErrorCode.UNSUPPORTED_SCHEMA_VERSION
    elif location and location[-1] == "delivery_date":
        code = ContractErrorCode.INVALID_DELIVERY_DATE
    elif location and location[-1] == "num_pieces":
        code = ContractErrorCode.INVALID_NUM_PIECES
    elif _is_item_array_structure_error(location, error_type):
        code = ContractErrorCode.INVALID_ITEM_ARRAY
    elif not location and error_type == "model_type":
        code = ContractErrorCode.INVALID_ENVELOPE
    else:
        code = ContractErrorCode.INVALID_FIELD_TYPE

    return ContractIssue(code=code, path=location)


def _is_item_array_structure_error(
    location: tuple[ContractPathPart, ...],
    error_type: str,
) -> bool:
    """Return whether an error describes the item container or an item object."""
    try:
        items_index = location.index("items")
    except ValueError:
        return False
    if error_type == "list_type":
        return True
    return (
        len(location) == items_index + 2
        and isinstance(location[-1], int)
        and error_type in {"dict_type", "model_attributes_type", "model_type"}
    )


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject duplicate object members instead of silently keeping the last."""
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise _StrictJsonError
        result[key] = value
    return result


def _reject_non_json_constant(_value: str) -> NoReturn:
    """Reject JavaScript constants accepted by Python's permissive decoder."""
    raise _StrictJsonError
