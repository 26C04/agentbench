"""Strict-model regressions for the versioned input envelope."""

import pytest
from pydantic import ValidationError

from agentbench.input_contract import (
    ContractErrorCode,
    InputEnvelopeV1,
    validate_contract,
)


def minimal_payload() -> dict[str, object]:
    """Return a minimal valid V1 payload."""
    return {
        "schema_version": 1,
        "document": {
            "customer_name": None,
            "order_no": None,
            "delivery_date": None,
            "items": [],
        },
    }


@pytest.mark.parametrize("version", [True, 1.0, "1", None])
def test_direct_envelope_model_does_not_coerce_version(version: object) -> None:
    """Strictness also holds when callers use the Pydantic model directly."""
    payload = minimal_payload()
    payload["schema_version"] = version

    with pytest.raises(ValidationError):
        InputEnvelopeV1.model_validate(payload)


def test_wrong_document_container_uses_invalid_type_code() -> None:
    """A non-object document is rejected without becoming an item-array error."""
    payload = minimal_payload()
    payload["document"] = []

    result = validate_contract(payload)

    assert tuple(issue.code for issue in result.issues) == (
        ContractErrorCode.INVALID_FIELD_TYPE,
    )
    assert result.issues[0].json_pointer == "/document"
