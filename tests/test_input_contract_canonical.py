"""Canonical contract serialization regressions."""

from agentbench.input_contract import parse_contract_json, serialize_contract

CANONICAL_PAYLOAD = (
    '{"document":{"customer_name":"Example Manufacturing",'
    '"delivery_date":"2026-08-01","items":[{"material":"Steel",'
    '"num_pieces":10,"part_no":"PART-001"}],"order_no":"PO-1001"},'
    '"schema_version":1}'
)


def test_canonical_serialization_has_stable_key_order_and_spacing() -> None:
    """Accepted payloads serialize to one byte-stable compact representation."""
    noncanonical = """
    {
      "schema_version": 1,
      "document": {
        "items": [
          {
            "num_pieces": 10,
            "part_no": "PART-001",
            "material": "Steel"
          }
        ],
        "delivery_date": "2026-08-01",
        "order_no": "PO-1001",
        "customer_name": "Example Manufacturing"
      }
    }
    """
    result = parse_contract_json(noncanonical)

    assert result.envelope is not None
    assert serialize_contract(result.envelope) == CANONICAL_PAYLOAD


def test_canonical_serialization_is_idempotent() -> None:
    """Parsing canonical output and serializing it again changes no bytes."""
    result = parse_contract_json(CANONICAL_PAYLOAD)

    assert result.envelope is not None
    assert serialize_contract(result.envelope) == CANONICAL_PAYLOAD
