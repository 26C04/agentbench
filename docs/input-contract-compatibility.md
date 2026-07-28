# OCR-to-Agent Input Contract

AgentBench accepts OCR output through a transport-neutral JSON envelope. The
checked-in schema is the authoritative wire artifact:

- `src/agentbench/schemas/ocr-agent-input-v1.schema.json`
- `src/agentbench/schemas/ocr-agent-input-v1.schema.json.sha256`

The runtime model is intentionally implemented inside AgentBench. It does not
import or require the OCRBench Python package.

## Version 1

```json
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
        "num_pieces": 10
      }
    ]
  }
}
```

Every displayed key is required. OCR fields that OCRBench can leave unreadable
accept JSON `null`: `customer_name`, `order_no`, `delivery_date`, `part_no`,
`material`, and `num_pieces`. A missing key is different from a present key
whose value is `null`.

`delivery_date`, when present, is a real Gregorian date written exactly as
`YYYY-MM-DD`. `num_pieces`, when present, is a JSON integer of at least one.
Values are never coerced: for example, `"10"`, `10.0`, and `true` are not
integer quantities.

`items` must be an array of line-item objects. An empty array is valid at this
ingestion boundary because incomplete-but-parseable OCR output must remain
representable. Dataset constraints such as one to three items and decisions to
act or abstain are applied by later benchmark layers.

Unknown object fields are rejected at the envelope, document, and line-item
levels. Duplicate JSON object keys and non-JSON constants such as `NaN` are
also rejected.

## Validation

Validate a UTF-8 file:

```console
agentbench contract validate payload.json
```

Omit the path or pass `-` to read standard input. The command writes one JSON
result. Exit status `0` means valid, `2` means contract validation failed, and
`1` means the input could not be read. Validation failures contain stable
machine codes and JSON Pointer paths; human-readable messages are not intended
for program branching.

## Compatibility and evolution

The envelope version is an integer dispatch key, not a best-effort hint.
Consumers must reject unknown versions before starting an episode. They must
not coerce versions, guess a closest version, or silently fall back to V1.

Because V1 rejects extra fields, adding a field to V1 would break existing
consumers. Both additive and breaking wire changes therefore use a new positive
integer `schema_version` and a separately named schema artifact. An additive
version should preserve existing field meanings and document a lossless
down-conversion when one exists. A breaking version must document migration and
must not reuse an earlier version number.

Producers may emit a version only after confirming the consumer supports it.
During a migration, consumers can dispatch multiple explicitly supported
models; each payload is validated only against the model named by its
`schema_version`.

The canonical schema text is sorted, UTF-8 JSON with two-space indentation and
a final newline. Its SHA-256 file hashes those exact bytes. Any generated-schema
or hash change must be reviewed together. Semantic wire changes require a new
version; non-semantic generator or description changes still require an
explicit golden-file and hash update so drift is visible in tests.
