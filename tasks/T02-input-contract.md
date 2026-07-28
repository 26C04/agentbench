# T02: Versioned OCR-to-Agent Input Contract

## Goal

Define a strict, transport-neutral JSON boundary compatible with OCRBench's
order document semantics.

## Scope

- Add Pydantic models for envelope version 1, order document, and line item.
- Check in the generated canonical JSON Schema and its SHA-256 hash.
- Require `schema_version=1`; reject unknown versions and extra fields.
- Validate ISO delivery dates and `num_pieces >= 1`.
- Permit the same nullable OCR fields as OCRBench at ingestion.
- Add a contract-validation service and `contract validate` CLI command.
- Document compatibility rules for future additive and breaking versions.

## Acceptance criteria

- Valid OCRBench-shaped payloads round-trip without semantic changes.
- Unknown versions, extra fields, malformed dates, invalid counts, and
  malformed item arrays fail with stable machine-readable error codes.
- Runtime validation and checked-in JSON Schema agree on a shared fixture set.
- The package has no runtime import dependency on OCRBench.
- Schema hash changes are explicit and test-visible.

## Pure-function tests

- Envelope version dispatch for supported and unsupported versions.
- Date and item-count boundary tables.
- Canonical serialization and schema hashing.
- Error-code mapping independent of CLI formatting.
- Contract parity fixtures copied as neutral JSON, not imported Python models.

## Out of scope

Scenario-level decisions about whether incomplete-but-valid OCR data should be
acted on belong to T13.
