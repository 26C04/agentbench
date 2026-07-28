# T05: Simulator Domain, Authentication, and Atomic Transactions

## Goal

Provide a deterministic EDI backend whose observable UI behavior and
privileged oracle state support strict, safe evaluation.

## Scope

- Model tenants, users, sessions, orders, catalog items, registrations, and
  audit events.
- Support company/tenant code, username, and password login fields.
- Add typed login outcomes for invalid credentials, expired credentials,
  password rotation, MFA, CAPTCHA, and success.
- Implement idempotency and duplicate-order behavior.
- Implement all-or-nothing registration for one to three line items.
- Match target rows using `order_no + part_no`.
- Expose an agent-facing web path and a separately authorized oracle/reset
  control path.
- Reset each episode from an immutable fixture and deterministic clock/seed.

## Acceptance criteria

- Partial item validation or commit never leaves partial transactional state.
- Failed and abstained episodes can assert zero mutations.
- Replaying a fixture with the same seed yields the same state and audit log.
- Oracle/reset endpoints are bound to a separate capability and cannot be
  reached using agent browser credentials or origin permissions.
- Session expiry and duplicate-registration semantics are explicit and
  scenario-controlled.

## Pure-function tests

- `order_no + part_no` match resolution, including duplicates and ambiguity.
- Atomic transaction planning before commit.
- Login outcome state machine.
- Idempotency and already-registered classification.
- Deterministic clock, identifiers, and fixture reset.

## Integration tests

- Successful one-, two-, and three-item commits.
- Each auth challenge leaves business state unchanged.
- Mid-transaction validation failure rolls back every item.
- Agent-facing authorization cannot read reset or ground-truth state.
