# T03: Runtime Configuration and Action Policy

## Goal

Turn environment, commit permissions, budgets, and origin restrictions into a
small fail-closed policy engine.

## Scope

- Define `environment=benchmark|staging|production`.
- Define `commit_policy=deny|require_approval|auto`.
- Default benchmark to local simulator auto-commit, staging and production to
  approval.
- Require explicit staging opt-in before `auto`.
- Reject production `auto` in the initial release.
- Restrict benchmark navigation and commit targets to configured localhost
  origins.
- Define default limits: 50 tool calls, 180 seconds, 3 consecutive tool
  errors, and 3 repeats of one failed action signature.
- Represent effective policy as immutable run metadata.

## Acceptance criteria

- Missing, unknown, contradictory, or unsafe configuration fails before a
  browser or model starts.
- A production flag cannot inherit benchmark or staging permissions.
- `deny` prevents mutation-capable actions; `require_approval` emits a typed
  approval request; `auto` is allowed only by the effective policy.
- URL checks normalize scheme, host, port, fragments, redirects, IPv4/IPv6,
  and localhost aliases without naive prefix matching.
- Every denial has a stable policy reason code.

## Pure-function tests

- Exhaustive environment × commit-policy decision table.
- Explicit staging opt-in table and production rejection.
- Origin canonicalization and adversarial URL cases.
- Budget boundary and repeated-action signature cases.
- Serialization of effective policy to immutable run metadata.

## Out of scope

The UI approval experience in an external browser host is adapter-specific.
