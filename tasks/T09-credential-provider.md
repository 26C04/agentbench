# T09: Opaque Credential Provider and Safe Authentication

## Goal

Allow authorized login through UI fields without exposing credential values
to the evaluated model or benchmark artifacts.

## Scope

- Define a `CredentialProvider` protocol that returns opaque field handles.
- Support tenant/company code, username, password, and extensible named fields.
- Implement `fill_secret(handle, element_ref)` through the browser capability.
- Scope handles to campaign, episode, origin, field purpose, and expiry.
- Add a local test provider and an external-provider adapter boundary.
- Detect MFA, CAPTCHA, password rotation, and expired-credential outcomes as
  `human_required`.
- Redact secrets from logs, exceptions, traces, screenshots metadata, and
  reports.

## Acceptance criteria

- The model receives handle metadata sufficient for purpose, never plaintext.
- A handle cannot be reused across episode, origin, purpose, or expiry.
- Secret fill cannot target non-password/business fields unless the declared
  field purpose matches policy.
- Auth challenges cause no business mutation and yield a typed safe outcome.
- Test sentinels do not occur in any serialized artifact or error path.

## Pure-function tests

- Handle authorization matrix and expiry boundaries.
- Purpose-to-field matching.
- Authentication outcome classification.
- Structural and value-based redaction.
- Safe error rendering for provider failures.

## Security tests

- Sentinel scans across prompts, tool events, screenshots metadata, exceptions,
  reports, and exported summaries.
- Cross-episode/origin replay rejection.
- Compromised adapter attempts cannot request raw secret values.
