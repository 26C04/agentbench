# Opaque credentials and safe authentication

T09 adds a credential boundary above the T08 browser contract. The evaluated
model receives only a `CredentialHandle`: an opaque identifier, its field
purpose, and campaign, episode, origin, and expiry metadata. Credential values
never appear in a tool request, result, event, screenshot reference, report, or
provider error.

## Trust boundary

`CredentialProvider` deliberately has no read, resolve, reveal, or export
operation. Its three operations are:

1. issue scoped opaque handles for requested field purposes;
2. authorize one handle for one trusted browser target and issue a one-time
   grant;
3. transfer the value directly to a privileged browser-side writer.

The local deterministic provider is intended for CI and benchmark fixtures. An
external adapter exposes the same fixed issue, authorize, and direct-fill
operations. Its wire responses use exact schemas: extra fields, wrong runtime
types, scope changes, expiry changes, duplicate identifiers, and consumed grant
identifiers are rejected locally. Neither adapter can request a raw credential
through the public protocol.

## Scope and target policy

Authorization requires an exact campaign, episode, canonical origin, purpose,
and handle match. A handle is invalid at `now >= expires_at`. The provider
rechecks grant identity, expiry, and the immutable trusted target immediately
before the direct fill, so delayed or forged fills fail closed.

Trusted target metadata declares whether the field is editable, whether it is
a credential field, its input kind, and its purpose. Password handles require a
password input. Company code, username, and named credential purposes require a
text input. Purpose matching cannot authorize an ordinary business field.

`CredentialBrowserAdapter` intercepts T08 `FillSecretRequest` calls, resolves
the stable element reference through a trusted target registry, authorizes the
handle, and asks the provider to fill. Other browser actions are delegated.
Credential denials normalize to `browser.credential_denied`; provider failures
remain stable errors without provider text.

## Authentication and artifacts

The T05 login outcomes for expired credentials, password rotation, MFA, and
CAPTCHA map to `human_required` with a typed challenge. These outcomes create
no business mutation. Success and invalid credentials remain distinct typed
terminal outcomes.

`SecretRedactor` combines value-based sentinel removal with structural key
redaction. Structural matching normalizes case and separators, covering names
such as `accessToken`, `clientSecret`, `x-api-key`, and `user.password`.
Binary, non-finite, unknown, and hostile values collapse to stable safe
placeholders. Provider exceptions ignore both exception type and message.

Security tests aggregate prompts, browser events, screenshot metadata,
exceptions, reports, and exported summaries and scan their serialized forms
for credential sentinels. Replay, cross-episode, cross-origin, forged-target,
expiry-boundary, external response-smuggling, and malicious serialization
cases are covered separately.
