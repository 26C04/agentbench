# Browser tool contract and adapters

T08 exposes a deliberately narrow, provider-independent browser capability.
The contract supports only:

- accessibility snapshots and redacted screenshot artifact references;
- click, fill, opaque-secret fill, hover, key press, and viewport resize;
- navigation, controller-managed download, and explicit dialog handling.

There is no request for arbitrary JavaScript, raw network access, filesystem
reads, database access, or simulator/oracle APIs.

## Enforcement order

`BrowserToolExecutor` is the source-of-truth boundary used by an agent runner.
For every call it:

1. creates a value-hiding action signature;
2. checks the episode budget;
3. checks the action allowlist and current/target origin;
4. emits a normalized dispatch-start event;
5. gives the adapter a `BrowserEffectBoundary`;
6. validates the typed result and final origin;
7. records success or a stable typed error in the budget and trace.

Policy rejection happens before adapter dispatch. Redirect, popup, dialog, and
download effects must call the effect boundary immediately before they occur.
Denied effects are therefore not recorded as completed side effects. A final
result URL receives a second origin check even when an adapter reports no
redirect.

Before privileged oracle observation, the runner revokes the episode browser
controller. Revocation closes admission and the browser context, freezes the
linearized budget/event prefix, and waits for or aborts every admitted provider
effect. Late provider completion cannot append events, mutate the preserved
simulator state, or affect a later episode. Failure to prove this quiescent state
is persisted as `QUIESCENCE_FAILED` and poisons suite resume before new work.
Runtime-specific stable failure codes remain evidence; the runner-owned code is
reserved for its synthetic fallback.
Element references contain only opaque page, snapshot, and element identifiers.
They are valid for one snapshot. Drivers normalize an old or foreign reference
to `browser.stale_reference`; provider exception text never reaches the runner.

## Secrets and trace data

A normal fill value is hashed in the trace signature. An opaque-secret fill
records only the constant marker `[opaque]`; the secret provider handle is sent
only across the privileged adapter seam. Tool events contain stable action,
result/error, signature, effect, and sequence codes, never request values,
credential handles, screenshot bytes, download bytes, or provider exceptions.

Accessibility results contain role, accessible name, disabled state, and an
optional opaque reference. Current DOM values are not part of the contract.
Screenshots and downloads return controller-managed artifact metadata rather
than host paths or raw bytes.

## Adapter seams

`InProcessPlaywrightAdapter` maps the typed contract to an injected
`InProcessBrowserDriver`. `MCPBrowserAdapter` maps it to an injected
`MCPBrowserEndpoint` using a static one-to-one browser tool allowlist. Core
modules import neither Playwright nor MCP implementation types; a host supplies
those implementations outside the contract package.

Both mappings use the same strict wire-result parser. CI runs the common
contract against deterministic providers and runs the in-process adapter
through the real T06 `KnownUiApplication` and `WsgiAdapter`, including cookie
login, opaque password fill, navigation redirects, modal confirmation, a T05
registration commit, and stale-reference rejection.

## Budget behavior

Only completed or rejected attempts increment tool-call and failure counters.
A call denied because a hard budget is already exhausted does not reach the
adapter or increment the counter again. Elapsed time must be monotonic. The T03
limits independently stop total tool calls, elapsed time, consecutive tool
errors, and repeated failed action signatures.
