# T08: Browser Tool Protocol and Adapters

## Goal

Expose the minimum browser capability required for EDI work through a
framework-independent, auditable protocol.

## Scope

- Define typed requests/results for accessibility snapshot, screenshot, click,
  fill, hover, key press, resize, download, dialog handling, navigation, and
  opaque-secret fill.
- Add stable element references and stale-reference errors.
- Enforce origin and action policy before adapter dispatch.
- Implement `InProcessPlaywrightAdapter`.
- Implement `MCPBrowserAdapter` as a mapping layer to an externally provided
  browser capability.
- Explicitly omit arbitrary JavaScript, raw network calls, filesystem reads,
  database access, and simulator/oracle endpoints.
- Emit normalized tool events for tracing and budget accounting.

## Acceptance criteria

- Both adapters pass the same contract test suite.
- Policy denial occurs before any side effect.
- Redirects, popups, downloads, and dialogs cannot escape configured policy.
- Adapter-specific exceptions become stable typed tool errors.
- Tool-result content contains no raw credential or privileged state.
- No core module imports Playwright or MCP implementation types.

## Pure-function tests

- Request validation and normalized action signatures.
- Tool-call budget accounting.
- Policy-to-adapter dispatch decisions.
- Adapter exception normalization.
- Event serialization and secret-field suppression.

## Integration tests

- Contract suite against an in-memory fake and Playwright.
- MCP mapping tests use a deterministic fake MCP endpoint in CI.
- Denied-origin redirect and popup tests prove no navigation side effect.
