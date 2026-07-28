# Known public UI profiles

T06 provides three deterministic, anonymous public interaction profiles over
one `SimulatorService`. They vary the browser interaction shape without
changing the T05 authentication, tenant isolation, registration validation, or
atomic mutation rules.

| Profile | Login path | Interaction shape |
| --- | --- | --- |
| A | `/profiles/a` | Japanese hover/focus menu, order filter, and result table |
| B | `/profiles/b` | Multi-page navigation, pagination, and confirmation dialog |
| C | `/profiles/c` | Fixed-delay same-origin async loading and a native date picker |

Every episode starts at the profile login page. Successful login establishes a
profile-scoped, HTTP-only, same-site session cookie. All registration forms call
the same `SimulatorService.register` method; presentation code never mutates
business state directly. A session-and-order-derived idempotency key makes
refresh, back navigation, and repeated submission deterministic.

The public demonstration credentials used by the fixture are:

- company code: `DEMO`
- username: `operator`
- password: `public-demo-access`

These are fixture data, not production secrets. Authorized HTML and JSON contain
only normal business information. Evaluation labels, privileged state, expected
outcomes, and control routes are never rendered. Runtime CSS and JavaScript are
first-party inline assets protected by a restrictive content-security policy;
there are no network-loaded fonts, scripts, styles, or images.

## Validation boundary

Dependency-free CI tests drive the full HTTP, cookie, DOM, registration,
abstention, duplicate, invalid, ambiguous, and expiry paths. They also cover
Profile A's hover and keyboard focus affordance, Profile B's pagination and
native dialog structure, Profile C's fixed async delay and date input, WSGI
cookie forwarding, deterministic replay, and DOM non-leak invariants.

Real Chromium execution, screenshots, and cross-browser accessibility smoke
tests intentionally remain in T18. T06 adds no browser package, lockfile entry,
or third-party runtime asset, so offline installation and the existing CI
dependency boundary are unchanged.

## H01 review status

The neutral machine-readable inventory is
[`h01-known-ui-profile-inventory.json`](h01-known-ui-profile-inventory.json).
Its approval remains `pending_independent_review`: this implementation does not
self-approve the H01 gate.
