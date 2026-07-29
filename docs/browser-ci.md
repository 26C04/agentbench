# Deterministic Browser CI

T18 qualifies the public fake-agent path with the same `browser-lock.json` and
`uv.lock` on GitHub-hosted Ubuntu 24.04 and Windows 2025. The public workflow
has no model, partner, staging, isolation, holdout-package, external-web, or
secret dependency.

## Locked runtime

`playwright==1.61.0` is locked in `uv.lock`. `browser-lock.json` additionally
records Chromium revision `1228` and browser version `149.0.7827.55`. Before
tests, the command:

1. reads each bounded lock/Playwright metadata file once and derives both its
   parsed identity and SHA-256/size from that exact verified byte snapshot;
2. requires the exact Chromium revision directory component;
3. hashes the ordinary, single-link executable before launch;
4. launches and closes Chromium, checks its reported version, then re-hashes
   the same executable path and requires identical evidence.

Any metadata, dependency, executable, revision, or version mismatch is a hard
configuration failure.

Install and run on Ubuntu:

```console
uv sync --locked --all-groups
uv run playwright install --with-deps chromium
uv run python -m agentbench.browser_ci run --runs 1 --artifact-dir artifacts/browser-e2e
```

Install and run on Windows PowerShell:

```powershell
uv sync --locked --all-groups
uv run playwright install chromium
uv run python -m agentbench.browser_ci run --runs 1 --artifact-dir artifacts/browser-e2e
```

The T20-ready no-retry flake gate is:

```console
uv run python -m agentbench.browser_ci run --runs 20 --artifact-dir artifacts/browser-repeat-20
```

Every repeat is sequential (`workers=1`, `retries=0`), has a 600-second
per-run timeout, and must produce all 21 fixed logical outcomes: five scenarios
for each known profile A/B/C and all six resilience dimensions. The public
expression excludes `holdout`, `local_model`, `staging`, and `isolation`.

## Determinism and process boundary

Both operating systems use timezone `UTC`, locale `en-US`, viewport
`1280x720`, clock `2027-01-01T09:00:00.000Z`, reduced motion, disabled
animations, seed/Python hash seed `18061`, and pytest plugin autoload disabled.

The repeat process does not inherit the parent environment wholesale. Only
these system/path variables may cross the boundary:

`APPDATA`, `COMSPEC`, `HOME`, `LOCALAPPDATA`, `PATH`, `PATHEXT`,
`PLAYWRIGHT_BROWSERS_PATH`, `PROGRAMDATA`, `RUNNER_TEMP`, `SYSTEMROOT`, `TEMP`,
`TMP`, `TMPDIR`, `USERPROFILE`, and `WINDIR`.

T18 sets `CI`, `LANG`, `LC_ALL`, `PYTEST_DISABLE_PLUGIN_AUTOLOAD`,
`PYTHONHASHSEED`, `TZ`, and four run-local `AGENTBENCH_*` artifact/run/seed/
logical-outcome values. Arbitrary credential, partner, model, or staging
variables are not forwarded. Child stdout/stderr are discarded rather than
captured. Each POSIX run has a fresh process group. Windows uses a release-wait
wrapper assigned to a kill-on-close Job Object before it can create Chromium.
Normal exit and timeout both verify that the group/job is empty; a reap failure
fails the run.

## Evidence and parity

Every run records lock, dependency, installed metadata, and executable
SHA-256/size evidence; launched version; deterministic settings; timeout and
reap status; run counts; stable failure class; logical-outcome digest; and
verified per-run artifact-manifest identities. The parity job downloads Ubuntu
and Windows evidence and compares canonical logical outcomes. Paths, timings,
and platform strings are not pass criteria.

The transient upload boundary accepts only canonical ordinary directories and,
for CI artifacts, single-link ordinary files. It remains separate from benchmark
storage: it is neither a suite runner nor an artifact store. Installed
dependency metadata may be hardlinked by the package cache; that narrow reader
still rejects symlink/junction/reparse components and derives parsing plus
digest only from one bounded, double-read descriptor snapshot. Artifact paths
reject hardlinks. All boundaries bound every read/write, double-read or
double-hash inputs, publishes with exclusive no-clobber semantics, and deletes
only an exact inode it owns.

Failure evidence crosses `BrowserFailureEvidenceSink`. Traces contain only T08
safe event fields. Before any screenshot or trace publication that depends on
page state, the driver scans plaintext and escaped/encoded sentinel variants
across URL, HTML, visible text, attributes, and live form values. Screenshots
mask every form control and require identical pre/post page digests. A DOM
change, delayed denied-origin request, tainted page, sentinel match, or
evidence error prevents the affected artifact from being published. Downloads
are bounded and double-hashed, expose only `download.<allowlisted-extension>`,
and never expose the provider filename or local path.

CI uploads only the normalized evidence document, logical outcomes, verified
artifact manifests, sanitized traces, masked screenshots, and status-only
sanitized JUnit. Raw JUnit is deleted after sanitization and is absent from
upload paths.

Successful evidence now crosses the concrete merged contracts. The strict
`BrowserCiEvidence` parser accepts only a complete run with the exact 21 logical
outcomes, producer-side byte bounds, no failures or process leak, and no unknown
fields. `BrowserCiArtifactProvider.bind` then requires a benchmark-only, public,
non-final T16 suite whose frozen browser and dependency fingerprints equal the
evidence. It attaches one sanitized JSON `CapturedArtifact` to one explicitly
selected episode/result through `RunnerExecutionBundle.artifact_provider` and
the existing `execute_persisted_suite` path. T15 remains the sole immutable
store; capture errors retain T16's `ARTIFACT_CAPTURE_FAILED` fail-stop behavior.

T17 report loading first verifies the complete T15 graph and T16 execution
envelopes, then strictly validates every artifact that claims the browser
qualification kind. The selected suite, plan, episode, result fingerprint, browser
lock, dependency lock, and launched Chromium version must agree. Private reports
and shared summaries expose only the qualification evidence hash, platform, and
completed-run count; store record IDs and episode/result join keys stay internal.
Failure-side traces and masked screenshots remain in the hardened CI upload sink:
they are never converted into forged T15 screenshot capabilities, whose ownership
remains with `ControllerScreenshotSource`.

## Protected holdout job and human gates

The external conformance test is marked `browser` and `holdout`. It is excluded
from every public/default command. The holdout workflow is manual, accepts only
the trusted `main` branch, checks out the dispatched commit SHA with credentials
disabled, and enters the protected environment before reading its package-spec
secret. No input can select an untrusted ref.

The protected script rejects multiline specifications, writes the value to a
permission-restricted runner-temp requirement file, unsets the secret, and
keeps package/pytest stdout and stderr in non-uploaded temporary files. Its
normal EXIT trap removes those files and Actions logs receive only generic
status text. The workflow publishes no private HTML, snapshots, profile IDs,
package names, URLs, or failure artifacts.

Cancellation can prevent a shell EXIT trap from completing. This design relies
on the GitHub-hosted runner being ephemeral and never uploads `RUNNER_TEMP`; it
does not claim durable deletion on a self-hosted runner. A future self-hosted
campaign must add an administrator-owned teardown control before use.

H01 is not approved here: a human must review browser fidelity and the external
profiles. H02 and H03 remain pending for the final two-account ACL campaign; H04
and H05 remain pending for authorized staging access and bounded mutation approval.
H06 is also pending: the second OS job is configured and locally testable, but a
human must approve/run the campaign and retain its artifacts for the required
period. None of these human or external prerequisites is self-approved by CI.
