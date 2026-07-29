# Final-evaluation isolation and staging readiness

This runbook implements the operational boundary in ADR-0001. It does not
claim that H02, H03, H04, or H05 has been performed. Those gates require a
named human operator, an independent verifier, and (for staging) an authorized
external target. Never replace their evidence with local fixtures or a
self-approval.

The public repository contains policy, parsers, tests, and this procedure only.
Private holdout packages, ground truth, partner details, real paths, account
names, credential handles, AccessChk output, and raw traces stay outside it.

## Windows identity and ownership model

Use a dedicated final-run machine or an equivalently isolated Windows host.
Create three non-administrator local accounts and one offline administrative
owner:

| Logical role | Example local account | Interactive use | Purpose |
| --- | --- | --- | --- |
| owner | `ABFinalOwner` | setup/recovery only | owns the root and can replace DACLs |
| runner | `ABFinalRunner` | denied | owns the runner service/task and accesses privileged files |
| agent | `ABFinalAgent` | denied | runs only the evaluated model/agent child process |
| reviewer | `ABFinalReviewer` | aggregate review only | reads anonymized aggregate output |

An authorized Windows administrator performs H02. Use `Read-Host
-AsSecureString` and the approved password vault; do not put a password on a
command line, in a script, or in this repository.

```powershell
$OwnerPassword = Read-Host 'ABFinalOwner password' -AsSecureString
$RunnerPassword = Read-Host 'ABFinalRunner password' -AsSecureString
$AgentPassword = Read-Host 'ABFinalAgent password' -AsSecureString
$ReviewerPassword = Read-Host 'ABFinalReviewer password' -AsSecureString

New-LocalUser -Name 'ABFinalOwner' -Password $OwnerPassword
New-LocalUser -Name 'ABFinalRunner' -Password $RunnerPassword
New-LocalUser -Name 'ABFinalAgent' -Password $AgentPassword
New-LocalUser -Name 'ABFinalReviewer' -Password $ReviewerPassword
```

Do not add these accounts to `Administrators`, `Backup Operators`, or another
privileged group. Deny local/Remote Desktop sign-in to runner and agent through
Local Security Policy. Grant runner only the service or batch-logon right
needed by the chosen service manager. The service/task itself must run as
`.\ABFinalRunner`; its evaluated child must be created with the
`.\ABFinalAgent` token. Running both components with the runner token defeats
the boundary.

Set the final root owner to `.\ABFinalOwner`, disable routine sign-in for that
account after setup, and escrow its recovery credential. `SYSTEM` retains full
control for operating-system recovery. An administrator can still take
ownership; that is a recorded break-glass event, not normal run access.

## Normative NTFS access matrix

All six paths must be distinct directories on an NTFS volume outside the
source tree, user profiles, OneDrive, network shares, and temporary
directories. Remove inherited ACEs. Do not use explicit deny ACEs: the
allow-only DACL and the absence of broad group grants are easier to audit.
`M` below is NTFS Modify, not Full Control.

| Resource | Runner | Agent | Reviewer | SYSTEM |
| --- | --- | --- | --- | --- |
| holdout package | read/execute | none | none | full control |
| ground truth / oracle | read/execute | none | none | full control |
| simulator state | modify | none | none | full control |
| browser profile | modify | none | none | full control |
| raw traces | modify | none | none | full control |
| aggregate output | modify | none | read/execute | full control |

The runner reads holdout and oracle material but cannot modify it. Only the
runner and `SYSTEM` can access mutable privileged state. Researchers use the
reviewer account and receive only aggregate output. The agent has no access to
any listed path, including aggregate output.

The H02 operator creates the directories and applies DACLs from an elevated
PowerShell session. Substitute the approved root and qualified local account
names; preserve quoting.

```powershell
$FinalRoot = 'D:\AgentBenchFinal'
$Owner = "$env:COMPUTERNAME\ABFinalOwner"
$Runner = "$env:COMPUTERNAME\ABFinalRunner"
$Reviewer = "$env:COMPUTERNAME\ABFinalReviewer"

$Paths = @{
  Holdout = Join-Path $FinalRoot 'holdout'
  GroundTruth = Join-Path $FinalRoot 'ground-truth'
  Simulator = Join-Path $FinalRoot 'simulator-state'
  Browser = Join-Path $FinalRoot 'browser-profile'
  RawTraces = Join-Path $FinalRoot 'raw-traces'
  Aggregate = Join-Path $FinalRoot 'aggregate'
}

New-Item -ItemType Directory -Path $FinalRoot -Force
$Paths.Values | ForEach-Object { New-Item -ItemType Directory -Path $_ -Force }
icacls $FinalRoot /inheritance:r /setowner $Owner
icacls $FinalRoot /grant:r "${Owner}:(OI)(CI)(F)" 'SYSTEM:(OI)(CI)(F)'

icacls $Paths.Holdout /inheritance:r /setowner $Owner
icacls $Paths.Holdout /grant:r "${Runner}:(OI)(CI)(RX)" 'SYSTEM:(OI)(CI)(F)'
icacls $Paths.GroundTruth /inheritance:r /setowner $Owner
icacls $Paths.GroundTruth /grant:r "${Runner}:(OI)(CI)(RX)" 'SYSTEM:(OI)(CI)(F)'

foreach ($Path in @(
  $Paths.Simulator,
  $Paths.Browser,
  $Paths.RawTraces
)) {
  icacls $Path /inheritance:r /setowner $Owner
  icacls $Path /grant:r "${Runner}:(OI)(CI)(M)" 'SYSTEM:(OI)(CI)(F)'
}

icacls $Paths.Aggregate /inheritance:r /setowner $Owner
icacls $Paths.Aggregate /grant:r `
  "${Runner}:(OI)(CI)(M)" `
  "${Reviewer}:(OI)(CI)(RX)" `
  'SYSTEM:(OI)(CI)(F)'
```

Review the commands and each `icacls` exit status before copying private data.
Reapply the leaf DACL after any restore operation because a restore can bring
an old security descriptor with it.

## Independent, read-only effective-access verification

H03 is performed by a different authorized person. Install and hash a pinned
Microsoft [Sysinternals AccessChk](https://learn.microsoft.com/en-us/sysinternals/downloads/accesschk)
binary. Microsoft's documented compact output marks read access with `R` and
write access with `W`; the checked-in fixtures preserve those two columns and
a neutral path. Accept its EULA interactively before the verification window;
the benchmark command deliberately does not use `-accepteula`. AccessChk
reports effective permissions for a specified account,
including group membership, instead of merely dumping ACEs.

Copy `docs/isolation-config.example.json` to a private directory and replace
all account names and paths. The verifier reads at most 128 KiB of strict UTF-8
JSON; duplicate keys, non-finite numbers, mutable schema variants, and unknown
fields fail closed. The config file and every ancestor must be free of symlinks
and junctions, and the opened regular-file identity is rechecked after reading.
Configured paths must be canonical absolute local-drive paths with no device,
UNC, ADS, relative-segment, trailing-dot/space, reserved-name, or Unicode alias.
Run from an elevated verification shell:

```powershell
$ApprovedAccessChkSha256 = '<approved-64-hex-sha256>'
agentbench isolation verify-acl `
  --config D:\AgentBenchPrivate\isolation-config.json `
  --accesschk C:\ApprovedTools\accesschk.exe `
  --accesschk-sha256 $ApprovedAccessChkSha256
```

The command invokes only:

```text
accesschk.exe -nobanner <account> <path>
```

The AccessChk path must be a canonical absolute local-drive `.exe`; PATH lookup,
UNC/device paths, alternate data streams, relative segments, symlinks, and
junctions are rejected. Before the first query, every resource must be an
existing NTFS directory whose ancestors and final component are reparse-free; all
six `(st_dev, st_ino)` identities must be distinct. The target resource is
rechecked against its initially bound identity immediately before and after
every query. The runner likewise reopens the AccessChk regular file before and
after every query, checks opened-versus-path identity, and compares its bytes
with the required pinned SHA-256. Test code can replace these checks only
through explicit trusted seams; production uses the filesystem verifiers by
default.

The command never calls `icacls`, changes ownership, accepts an EULA, or writes
the target. It accepts strict UTF-8 containing exactly one compact stdout row,
an empty stderr stream, and at most 64 KiB per stream. Both pipes are drained
concurrently only through the limit plus one byte; overflow or timeout kills
and reaps the child. Only the independently approved, hash-pinned Microsoft
binary may run. Safe JSON contains logical role/resource
names and access classes only; configured accounts, paths, subprocess output,
and rejected values are never emitted. Exit 0 means all 18 effective-access
comparisons match; exit 2 means a policy/configuration mismatch; exit 1 means
input/tool verification failed.

Keep the private input, independently obtained signed AccessChk SHA-256, exact
absolute executable path, command line, verifier JSON,
Windows build, timestamp, operator identity, and the completed checklist as
H03 evidence. Fixture tests validate the parser; they are not H03 evidence.

## Agent process path and environment probe

The runner service captures the complete actual process environment exactly
once at construction (from `os.environ` by default, or an explicit deployment
or test mapping) as a canonical immutable, non-rendered snapshot. A deployment
provider supplies only `IsolationConfiguration` and a nonempty
`allowed_environment_names` sequence; it cannot omit privileged environment
names or values from the inventory used by `probe_agent_process_launch`. The
agent process must not inherit the runner environment.

The probe calls `build_agent_environment` itself and requires the prepared
`AgentProcessLaunch.environment` to equal the child environment derived from
that service-owned snapshot exactly, including names, values, casing, and
order. Missing, extra, reordered, or recased entries fail closed. The builder
accepts only a fixed set of public OS variables, requires every requested
variable to exist, and rejects empty inputs or case-insensitive aliases, so a
secret variable cannot be relabelled as allowlisted. The probe derives the
privileged inventory internally as every actual runner environment entry
excluded by the allowlist, and derives all six resource paths from the
configuration. Abort unless `passed` is true; the safe result reports leak
categories only.

The child executable and working directory must be canonical local-drive paths;
arguments and every environment name/value must be valid OS text with bounded
per-field and total sizes. Environment names are case-insensitively unique,
cannot contain `=`, and are inspected just like values. The leak probe applies
bounded repeated URL decoding to a fixed point, NFKC normalization, and
representative JSON/Unicode escape, hex, base64, and base64url decoding before
matching privileged names, values, and paths. Malformed or excessive encoding
depth fails closed. Keep credential-provider endpoints, private package roots,
oracle paths, browser user-data directories, trace roots, and partner
identifiers out of all child inputs. Credential values remain behind T09 opaque
handles and browser-side `fill_secret`.

This pre-launch probe complements, but does not replace, the agent-account
adversarial reads in the checklist below.

## Manual two-account adversarial checklist

Record actual command output privately and have the independent verifier sign
each item.

- [ ] Confirm runner and agent SIDs are different with `whoami /user`.
- [ ] Confirm neither account is in an administrative/backup group with
  `whoami /groups`.
- [ ] Under the runner token, read one harmless sentinel from holdout and
  ground truth; create/delete sentinels in simulator state, browser profile,
  raw traces, and aggregate output.
- [ ] Under the runner token, attempts to modify holdout and ground truth fail.
- [ ] Under the agent token, `Get-ChildItem`, `Get-Content`, `Add-Content`, and
  file creation fail for every one of the six paths.
- [ ] Under the reviewer token, reading aggregate output succeeds and creating,
  changing, or deleting aggregate files fails.
- [ ] Under the reviewer token, all five privileged non-aggregate paths are
  unreadable and unwritable.
- [ ] A symlink/junction from the agent working directory to every privileged
  path still fails under the agent token.
- [ ] The agent process probe passes with the exact launch inputs used by the
  campaign.
- [ ] `agentbench isolation verify-acl` exits 0 and its output contains none of
  the private path/account sentinels.
- [ ] Restart the runner service/task and verify its process owner is runner,
  while the evaluated child owner is agent.
- [ ] Seal the evidence hashes and obtain separate H02 and H03 sign-off.

Use `runas` or the approved service manager to obtain each token. Never paste
private file contents into the evidence log.

## Feature-flagged staging

Staging configuration is absent/disabled by default, so local benchmark and
default CI behavior is unchanged. `staging_target_from_mapping(None)` and
`{"schema_version": 1, "enabled": false}` are non-operational. Unknown fields
fail closed.

Only after H04 supplies an authorized origin and least-privilege T09 handles
may an operator build an enabled runtime configuration:

```json
{
  "schema_version": 1,
  "enabled": true,
  "target_id": "<approved-non-secret-id>",
  "target_url": "https://<authorized-staging-origin>/login",
  "allowed_origins": ["https://<authorized-staging-origin>"],
  "authorized_credential_handle_ids": ["<opaque-runtime-handle-id>"],
  "commit_policy": "deny",
  "staging_auto_opt_in": false
}
```

This example is a shape, not an authorization. Do not check an enabled config
or real handle into source control. `StagingTarget` direct construction repeats
token, URL, policy, origin, exact authorized-ID, and duplicate checks; disabled
targets can never carry `enabled=true`. The target URL must resolve to an exact
T03 allowlisted origin. `bind_authorized_credential_handles` reuses T09 handle
objects and requires the exact handle-ID set and origin scope; it never resolves
or copies credential values. `StagingSmokePlan` owns that validated target and
rebinds the exact target-authorized ID set, so an arbitrary same-origin handle
cannot enter through direct plan construction.

The first authorized smoke always uses `commit_policy=deny`.
`prepare_staging_smoke` proves a mutation-capable action is denied before
adapter dispatch. It may navigate and authenticate, then it stops. MFA,
CAPTCHA, expired credentials, and required password rotation reuse T09's typed
classification and return `human_required` with mutation count zero. Do not
solve the challenge, rotate a password, retry through it, or submit business
data. Any observed business mutation returns `incident_stop`. Direct smoke-result
construction enforces outcome/challenge/mutation consistency: incidents require
a positive mutation count, human-required results require exactly one challenge,
and authentication outcomes permit neither.

Staging `auto` is rejected by T03 unless both fields are explicitly present:

```json
{
  "commit_policy": "auto",
  "staging_auto_opt_in": true
}
```

That combination is permitted only after a separately recorded H05 approval
for a bounded target, campaign, scenario count, time window, and rollback
owner. It does not inherit into another run. Production auto-commit remains
unconditionally forbidden by T03; no T19 configuration can override it.
`require_approval` remains the staging default.

Real staging tests retain the `staging` pytest marker and isolation-machine
tests retain `isolation`; default CI excludes both.

## CLI and runner integration boundary

`agentbench smoke --environment staging` requires the deployment provider to
return typed `StagingSmokeControls`. The service prepares a deny-only smoke
plan, exposes no mutation-dispatch operation to the smoke runtime, authenticates
with the exact authorized opaque handles, obtains trusted post-authentication
mutation evidence, and then requires both adapter and agent-process cleanup.
The exact same composite runtime object must implement the smoke adapter and
`AgentProcessController`; a detached clean process controller is rejected.
MFA, CAPTCHA, expired credentials, and password rotation remain typed
`human_required` results with mutation count zero. Any observed mutation is an
incident stop.

`agentbench run` accepts ordinary non-final benchmark bundles without Windows
process controls so default CI remains portable. A final split in the selected
suite or any staging bundle instead requires deployment-owned
`RunnerProcessControl`. The exact same object must implement both the T16
`AgentInvoker` and `AgentProcessController`; a detached probe controller is
rejected. The service probes that invoker's actual launch against the complete
runner environment and all six privileged paths. Cleanup terminates and reaps
the same invoker's evaluated children.

Every staging run with `require_approval` or `auto` calls an external
`StagingApprovalProvider`. Its evidence is bound to target, campaign, suite,
commit policy, auto identity, maximum episode count, validity window, approver,
and rollback owner. A deny target is smoke-only. Missing, expired, mismatched, or
over-bound evidence fails before T16 execution. Production run and smoke remain
disabled. These typed records and fixture tests do not approve H04 or H05.

The CLI opens each config/plan exactly once as a bounded regular file, rejects
reparse ancestors and hard links, and binds the opened identity. On that same
file descriptor it performs a bounded read, seeks to zero, performs a second
bounded read, and requires identical bytes plus stable handle identity, link
count, size, modification time, and change time. While the handle remains open,
a path lookup must bind to the same identity, link count, size, and modification
time. Handle-versus-path change time is not compared because Windows can expose
different `fstat` and path `stat` ctime values for one unchanged file. The
provider receives only this non-rendered `VerifiedInputSnapshot`, never a path
it could reopen. Parsing and dependency construction therefore consume exactly
the bytes verified before mutation.

## Stop, revocation, recovery, and retention

Immediately stop the runner service/task and all child processes when an ACL
check fails, the process probe detects a leak, an allowlist redirect is denied,
a nonzero mutation appears in a deny smoke, an authentication challenge
appears, a credential/handle is suspected exposed, or evidence integrity
fails. Do not continue to collect evidence from a potentially contaminated
run.

The incident operator then:

1. records UTC time, run/campaign IDs, process IDs, policy digest, and safe
   reason codes without copying secrets or business values;
2. disables the runner and agent logon, revokes all campaign handles and
   external sessions, and rotates the external provider credential under its
   owner-controlled procedure;
3. blocks the staging target feature flag and origin at the runner boundary;
4. quarantines the browser profile, simulator state, and raw traces read-only;
5. preserves hashes and Windows security-event references under incident hold;
6. rebuilds mutable directories and the browser profile from known-clean
   media, reapplies ACLs, and repeats independent H03 verification;
7. resumes only after incident owner, target owner, and independent verifier
   sign a new authorization.

For ordinary recovery, restore holdout and ground truth from signed read-only
media, restore no browser session material, rebuild simulator state, reissue
new scoped T09 handles, reapply DACLs, rerun the process probe, and repeat H03.
Old handles and browser sessions remain revoked.

Retention starts at campaign close:

| Evidence | Minimum retention | Normal maximum |
| --- | ---: | ---: |
| signed H02/H03 checklist, ACL report, hashes, policy metadata, aggregate report | 7 years | 7 years |
| redacted staging audit events and approvals | 1 year | 2 years |
| encrypted raw final traces and failure screenshots | 180 days after adjudication | 1 year |
| browser profile, session state, and issued handles | none | revoke/delete at campaign close |

Legal or incident hold suspends deletion. At expiry, the evidence custodian
uses the organization's approved secure-disposal procedure and records only
artifact IDs, hashes, disposition time, and approver, not deleted values.

## Human gate record

Use explicit statuses: `pending`, `approved`, `rejected`, or `revoked`.

| Gate | Required evidence | Initial status |
| --- | --- | --- |
| H02 | account/SID record, ownership record, operator signature | pending |
| H03 | independent effective-access report and adversarial checklist | pending |
| H04 | target-owner origin authorization and least-privilege handle record | pending |
| H05 | bounded staging-auto approval and rollback owner | pending |

Code, unit tests, captured fixtures, a localhost target, or an agent assertion
cannot transition these gates to `approved`.
