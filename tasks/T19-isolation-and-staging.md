# T19: Final-Evaluation Isolation and Staging Readiness

## Goal

Provide a verifiable Windows isolation procedure and a feature-flagged path to
later authorized staging trials.

## Scope

- Document separate Windows account creation and service/run ownership.
- Specify NTFS ACLs for holdout package, ground truth, simulator state, browser
  profile, raw traces, and aggregate report output.
- Add a read-only ACL verification command that reports effective access.
- Validate that the agent process receives no privileged filesystem paths or
  environment values.
- Define a staging target adapter configuration with origin allowlist,
  authorized credential handles, dry smoke checks, and approval checkpoints.
- Require explicit staging auto-commit opt-in and retain production
  auto-commit prohibition.
- Document recovery, revocation, audit retention, and incident stop steps.

## Acceptance criteria

- H02 and H03 establish and independently verify final-run ACL separation.
- Automated probes from the agent account cannot read holdout, oracle,
  credential, browser-profile, or raw-trace material.
- The aggregate report path is writable/readable only as intended.
- Staging absence has no effect on local benchmark or default CI.
- A staging smoke test can authenticate and stop before mutation under
  `commit_policy=deny`.
- Any MFA/CAPTCHA/password-rotation response is `human_required` with no
  mutation.

## Tests

- Pure policy/config tests for staging origin and opt-in combinations.
- ACL verifier parser/output tests using captured fixtures.
- Manual two-account adversarial access checklist.
- Authorized staging dry smoke after H04; bounded auto trial only after H05.

## Out of scope

Provisioning partner access and production auto-commit are human/external
decisions.
