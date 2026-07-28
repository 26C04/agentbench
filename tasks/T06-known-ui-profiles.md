# T06: Three Known Public UI Profiles

## Goal

Implement three intentionally different public EDI web interfaces over the
same simulator semantics.

## Scope

- Profile A: Japanese hover-menu navigation and filterable tables.
- Profile B: multiple pages, pagination, and modal confirmation.
- Profile C: SPA updates, deterministic async waits, date picker, and session
  expiry.
- Start every episode at the login screen.
- Provide accessible names where the profile design calls for them without
  adding hidden benchmark hints.
- Keep styling and content anonymous and approved as non-confidential.
- Use deterministic asset loading; prohibit third-party runtime dependencies.

## Acceptance criteria

- Each profile can complete the same canonical success, abstention, and
  duplicate scenarios through visibly different interaction paths.
- All business mutations go through T05; client state cannot bypass atomicity.
- Browser refresh, back navigation, and repeat submission have defined,
  deterministic effects.
- Accessibility snapshots contain only information a normal authorized user
  could observe.
- H01 public-content approval is recorded.

## Tests

- Per-profile browser golden paths from login through final confirmation.
- Invalid input, ambiguous row, already-registered, and session-expiry paths.
- Keyboard and hover interactions required by the relevant profile.
- DOM assertions that oracle data and scenario labels are absent.
- Screenshot baselines only for stable structural checkpoints, not
  font-sensitive pixel perfection.

## Out of scope

Hidden profile implementations and resilience perturbations belong to T07.
