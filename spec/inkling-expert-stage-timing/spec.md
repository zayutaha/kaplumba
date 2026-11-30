# Expert stage timing diagnostics

## Goal

Add opt-in diagnostics to the isolated Splash source so route events can be matched to expert read completion and load-stage duration. This will show whether reads finish before the GPU needs the staged experts and make later memory-policy decisions evidence-based.

## Non-goals and restrictions

- No change to installed Studio, gateway settings, expert-cache setting, weights, output distribution, or runtime policy.
- No model or GPU load for this instrumentation task; use synthetic native fixtures only.
- Diagnostics are disabled by default and must not change routing, reads, staging, GPU synchronization, or outputs when disabled.
- Do not emit prompt text, weight contents, or user data.
- Do not claim per-expert GPU-consumption deadlines from host read completion alone.

## Requirements

1. In the isolated Splash checkout, emit an opt-in, parseable stage record associated with the existing store and route sequence. Include phase, block, round, staged expert IDs, read bytes, and monotonic start/end times for the host staging/read work.
2. Preserve existing routing and staging behavior; diagnostic failures must not fail inference.
3. With diagnostics disabled, emit no stage records and preserve fixture behavior.
4. Add fixture checks for disabled/enabled output, sequence and route-to-stage association, byte/timing validity, and incomplete or malformed records.
5. Demonstrate fail-first behavior by corrupting one asserted stage field, observing a diagnostic test failure, restoring it, and rerunning the fixture.
6. Keep all source changes in an isolated Splash worktree and leave the live service untouched.

## Acceptance criteria

- Existing expert-store fixture passes before and after the patch.
- Focused diagnostics fixture passes with the switch unset, set to `0`, and set to `1`.
- The enabled fixture produces complete parseable records with monotonic timestamps and valid routed/staged associations; disabled modes produce none.
- A deliberate corruption of a checked field fails with a specific assertion, and the restored fixture passes.
- Patch, build identity, commands, and receipts are recorded in implementation notes. No inference/model claim is made.

## Open questions

None for this diagnostic-only step.
