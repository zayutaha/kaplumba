# T1.9c — acceptance-matrix auditor

## Change

Added `tools/iq3_acceptance_matrix.rb`. It accepts a JSON manifest containing
three runs for each required C cell (`C0`, `C0s`, `C1`, `C1s`, `C2`, `C2s`,
`C3`, `C3s`). It checks the prompt/mode mapping, at least 1,024 generated
tokens, repeat identity, exactness, process count/PID, `phys_footprint`, swap,
and required evidence paths. The 17.5 GiB limit is evaluated as exactly
18,790,481,920 bytes.

Every run points to the native status capture and the JSON output of
`iq3_status_window_audit.rb`. The tool recomputes the windows from snapshots,
checks the report against those values, and rejects any non-`native_status`
snapshot, incomplete capture, missing 128-token boundary, or mismatched report.
It then applies the 41.5 tok/s per-run and 42.0 tok/s per-cell median floor,
including the rolling-window stability checks.

The manifest's device/profile receipt and memory phase-plan receipt must be
present and identify measured sources. The 47 path rejects a `synthetic`
predictor kind. It applies the profile/rate/demand ladder for real T4 and 80/70
predictors, and the total physical-byte plus measured-rate check for grouped
reads. The grouped 42 fallback also checks its 15.24 GB cap and 3.5% wall
budget. It checks the 46.0 per-run threshold, primary-cell medians, eligible
long-context cells, and the median of all eight cell medians. Exit status is 0
when the 42 floor passes, 1 when measured evidence is valid but 42 fails, and 2
for malformed or incomplete evidence. A 42 pass with a 47 miss is reported as
such without failing the release-floor exit code.

## Manifest fields

- Top-level: `schema_version: 1`, `device`, `memory`, `predictor`, and `runs`.
- `device`: selected profile, measured extent rate, `source: "measured_extent"`,
  and a non-empty receipt file.
- `memory`: `source: "measured_phase_plan"`, `phase_plan_pass: true`, and a
  non-empty receipt file.
- `predictor`: `kind` of `real_t4`, `real_80_70`, or `grouped_source`, plus its
  receipt. Real predictor paths include `demand_bytes`; 80/70 also includes
  recall and precision. Grouped reads include `physical_bytes` and measured
  `rate_gbps`.
- Each run: cell/repeat/prompt/generation/mode; status snapshot and window
  report paths; exactness source/pass/receipt; footprint source/bytes/receipt;
  swap source/before/after/receipt; process count/PIDs/receipt; and measured
  `compute_envelope_tps`.

Evidence paths are relative to the manifest unless absolute. All must exist and
be non-empty. The tool verifies receipt metadata and files are present; it does
not cryptographically prove that an external device or OS measurement was
genuine. Keep raw receipts alongside the manifest and review their device and
process identities during acceptance.

## Verification

Commands:

```sh
ruby -c spec/splash-iq3-sustained-42-47tps/tools/iq3_acceptance_matrix.rb
ruby -c spec/splash-iq3-sustained-42-47tps/test/iq3_acceptance_matrix_test.rb
ruby spec/splash-iq3-sustained-42-47tps/test/iq3_acceptance_matrix_test.rb
```

Result: 21 tests, 101 assertions, 0 failures/errors. The acceptance tests use
synthetic fixtures to exercise the reducer; those fixtures are not performance
evidence. No model or GPU was used.

Fail-first checks temporarily bypassed each of these guards, ran the matching
test, observed a diagnostic failure, and restored the implementation:

- Exactness: `InvalidManifest expected but nothing was raised`.
- Footprint, swap growth, and one-process count: the corresponding invalid
  receipt test failed with `InvalidManifest expected but nothing was raised`.
- 42 device-rate ladder: the test failed because a 4.84 GB/s device was marked
  as passing the 60/3,500 profile.
- 42 per-run/window stability: both the low-run and unstable-window tests failed
  when their negative results were bypassed.
- 42 cell median: the below-42 cell test failed when the median gate was
  bypassed.
- Grouped 42 fallback: the over-wall-rate fixture failed when its byte/wall
  gate was bypassed.
- 47 T4 demand and grouped physical-byte/wall gates: their over-budget fixtures
  incorrectly passed and the targeted assertions failed.
- 47 primary-cell and eight-cell median gates: the targeted tests failed when
  either aggregate check was bypassed.

The full-suite command yielded while `replay_tools_test.rb` was running. Its
session ID was not retained, so no full-suite pass is claimed. The new focused
suite and the earlier status/capture tests passed; the coordinator will rerun
the full suite after cherry-pick.
