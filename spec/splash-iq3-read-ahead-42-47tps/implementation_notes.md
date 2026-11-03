# Implementation notes

## 2026-11-03 — Spec created; no implementation under this spec

- User confirmed proceeding with the existing 42 gate: median of three
  ≥42.0 tok/s and each ≥41.5; 47.0 is the conditional target. Preserve the
  parent's full context/mode, exactness, OS footprint, live guard, swap and
  internal-SSD requirements. User requested the spec, and the current request
  is documentation only; do not treat it as a new instruction to write code.
- This spec supersedes fixed cache splits and the 42-only/refuted conclusions
  of the later cache-split design; it does not establish that 42 or 47 is
  achievable. Existing candidate T1.1b integration remains uncommitted in
  `/private/tmp/splash-tiered-cache-agent`; its synthetic hits do not establish
  a live throughput benefit. Treat temporary worktrees as ephemeral, verify
  state before using them, and do not overwrite unrelated changes.
- As inspected when drafted, `/private/tmp/splash-s2-integrated` is clean at
  `4136bcc42096824c5df0993e49187418beda61f6` and
  `/private/tmp/splash-15-root-build/splash` has SHA-256
  `10f2833ff673fc520885710b1614a6ac49ba87deb173fa40f2eacf8090699336`.
  Recheck both before a run; they are not durable pinning evidence.
- The 2026-11-03 instrumented one-request status, request and swap snapshots
  are preserved in `evidence/t0-existing-screen/`; the original local directory
  `../splash-iq3-cache-split-42tps/evidence/t6-audit-service-timing-20261103/`
  also contains the server log and output. They were produced by:

  ```sh
  SPLASH_EXPERT_SERVICE_TIMING=1 REQUESTS=1 STAGING_LANES=1 \
    ruby spec/splash-iq3-cache-split-42tps/tools/screen.rb \
    spec/splash-iq3-cache-split-42tps/evidence/t6-audit-service-timing-20261103 18791
  ```

  Status deltas: 128 outputs, 13,052.87554 ms wall, 9.806268324 tok/s,
  28,208,431,104 B demand-source reads, 9,381.284685 ms summed demand-batch
  elapsed, 9,693.000363 ms summed host-step work. Request was diagnostic;
  physical I/O and OS footprint were not measured. Swap used decreased by
  24 MiB between its recorded snapshots. Do not equate sums to exposed wall.
- `runtime/metal/MetalBackend.mm` reports command GPU duration as a span;
  decode `ExpertStore.cpp` uses `HostStepGpu::Awake` and deferred host steps
  can overlap useful GPU work. Dispatch profiling suppresses host-step timing.
  Correlated normal-path timing and independent trace-off rates are necessary.
- The saved `warm-requests.out` reports cumulative status rates after requests
  2 and 3. Differencing `decode_wall_ms` yields individual rates about
  9.80 / 9.30 / 9.33 tok/s, not 9.53 / 9.54 / 9.47. The one-lane screen has
  4,385 slots versus 4,073 for four lanes, so that comparison is confounded.
- An independent short replay at the measured 8,669,642,752 B arena cap
  estimated 29.951 GB source payload for 86 L1 slots/block versus 30.290 GB
  for 60 L1 + 1,248 weighted L2; a fitted per-layout allocation reduced the
  baseline by about 1%. Held-out 32-output fits improved roughly 1–2% against
  the current baseline, not a demonstrated speedup. These results are source
  payload estimates and do not establish physical traffic or long-run bounds.
  The 11.96 GB equal-byte layout study and its held-out regression are recorded
  in `../splash-iq3-expert-prefetch-50tps/evidence/t6r-cache-layout-screen-20261103.md`.
- No model, benchmark or tests were run while writing this spec. T0 must
  capture durable, validated identities and receipts before implementation.
- An independent read-only draft review corrected the blanket rejection of
  traffic increases, the up-front full-trace requirement, the circular growth
  gate, missing 2,048-token prefill measurement, ambiguous burn repeats,
  concurrent helper-footprint/swap sampling, and the invalid-timing gate.
  Candidate work may follow a bounded initial held-out capture; full
  context/mode evidence remains mandatory before acceptance.
