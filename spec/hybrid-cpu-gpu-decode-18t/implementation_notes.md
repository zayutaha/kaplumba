# Implementation notes: hybrid CPU+GPU decode to 18 tok/s

## 2026-10-19 — Specification only

- User confirmed every clarification default: hybrid CPU+GPU output-row
  partitioning is authorized as a research axis; pure Rust plus raw Metal;
  absolute bit exactness; unchanged 3.0/6.0-bpw checkpoint; no lookup table,
  pattern/prefetch work, format change, or second checkpoint; M4 Pro-specific
  optimization with GPU-only fallback.
- Primary acceptance: exactly 512 starting KV positions, 256 generated tokens,
  temperature 1.0, top-k 64, top-p 0.95, seed 42, median >=18.00 tok/s over at
  least five interleaved A/B pairs. Long acceptance: exactly 16,384 starting KV
  positions and median >=15.50 tok/s. Greedy is byte-identical and may regress
  by no more than 1% in median throughput.
- CPU budget: at most nine performance workers, leaving one performance core
  and all efficiency cores unclaimed. Higher generation-time package power is
  acceptable only if the 1,024-token soak does not thermally collapse.
- Pre-integration gates: CPU share completes with >=20% deadline margin;
  60-boundary synchronization costs <3.0 ms median/<5.0 ms p95; concurrent
  projection gain >=12% and >=3x A/A noise; conservative mission ledger saves
  >=6.5 ms and predicts <=54.0 ms/token.
- Current relevant implementation facts: weights use shared Metal arena buffers
  (`crates/engine/src/weights.rs:89-245`) or mmap-backed `StorageModeShared |
  HazardTrackingModeUntracked` views (`weights.rs:1827-1861`); production SK2
  raw dispatch is in `crates/kernels/src/linear.rs:2582-2635`; active 3-bpw
  state/decode helpers are in `crates/kernels/src/linear_repacked.metal:58-129`.
- A read-only Copilot critique agreed the idea is physically plausible only in
  a narrow window. Its strongest falsifiers were shared-bandwidth contention,
  CPU completion becoming the critical path, and 60 handoffs consuming the
  entire 6-7 ms target saving. Those concerns became R5-R8 and T4-T7.
- No implementation, test code, model load, GPU run, or performance claim was
  made while drafting this specification. Existing unrelated untracked files
  were left untouched.

## 2026-10-19 — T0 baseline and ledger

- Reconciled the exact 512-token baseline from
  `spec/decode-boost-30pct/evidence/candidate/t2m-short/samples.txt`: median
  14.863 tok/s (14.857–14.868), equivalent to 67.28 ms/step. The corresponding
  long series in `candidate/t2m-long/samples.txt` is 13.277 tok/s
  (13.272–13.286). Both use 256 generated tokens and the specified Gxma-repacked
  sampled settings.
- Retained T79 as a secondary candidate, not the resource-clean baseline:
  14.946 short and 13.345 long, but system swap rose from 1,239.12 MiB to a
  2,123.31 MiB peak during the series (`candidate/t79-combined-sg4/summary.txt`).
  Its short improvement over T2m is only 0.083 tok/s and does not establish the
  task's zero-system-swap acceptance.
- Corrected R8 and the plan's mission gate: 18 tok/s is 55.556 ms/step; the
  54.0 ms integration ceiling requires 13.28 ms saved from 67.28 ms, rounded up
  to 13.3 ms. The previous 6.5 ms gate was inconsistent with this baseline.
- Exact trellis census from
  `~/.kaplumba/models/Gxma-repacked/quantization_config.json`: Gate
  2,601,123,840 B; Up 2,601,123,840 B; Down 2,601,123,840 B; Q 1,156,055,040 B;
  K 454,164,480 B; V 412,876,800 B; O 1,156,055,040 B; LM head
  1,056,964,608 B. Gate+Up=5,202,247,680 B; QKV=2,023,096,320 B; all listed
  trellis=12,039,487,488 B. Complete streamed decode weights are
  12,058,001,636 B including auxiliary tensors; these totals are not
  interchangeable.
- T79's trace selected
  `linear_gemv_ishizuki_k3_fused3_sk2_sg4_v8` for fused QKV and
  `linear_gemv_ishizuki_k3_colmajor_1col_sk2_interleaved` for the MLP/down
  candidate. The fused Gate/Up production path is
  `linear_gemv_ishizuki_k3_fused2_2col_sk2`; see `linear.rs:2582-2635` and
  `:2720-2790`. Sampled chat selects device sampler params and pipelines when
  supported (`chat.rs:861-881`); default top-k is 64.
- Fail-first ledger check: jq aggregation passed for the clean checkpoint
  census; changing the extracted `gate_proj` classification to
  `corrupted_gate` exited nonzero with
  `family gate_proj missing/misclassified: expected 2601123840 bytes`; rerunning
  the clean assertion passed. Command logic enumerated `.tensor_storage`,
  grouped `.trellis` payloads by tensor-family suffix, and asserted Gate/Up/Down
  totals plus Q+K+V. No persistent test/code file was necessary for this
  read-only evidence-ledger task.
- T0 exact active-route evidence is bounded by the recorded T79 trace and
  `linear.rs` source anchors. It is not a claim that every family was traced on
  the current build. The next capability task must independently validate the
  production APIs before any integration.

## 2026-10-19 — T1 shared-event and CPU-view capability

- Added `crates/kernels/tests/shared_event_contract.rs` and test-only `block`
  dependency. Metal 0.33 exposes `SharedEventRef::notify`, CPU
  `set_signaled_value`, GPU `encode_signal_event`/`encode_wait_for_event`, and
  `SharedEventListener::from_queue_handle`; a process-global libdispatch queue
  is used for notification callbacks. This required no production runtime API.
- `cargo test -p kaplumba-kernels --test shared_event_contract -- --nocapture`:
  2/2 passed. Test does one GPU→host notify/read, host write/signal, then a GPU
  wait/read; performs 60 additional increasing-value handoffs; asserts exact
  host/GPU sentinel visibility and no sequence overflow. The test took 18.34 s
  including pipeline creation and completion waits; this is protocol evidence,
  not a synchronization-cost measurement (that is T5).
- Fail-first event check: listener registered for value 99 while GPU signaled
  1; `recv_timeout(50 ms)` expired as expected, then host signal 2 released the
  intentionally event-blocked command and it completed. This tests a wrong
  value and bounded recovery without leaving a blocked queue behind.

## 2026-10-19 — T3 CPU output-tile GEMV oracle

- Added model-free `crates/engine/tests/hybrid_gemv_exact.rs` for the active
  `linear_gemv_ishizuki_k3_colmajor_1col_sk2_interleaved` path. It decodes
  packed MCG tiles once per output tile and mirrors the production SK2 split,
  SG=8 assignment, doubled-unroll/tail schedule, lane/quadrant dot groups,
  shuffle-add order, and threadgroup reduction. Decoded weights are rounded
  through f16 before the `dot` to match observed production operand behavior.
- One-column exact/raw+finalized-half cases:
  (K,N)=(32,16),(256,16),(512,32),(1024,16),(5376,5376),(21504,5376).
  These exercise split/tail boundaries, multiple N tiles, doubled unroll, and
  Gxma O/Down production dimensions. NaN-prefilled raw output and a 32-word
  trailing canary are checked. `linear_finalize_simd_sk2` was dispatched on
  the production-sized cases and its FP16 output matched an independent
  scalar butterfly transform.
- Fused Gate/Up exact/raw+finalized-half case: K=5376, N=21504 for both
  matrices, plus K=512,N=32 loop-boundary fixture. The CPU oracle keeps the
  production fused2 two-bank double-unroll accumulators separate and combines
  them before its tail, matching the Metal statement order. Both raw arrays
  match exactly. The production `linear_finalize_gated_gelu_simd_sk2` was run
  on the Metal and CPU partial buffers; finalized FP16 outputs were identical.
  An initial one-bank CPU draft failed at production shape by 32 raw-bit units;
  separating banks reduced but did not remove the discrepancy until their
  combination was moved before the tail. The corrected oracle passes.
- Active fused QKV candidate test: K=5376, N=(8192,4096,4096). CPU schedule
  mirrors SG4/8 virtual-lane assignment and the aligned split (160 K tiles +
  176 K tiles). It is explicitly a negative eligibility test: raw mismatches
  were Q/K/V = 13,731/6,864/6,900; finalized FP16 mismatches = 10/5/10.
  First failures were Q raw split0/output2 CPU `0x422bf6e4` vs Metal
  `0x422bf6e2`, Q final output493 `0x3bff` vs `0x3bfe`; K final output760
  `0x4b9c` vs `0x4b9b`; V final output205 `0xb07e` vs `0xb07d`. Keep fused QKV
  GPU-only. Repeated FMA spelling experiments did not produce an exact
  candidate. This result is recorded in spec/plan and excludes QKV from T4-T6
  unless a new exact candidate passes T3.
- Fail-first checks on the actual one-column production path: swapping
  adjacent K-tile addresses failed at split0/output0 (CPU bits 3210676356,
  Metal 3201777568); swapping CPU split starts failed at the same slot (CPU
  3204332600, Metal 3201777568); offsetting the actual named kernel's output
  store by one failed the trailing canary for (32,16). An earlier +1-word
  address mutation hit slice bounds rather than the numerical assertion and
  was replaced with a safe adjacent K-tile swap. One store mutation initially
  landed in a neighboring kernel due an ambiguous patch context; reverted and
  repeated with the exact entry-point context, which then failed the canary.
- Final clean command: `cargo test -p kaplumba-engine --test hybrid_gemv_exact
  -- --nocapture` — 3 passed, 0 failed, 38.27 s. This is synthetic Metal work;
  no checkpoint/model was loaded. It is not a throughput benchmark. T3 commit:
  `0b8c4e46`.
- `cargo test -p kaplumba-engine
  no_copy_views_exclude_unrelated_pages_and_check_boundaries --lib -- --nocapture`:
  1/1 passed. Existing fixture confirms a no-copy mmap view's contents and
  pointer refer to the mapped shard; `weights.rs:1827-1861` creates the view
  with `StorageModeShared | HazardTrackingModeUntracked`. This task did not
  change weight-loader code or introduce an alternate host mapping.
- Workspace `cargo fmt --all -- --check` is not a usable gate at this revision:
  it reports formatting differences across unrelated pre-existing files.
  The new integration test was formatted directly with `rustfmt --edition 2021`.
- No model was loaded. The probe uses only small test buffers and raw Metal.

## 2026-10-19 — T2 exact EXL3 decode primitive

- Added independent scalar MCG decode, vector-helper decode, eight-code 3-bpw
  window decoders, and an AArch64 NEON 4-state candidate in
  `crates/engine/src/exl3.rs`. The scalar generic CPU path now sums the two
  exactly represented binary16 inputs in f32; it does not round the sum back
  to f16. This behavior was measured against the production MSL helper, not
  inferred from the source-level `half` spelling.
- Added `crates/engine/tests/hybrid_decode_exact.rs`. It compiles the committed
  `linear.metal` + `linear_repacked.metal` source and appends only test entry
  points. The oracle checks all 65,536 states for scalar MCG and Plain paths,
  all 65,536 state values in each of the eight vector positions, 4,096 random
  packed windows across shifts 1, 2, 3, 4, 15, 16, 30, and 31, and raw vector
  state extraction. Scalar/vector outputs are compared by f32 bits. No shipping
  Metal helper or runtime route changed.
- Oracle-harness dead end: indexing a Metal `float4` with a runtime lane in the
  test-only kernel returned inconsistent lane values. Replace dynamic indexing
  with explicit `.x/.y/.z/.w` selection. The strengthened oracle then passed;
  this was a test harness defect, not a production-kernel mismatch.
- The production MSL oracle established f32-sum output bits for the vector
  helper as well as the scalar helper, despite the vector helper's intermediate
  `half2` source type. `probe_dequant_a2_algebra.rs` now transcribes and
  sabotages that observed behavior. Its exact number of distinct outputs is
  27,548 (15-bit minimum index; 128 KiB fp32 table), replacing the stale
  half-rounded 10,746 / 14-bit / 64 KiB accounting. The other source-census
  assertions now cover six `extract_bits` windows, two cross-word windows,
  four half2 expressions, and eight output lanes.
- Fail-first exactness checks: changing the MCG multiplier caused
  `hybrid_decode_exact` to fail; flipping bit 0 of the decoded low half failed
  with `scalar MCG decoder has Metal mismatches` and the first state/CPU/Metal
  triples. Both mutations were reverted before final verification.
- Tests: `cargo test -p kaplumba-engine --test hybrid_decode_exact -- --nocapture`
  passed (1/1; includes scalar/vector state sweeps and randomized windows);
  `cargo test -p kaplumba-engine --test exl3_format -- --nocapture` passed
  (6 passed, 1 ignored model fixture); `cargo test -p kaplumba-engine --test
  probe_dequant_a2_algebra -- --nocapture` passed (18/18);
  `cargo test -p kaplumba-engine --test linear_metal -- --nocapture` passed
  (9/9). Metal checks use synthetic buffers only. No model was loaded and no
  performance claim is made by T2.

## 2026-10-19 — T4a CPU GEMV parity and preliminary throughput

- Added an AArch64 SIMD decode option to the CPU output-tile transcription and
  compared its raw partials bit-for-bit against both the independent scalar
  transcription and production Metal on O, Down, Gate, and Up production
  shapes. The existing negative QKV eligibility test still detects raw and
  finalized-half differences.
- Fail-first: temporarily replaced the first decoded SIMD value in every tile
  with `0.0`. `cpu_tile_candidate_matches_production_sk2_raw_partials` failed at
  `(K,N)=(32,16)` with `scalar/SIMD CPU GEMV mismatch`; the differing raw bits
  were printed. The sabotage was reverted. Clean command:
  `cargo test --release -p kaplumba-engine --test hybrid_gemv_exact --
  --nocapture` — 3 passed, 1 ignored, 1.36 s. No model loaded.
- Exploratory throughput command:
  `cargo test --release -p kaplumba-engine --test hybrid_gemv_exact
  t4_measure_scalar_and_simd_cpu_throughput -- --ignored --nocapture`.
  It uses two synthetic packed-weight rotations, five samples, output ranges
  distributed over 1/2/4/6/8/9 newly spawned scoped threads, and production
  shapes. At nine workers, scalar/SIMD p50 / maximum-of-five milliseconds were:
  O 9.187/10.314 vs 9.525/9.581; Down 34.136/34.946 vs 33.015/34.846;
  paired Gate/Up 67.468/70.604 vs 61.858/63.542. These maxima are not robust
  p95 estimates. SIMD is shape-dependent; do not generalize its modest Down and
  Gate/Up gains to O.
- The box exposes 10 performance and 4 efficiency cores; nine workers leave one
  performance core and all efficiency cores available. `pmset -g therm` after
  the probe reports no recorded thermal/power warning but provides no live
  temperature/power trace. Only two rotations were used and the harness creates
  threads for every sample, so this is not a cache-cold persistent-pool timing.
- The T4 gate remains open. No matched CPU-share completion vs removed-GPU-time
  comparison exists yet. Current GPU profiling/bandwidth history makes the
  hybrid throughput outlook unfavorable, but only the same-run share deadline
  comparison can close eligibility.

## 2026-10-19 — T4b active production GEMV audit and CPU-share rejection

- Audit found T3/T4's `linear_gemv_ishizuki_k3_colmajor_1col_sk2_interleaved`
  oracle was not the active `encode_gemv_raw_sk2` choice for production shapes
  where `N % 32 == 0`; production selects
  `linear_gemv_ishizuki_k3_colmajor_2col_sk2`. The prior `(K,N)=(5,376,5,376)`
  CPU throughput fixture was QKV-like, not O projection. T4a numbers therefore
  remain historical exploratory data only.
- Fixed `hybrid_gemv_exact.rs` to dispatch active 2-column SK2 for production
  O sliding `(8,192,5,376)`, O full `(16,384,5,376)`, Down
  `(21,504,5,376)`, and toy `(512,32)`; N=16 toy boundary cases retain the
  optional one-column kernel. The CPU transcription uses dual accumulator banks
  for active 2-column dispatch and preserves the GPU's combine-before-tail
  order. Active raw partials match scalar and SIMD bit-for-bit on all tested
  production shapes; Gate/Up co-GELU exactness remains covered.
- Fail-first active schedule test: temporarily disabling dual accumulator banks
  failed at O sliding `(8,192,5,376)`, split 0/output 0, CPU bits
  `3258415845` vs Metal `3258415843`. Restored. Earlier SIMD fail-first is also
  recorded above; setting the first SIMD-decoded value per tile to zero failed
  at toy `(32,16)` with `scalar/SIMD CPU GEMV mismatch`.
- Final exactness command after active-kernel correction:
  `cargo test --release -p kaplumba-engine --test hybrid_gemv_exact --
  --nocapture` — 3 passed, 2 ignored. Synthetic Metal only; no model loaded.
- Cold-ish CPU-only screen command:
  `cargo test -q --release -p kaplumba-engine --test hybrid_gemv_exact
  t4_measure_scalar_and_simd_cpu_throughput -- --ignored --nocapture`. It uses
  four synthetic packed-weight rotations (working sets 66, 132, 173, and 347
  MB), five samples, and newly scoped threads per sample. Nine-worker p50/max5
  ms, scalar vs SIMD: O sliding 10.067/11.267 vs 10.116/10.298; O full
  19.464/20.371 vs 19.062/21.033; Down 32.711/34.668 vs 32.780/32.866;
  Gate/Up 62.916/63.416 vs 62.014/62.996. “max5” is explicitly a maximum,
  not a statistically meaningful p95. Nine-worker CPU bytes/s by family are
  approximately 1.64/1.63 GB/s O sliding, 1.70/1.73 GB/s O full,
  1.33/1.32 GB/s Down, and 1.38/1.40 GB/s Gate/Up (scalar/SIMD).
- Aligned 1/32 SIMD share p50/max5 on nine workers, captured in the previous
  run: O sliding 0.633/0.790 ms, O full 1.096/1.156 ms, Down 1.368/1.441 ms,
  Gate/Up 1.803/1.870 ms. These are thread-spawn-per-sample and warm single-
  fixture share measurements, thus favorable to CPU. For comparison, existing
  production GPU profiles show full O sliding/full 0.0816/0.1584 ms
  (`spec/decode-18tps-sustained/evidence/t10_o_proj_bandwidth.txt`), Down
  0.2115 ms and Gate/Up 0.4147 ms (`.../profile_baseline.txt`). Even computing
  an entire 1/32 row share takes multiple times longer than the entire GPU
  projection, so no concurrent split can satisfy R5's 20% early-finish margin.
  The comparison is cross-run and used only as a conservative rejection; it is
  not a claimed concurrent speedup or same-run latency attribution.
- Hardware reports 10 performance and 4 efficiency cores; benchmark used nine
  workers, with no affinity/pinning. `pmset -g therm` had no recorded warning
  but supplies no live thermal/power trace. No model instance was loaded; the
  GPU lock/memory budget is irrelevant to these synthetic Metal+CPU tests.
- Conclusion: reject CPU ownership for O, Down, and Gate/Up under R5. T5 event
  protocol and T6 split sweeps cannot repair this per-share arithmetic deficit;
  do not implement hybrid runtime routing. T4b commit: `096478c1`; T7 closure
  commit: `7f4d7646`.

## 2026-10-19 — T7 hybrid mission ledger and branch closure

- R5 rejected all candidates, so T5 synchronization and T6 concurrent split
  tests were not run: there is no eligible CPU work to schedule. This is the
  specified early-exit path, not an unmeasured pass.
- At the minimum 1/32 output-tile share, compare measured 9-worker CPU p50s
  (O sliding/full, Down, Gate-Up: 0.633/1.096/1.368/1.803 ms) with historical
  full GPU kernel times (0.0816/0.1584/0.2115/0.4147 ms). Assuming ideal linear
  GPU time reduction, the respective GPU work removed is 0.00255/0.00495/
  0.00661/0.01296 ms; measured CPU completion is 248x/221x/207x/139x slower.
  Larger CPU shares worsen CPU deadline work. The comparison is cross-run and
  a first-order upper bound only; it is not a concurrent latency measurement.
- Since even the optimistic 1/32 case misses its deadline by >100x for every
  family, synchronization and shared-memory contention cannot rescue the axis.
  R8's 13.3 ms/token required mission saving is unattainable; do not build T8-T10
  CPU routing. The overall 18 tok/s acceptance goal remains open and continues
  on the GPU-side `spec/decode-18tps-sustained` track.
- Copilot CLI was consulted without repository access for up to three exact
  GPU hypotheses. Its shift/add multiply alternative repeats T14e's already
  measured partial-product regression; vector2 multiply repeats existing
  component-wise uint4 decode; deeper K interleaving repeats the previously
  tested deeper-unroll/no-cross-iteration-prefetch axis. None constitutes a
  new candidate, so no kernel was changed on that advice alone.
- `scripts/gpuq status` at closure reported no GPU holder, 1.5 GiB top-unused,
  and 1758 MiB swap. No model was loaded.
