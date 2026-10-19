# Tasks: hybrid CPU+GPU decode to 18 tok/s

Status legend: `[ ]` open · `[~]` in progress · `[x]` done · `[!]` rejected or
blocked. Every completed task records its commit hash, tests, sabotage failure,
and material measurements here immediately.

This spec began as a specification-only request on 2026-10-19. The user
explicitly authorized full implementation afterward; proceed through its gates.

- [x] **T0 — Pin the baseline and critical-path ledger.**
  - **Files:** `spec/hybrid-cpu-gpu-decode-18t/implementation_notes.md` and
    evidence links only.
  - **Intent:** Reconcile exact 512/16k evidence, exact projection bytes, active
    production kernels, sampler path, and corrected 54.0 ms mission budget.
    Label unmatched historical runs explicitly; do not rerun a model merely to
    replace usable evidence.
  - **Test:** Source census must reproduce the selected projection families and
    byte totals. Sabotage one family classification and prove the ledger check
    fails before restoring it. **Result:** clean jq census passed; relabeling
    `gate_proj` failed with `family gate_proj missing/misclassified: expected
    2601123840 bytes`. Restored census passed. Commit: `a3530d56`.

- [x] **T1 — Prove the Metal shared-event and CPU-view capability contract.**
  - **Files:** narrow model-free probe under `crates/engine/examples/` or a
    focused test; `crates/engine/src/weights.rs` read-only inspection; notes.
  - **Intent:** Establish supported APIs for GPU signal, CPU notification, CPU
    completion signal, GPU wait, and visibility of existing shared/mmap-backed
    weight and scratch buffers. No model routing or product worker yet.
  - **Test:** `cargo test -p kaplumba-kernels --test shared_event_contract --
    --nocapture` — 2 passed, including one-shot + 60 increasing-value handoffs,
    host-visible GPU/CPU writes, wrong-value 50 ms timeout and rescued GPU wait.
    Existing `cargo test -p kaplumba-engine
    no_copy_views_exclude_unrelated_pages_and_check_boundaries --lib` — 1 passed.
    Test deliberately listened for value 99 while only value 1 was signaled; it
    timed out and the test rescued the command with value 2. Commits:
    `1576a41c`, `9f706e60`.

- [x] **T2 — Implement and prove the exact host EXL3 decode primitive.**
  - **Files:** `crates/engine/src/exl3.rs`,
    `crates/engine/tests/hybrid_decode_exact.rs`,
    `crates/engine/tests/exl3_format.rs`, and
    `crates/engine/tests/probe_dequant_a2_algebra.rs`; no production routing or
    shipped Metal entry point.
  - **Intent:** Add independent scalar and AArch64 SIMD forms of the active
    3-bpw MCG decode, including exact half behavior.
  - **Test/result:** `hybrid_decode_exact` passed all 65,536 states in all 8
    vector lanes plus 4,096 packed windows across shifts 1/2/3/4/15/16/30/31;
    scalar MCG, vector MCG, Plain, AArch64 SIMD, and production Metal bits
    agree. `exl3_format` 6 passed/1 ignored, A2 probe 18/18, `linear_metal`
    9/9. Multiplier and low-half-bit sabotages both failed the Metal oracle
    with state/CPU/Metal diagnostics; both were restored. Commit: `4d4812a8`.

- [x] **T3 — Build an exact CPU output-tile GEMV oracle and gate families.**
  - **Files:** model-free test/probe under `crates/engine/tests/` or
    `crates/engine/examples/`; host views in `weights.rs` only if required.
  - **Intent:** Compute complete 16-row tiles and the active SK2 partial layout
    without changing accumulator order or copying the checkpoint.
  - **Test:** Gate/Up, Down/O, QKV, tails, production dimensions, NaN-prefilled
    full writes, canaries, and raw-FP32 plus finalized-FP16 comparison against
    production Metal. Sabotage a packed address, split boundary, and output
    store independently; each must fail diagnostically.
  - **Result:** `crates/engine/tests/hybrid_gemv_exact.rs` matches the
    production one-column SK2 interleaved kernel bit-for-bit for toy loop
    boundary cases and Gxma Down/O shapes (K,N)=(21_504,5_376) and
    (5_376,5_376), including the production SK2 finalizer. Fused Gate/Up
    matches raw partials at (5_376,21_504), including the production co-GELU
    finalizer fed by both CPU and production partials. The active fused QKV
    candidate at (5_376; 8_192/4_096/4_096) is disqualified: production-vs-CPU
    comparison found 13,731/6,864/6,900 raw partial mismatches and
    10/5/10 finalized-half mismatches across Q/K/V; it remains GPU-only.
    NaN prefill and post-output canaries are checked. Safe packed-K-tile swap
    and split swap each failed with raw-partial bit diagnostics; offsetting the
    exact production kernel's output store failed the canary. Final clean
    command: `cargo test -p kaplumba-engine --test hybrid_gemv_exact --
    --nocapture` — 3 passed, 0 failed, 38.27 s. No model loaded. Implementation
    commit: `0b8c4e46`.

- [~] **T4 — Measure CPU-only feasibility and choose eligible families.**
  - **Files:** T3 probe and evidence; no product code.
  - **Intent:** Measure scalar/SIMD and 1/2/4/6/8/9-worker throughput on rotating
    production-shape data; attribute decode, accumulation, and memory costs.
  - **Test/gate:** proposed CPU share finishes at least 20% before the GPU time
    it would remove. Record bytes/s, codes/s, rows/s, p50/p95, core placement,
    power/thermal observations. Mark each family eligible or rejected.
  - [x] **T4a — Add SIMD parity and release throughput probe.**
    - **Files:** `crates/engine/tests/hybrid_gemv_exact.rs`, this checklist, and
      `implementation_notes.md`.
    - **Result:** Scalar/SIMD partials compare bit-for-bit on production O,
      Down, Gate, and Up shapes, and both candidates compare against production
      Metal. The release CPU-only probe covers 1/2/4/6/8/9 workers and scalar/SIMD
      decode. Corrupting one SIMD-decoded value fails at `(K,N)=(32,16)` with an
      exact raw-partial mismatch. Clean release oracle: 3 passed, 1 ignored.
      Exploratory 9-worker SIMD medians: O 9.525 ms, Down 33.015 ms, paired
      Gate/Up 61.858 ms. This is not the T4 eligibility result: only two
      rotations/five samples, per-sample thread creation, no measured thermal
      trace, and no same-run CPU-share/GPU-removed deadline comparison.
      Commit: `4afb009d`.

- [ ] **T5 — Measure one- and 60-boundary synchronization cost.**
  - **Files:** T1 probe/evidence; no product projection routing.
  - **Intent:** Measure the actual dependency protocol first with no arithmetic,
    then with realistic shared-buffer writes and a persistent worker pool.
  - **Test/gate:** no lost wakeup/deadlock/stale read; total 60-boundary overhead
    below 3.0 ms median and 5.0 ms p95. Deliberately suppress one CPU completion
    and prove bounded timeout/diagnosis. If the gate fails, quantify whether any
    sparse-layer ceiling can still save 13.3 ms; otherwise close the axis.

- [ ] **T6 — Run the concurrent CPU+GPU split sweep.**
  - **Files:** model-free probe, source-derived range-limited Metal candidates,
    evidence; no production selector.
  - **Intent:** Sweep aligned CPU tile fractions 1/32 through 1/4 for every T4
    eligible family while measuring unified-memory contention and deadline
    margin.
  - **Test/gate:** exact raw/final output and fail-first partition corruption;
    interleaved GPU A / hybrid B / GPU A with rotating buffers. Require >=12%
    projection gain, >=3x A/A noise, >=20% CPU deadline margin, and no
    unexplained GPU collapse. Remove losing candidate source before commit.

- [ ] **T7 — Produce the conservative mission ledger and go/no-go decision.**
  - **Files:** `spec.md`, `plan.md`, `tasks.md`, and implementation notes if
    measured reality changes scope.
  - **Intent:** Combine T4-T6 measurements with unchanged work, without adding
    best cases from incompatible runs.
  - **Test/gate:** conservative saving >=13.3 ms/token and predicted total <=54.0
    ms at 512. If not, close the axis as a measured negative. Amend the spec
    before any scope change.

- [ ] **T8 — Add default-off hybrid runtime infrastructure.**
  - **Files:** `crates/kernels/src/encoder.rs`, `crates/engine/src/model.rs`,
    `crates/engine/src/weights.rs`, focused worker/event/routing tests.
  - **Intent:** Persistent bounded worker pool, immutable per-model plan, event
    lifecycle, borrowed CPU weight views, metrics, M4 Pro device gate, and
    GPU-only fallback. No projection family is enabled by this task.
  - **Test:** worker startup/shutdown, model reload, cancellation, unsupported
    device, injected pre-submit event failure, injected worker failure, timeout,
    no allocation on token hot path, and fail-first selector sabotage.

- [ ] **T9 — Integrate the first measured winning projection family.**
  - **Files:** `linear_repacked.metal`, `linear.rs`, `model.rs`, exact projection
    and route tests.
  - **Intent:** Add only the T6-winning tile-range route, default-off, retaining
    the existing finalizer and all fallback paths.
  - **Test:** complete raw/final exactness suite, committed golden digest,
    `live_kernel_bit_exact`, `fused_bit_exact`, canaries, tails, fail-first
    output/partition sabotage, and isolated concurrent timing reproduction.

- [ ] **T10 — Add another projection family only if the mission ledger needs it.**
  - **Files:** family-specific Metal/Rust routing and tests named before work.
  - **Intent:** Extend only to a T6-qualified family whose measured incremental
    saving is necessary for R8. LM head stays GPU-only unless its own T4/T6
    evidence passed.
  - **Test:** same gates as T9 plus an updated non-additive concurrent ledger.

- [ ] **T11 — Run exact 512-context acceptance.**
  - **Files:** evidence and notes; product changes only if a discovered defect is
    first reflected in spec/plan/tasks.
  - **Intent:** Prove >=18.00 tok/s sampled and greedy non-regression.
  - **Test:** >=5 interleaved A/B pairs, 256 generated tokens, exact fixture and
    sampler settings; token/RNG identity; median/range/paired ratios; CPU/GPU
    waits; p95 latency; zero swap growth. Profile separately for attribution.

- [ ] **T12 — Run long-context, memory, responsiveness, and thermal acceptance.**
  - **Files:** evidence, `memory_proof` extensions only if necessary, notes.
  - **Intent:** Prove >=15.50 tok/s at exactly 16,384 starting positions and
    validate operational safety.
  - **Test:** >=5 interleaved pairs; greedy control; `/usr/bin/time -l` physical
    footprint at 512/16k; system/process swap; UI/terminal responsiveness; and
    a 1,024-token soak whose control-corrected final quartile is within 3% of
    the first.

- [ ] **T13 — Decide default promotion and close the specification.**
  - **Files:** routing/docs/spec records.
  - **Intent:** Promote only on validated M4 Pro if T11/T12 pass; retain opt-out
    and automatic GPU-only fallback. Otherwise remove product routing and retain
    the negative evidence/harness.
  - **Test:** default/opt-out/unsupported-device routing, clean full relevant
    suites, acceptance table completed, all tasks committed, open questions
    empty.
