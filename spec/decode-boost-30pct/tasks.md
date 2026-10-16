# Ordered research and optimization checklist

The user authorized implementation on 2026-10-16. Complete one task at a time, run the stated checks, update this file immediately with completion and commit hash, update `implementation_notes.md`, and commit that task before starting another. Target acceptance is ≥19.50 tok/s at 512 prefilled KV positions and ≥18.00 tok/s at 16,384, using sampled `decode_tok_s` at temperature 1.0/top-k 64/top-p 0.95. Continue optimizing if a measured ceiling is below either target.

- [x] **T-spec — Reconcile the spec with confirmed implementation scope.** Commits: `c115964`, `2b68aa7`.
  - **Files:** `spec/decode-boost-30pct/spec.md`, `plan.md`, `tasks.md`, and `implementation_notes.md`.
  - **Intent:** Record user authorization, exact sampled performance targets, measurement context, and the ban on speculative decoding, n-gram lookup, and other shortcuts. Preserve the existing safe optimization scope.
  - **Check:** Cross-check target thresholds, context semantics, sampler settings, no-shortcut restrictions, task sequence, and requirement-to-task mapping across all three spec documents.

- [x] **T0 — Reuse established baseline and prove the live production path.** Commit: `b52d2e9` (source/evidence audit; no model benchmark repeated).
  - **Files:** Inspect `crates/engine/src/chat.rs`, `crates/engine/src/sampler.rs`, `crates/engine/src/model.rs`, `crates/engine/src/generate.rs`, and existing device sampler/dispatch/path probes; record source evidence in `spec/decode-boost-30pct/implementation_notes.md`.
  - **Intent:** Reuse the completed baseline from `spec/native-mtp-decode-30pct/evidence/baseline.csv` and its notes; do not repeat baseline benchmarks or add a duplicate context harness. Pin its revision, checkpoint, Metal flags, sampler branch, fused-cache branch, and measured rates. Verify temperature 1/top-k 64/top-p .95 uses device sampling and the pipelined path here. Record the existing sampled long-context rate (12.990 tok/s at 16,384) and nearest short sampled results (14.199–14.39 tok/s); the latter are prior short-context runs, not an exact 512-key baseline.
  - **Test:** Static source/dispatch-path audit only; no model-loading baseline run. Confirm exact live Gate/Up kernel from source and existing dispatch probes. No engine behavior changes in this task.

- [x] **T1 — GEMV live-path load-scheduling candidate.** Commit: `545ea32` (closed without a source change; independent loads already precede dequantization).
  - **Files:** `crates/kernels/src/linear_repacked.metal`; relevant Rust selection/binding file under `crates/kernels/src/` (identify in T0); direct coverage in `crates/engine/tests/linear_metal.rs` or a narrowly named new integration test; benchmark evidence in `implementation_notes.md`.
  - **Intent:** Production Gate/Up dimensions select `linear_gemv_ishizuki_k3_fused2_2col`; `fused2_co` is shadowed. Source inspection shows all four independent packed-weight `uint2` loads for the two K tiles and two columns are issued before the first extraction. No additional load-hoist edit is available without changing the pipeline schedule; proceed to the distinct tile-unroll experiment.
  - **Test:** Audited the live Metal body and prior load-scheduling measurements in `spec/decode-20tps-memory-side/implementation_notes.md` (T4.1, F3). No kernel changed, so no direct parity test or benchmark was run.

- [x] **T2 — Compiler-unroll candidate gate (closed; invalid fixture).** Prior investigation commits: `f58bfb8`, `ce60944`, with status clarified in `4945f3e`.
  - **Files:** `crates/kernels/src/linear_repacked.metal`; relevant `crates/kernels/src/` dispatch selection; `crates/engine/tests/linear_metal.rs` or a narrowly named new direct test; `implementation_notes.md`.
  - **Intent:** Test a two-iteration compiler unroll on the original 16-tile K loop in the live `linear_gemv_ishizuki_k3_fused2_2col` kernel. Keep the loop body, tile ownership, tail, `fastMathEnabled`, FMA contraction, MCG extraction semantics, and output reduction ordering unchanged. This is isolated from T1.
  - **Test:** The prior 128/21,504 raw-bit mismatch is invalid evidence: the fixtures were row-major for a column-major kernel. A corrected packed layout still yielded non-finite synthetic output and the separate dynamically compiled no-pragma comparator wrote canonical NaNs, so no candidate parity conclusion is valid. The pragma has been removed and this candidate was rejected without a performance claim. T2b supplies a distinct schedule candidate with an independent oracle. No model baseline was rerun.

- [x] **T2b — Independent-column GEMV dequant scheduling candidate.** Commit: `4a44332` (correctness gate complete; no performance claim).
  - **Files:** `crates/kernels/src/linear_repacked.metal`; `crates/engine/tests/fused_mlp_quad_words.rs`; existing production-shape write coverage in `crates/engine/tests/linear_metal.rs`; `implementation_notes.md`.
  - **Intent:** Interleave the two independent output columns' MCG dequantization while preserving each FP accumulator's exact update order. Avoid the unvalidated pragma-only candidate.
  - **Test:** The source-derived comparator restores the pre-candidate accumulator schedule and storage declaration. Candidate matched raw f32 bits against the independent pre-change schedule and separate projections at K=16/256/592. Fail-first candidate accumulator corruption failed raw parity at K=256; restoration passed all cases. Existing production-shape output write coverage is in `linear_metal.rs` and passed in the prior 10/10 suite. No model benchmark was run.

- [ ] **T2c — Recheck the compiler-unroll candidate with an independent oracle.**
  - **Files:** `crates/kernels/src/linear_repacked.metal`; `crates/engine/tests/fused_mlp_quad_words.rs`; `implementation_notes.md`.
  - **Intent:** Isolate `#pragma unroll(2)` on the live K loop from T2b's independent-column schedule. Compile a no-pragma comparator from the same candidate source and prove raw f32 equality at K=16/256/592. The earlier pragma trial had an invalid comparator and yielded no verdict.
  - **Test:** Require fail-first corruption of the pragma candidate to fail raw-output parity. Measure only the candidate after correctness; reuse native-MTP baseline evidence.

- [x] **T3 — Gate/Up tensor offset and order audit (Q1; moot as posed).** Commit: `f4c5d03`.
  - **Files:** New focused probe under `crates/engine/tests/` only if no existing probe supports the controlled test; read-only audit of `crates/engine/src/weights.rs`; `implementation_notes.md`.
  - **Intent:** Determine whether the reported same-shape Gate/Up spread applies to the live path. Do not alter persistent weight layout or model loading based on a dead-kernel measurement.
  - **Evidence:** `spec/decode-20tps-memory-side/findings/F3-live-kernels.md` shows the reported pair used `_colmajor_2col`, which is not called in production. Live Gate/Up uses `fused2_2col`; per-shape bandwidth varies with bytes per threadgroup. The historical placement hypothesis is moot as posed. No new model or kernel benchmark was run.

- [x] **T4 — Verify current launch fusion and locate any remaining launch-bound work.** Commit: `47c58dc`.
  - **Files:** Inspect `crates/engine/src/model.rs`, `crates/kernels/src/elements.metal`, `crates/engine/tests/perf_probe_dispatch_census.rs`, `crates/engine/tests/perf_probe_fusion_census.rs`, and `crates/engine/tests/norm_rope_qkv_bit_exact.rs`; update `implementation_notes.md`. Modify source only under a separately reviewed amendment if a new redundant launch is found.
  - **Intent:** Confirm the default `norm_rope_qkv_cache` route and its fallback. Cache append folding is already implemented, so do not repeat it as new work or claim 60 launches saved. Use the measured dispatch census to identify actual remaining single-threadgroup/launch overhead.
  - **Evidence:** Source audit of `crates/engine/src/model.rs` confirms fused cache append is selected by default for decode. `cargo test -p kaplumba-engine --test perf_probe_dispatch_census census_reproduces_the_shipped_decode_shape -- --exact --nocapture` passed with 750 dispatches/step and 124 single-threadgroup dispatches. `cargo test -p kaplumba-engine --test norm_rope_qkv_bit_exact norm_rope_qkv_cache_is_bit_identical_to_separate_append -- --exact --nocapture` passed. No remaining safe fusion was identified; source unchanged and no model benchmark run.

- [x] **T5 — Grouped-query V reuse in attention (already present).** Commit: `1ac6d04`.
  - **Files:** `crates/kernels/src/attention.metal`, `crates/kernels/src/attention.rs`, `crates/engine/tests/attention_metal.rs`, `crates/engine/tests/attention_single_pass_bit_exact.rs` or a focused new decode-attention test, and `implementation_notes.md`.
  - **Intent:** Determine whether another V staging optimization is needed. The active `attention_decode_flash_512_8` path already batches heads sharing a KV head in one threadgroup, so no duplicate staging candidate was justified.
  - **Evidence:** The direct full-shape test covers 17 key/split combinations through 24,576 keys and passed with maximum fp16 difference 0.000488 (existing tolerance 0.005). Shifting the V source index by one half failed at keys=64/splits=1 with difference 0.016357; after reverting, the test passed. No source change or model baseline run.

- [ ] **T6 — End-to-end target acceptance and continued optimization.**
  - **Files:** `spec/decode-boost-30pct/implementation_notes.md`; benchmark harness files only if T0 established an existing harness is insufficient.
  - **Intent:** Combine only independently correct, repeatably beneficial candidates. Meet ≥19.50 tok/s at exactly 512 prefilled KV positions and ≥18.00 tok/s at exactly 16,384 positions in normal chat, with greedy and sampled correctness and resource requirements intact.
  - **Test:** Run at least five valid uninstrumented candidate samples for each exact KV context in sampled mode. Launch directly without `gpuq`, verify no other model process is active, and retain the engine lock. Report every sample, median/spread, revision, checkpoint, runtime/compiler flags, context and per-layer KV lengths, sampler path, physical footprint, and swap delta. Reuse established baseline runs; do not rerun them. Compare greedy token sequences and fixed-seed sampled outputs against existing baseline evidence where available. AC5 passes only if both sampled throughput targets pass; if not, report the measured ceiling as diagnostic evidence and continue optimizing. No forbidden shortcut is allowed.
