# Technical plan: pure autoregressive decode performance

## Design and data flow

This work measures and improves the existing one-token decode path. For each token, the engine reads packed model weights, computes projections and attention over the current unquantized KV cache, applies residual/norm/transform operations, projects the full vocabulary, then samples or selects the next token. The production chat loop already pipelines device sampling for `top_k=64`; this is baseline behavior to verify, not a proposed optimization. The mixed step remains constrained by weight traffic, growing KV traffic, integer dequantization work, serial reductions, launch/host gaps, and attention arithmetic.

Use the exact physical ledger in `spec.md`. It gives transfer lower bounds, not a decomposition of runtime. No component latency targets should be assigned until T0 measures current production dispatches on this checkout. At 16k the complete accounted traffic is 14.239 GB; 18 tok/s requires 256.30 GB/s average for all of it. This is close to wire peak and exceeds the cited sustained copy rate. The target remains mandatory; measured limitations guide continued experiments rather than replacing acceptance.

All experiments use independent variants and paired measurements. First establish correctness on the actual production entry point. Then run an isolated kernel benchmark using real shapes and rotating buffers, then an end-to-end uninstrumented chat A/B. A candidate that improves an isolated microbenchmark but not full decode is rejected. Fast-math and FP accumulation order are fixed to production. Do not change split count, cache format, vocabulary size, sampling semantics, or workload policy to gain speed.

## Investigation sequence and touchpoints

### T0 — Baseline pinning and sampler/path verification

**Touchpoints:** `crates/engine/src/chat.rs`, `crates/engine/src/sampler.rs`, existing device sampler tests under `crates/engine/tests/`, benchmark harness selected during T0, and `spec/decode-boost-30pct/implementation_notes.md`.

Confirm the currently selected pipelined decode path at `chat.rs` around the device-sampling branch (the line number may move). For `temperature=1.0`, `top_k=64`, verify `device_params` is populated, device top-k and draw dispatches are used, and the host does not read logits back between tokens. Confirm the greedy route separately. Record exact checkpoint, build flags, sequence context length, per-layer KV lengths, runtime flags, and baseline performance. A 512-token prompt is not itself proof of a 512-token context; harness evidence must inspect the actual cache lengths. At 16,384 context, full-attention layers should cover 16,384 keys and sliding layers their 1,024-key window.

Use exactly 512 and 16,384 prefilled KV positions, then measure subsequent decode steps using `decode_tok_s`. Use temperature 1.0, top-k 64, top-p 0.95 for primary sampled measurements. Use at least 16 paired uninstrumented baseline samples per context and mode, interleaving candidate and baseline once candidates exist. Launch directly without `gpuq`, first confirming no other model process is active; the engine's GPU lock remains the single-owner guard. Store individual samples, median, spread, memory footprint, swap values, and command lines in implementation notes. Do not claim T0 established a stable baseline if spread is larger than the candidate effect.

### T1 — Isolated `fused2_co` sibling-load hoist

**Touchpoints:** `crates/kernels/src/linear_repacked.metal` around `linear_gemv_ishizuki_k3_fused2_co`; actual dispatch/bindings in the relevant Rust kernel module; existing or new direct kernel tests in `crates/engine/tests/`.

Source inspection indicates this kernel consumes the first output column before issuing all second-column weight loads, while sibling kernels issue independent column loads earlier. However, current dispatch-selection probes report `fused2_co` is shadowed by the two-column path for the default Gate/Up dimensions. T0 must resolve this first. If it is not the live path, do not alter it and claim a production gain: either target an equivalent scheduling issue in the actually selected kernel, or record the experiment as not applicable. Where applicable, test a minimal variant that moves only independent loads earlier. Treat “four versus eight loads in flight” as a source-level hypothesis until verified in generated compiler output; do not claim hardware outstanding-load counts from source syntax alone. Confirm the same function, buffers, dimensions, and compile flags are exercised by the test and benchmark.

Compare raw FP32 output bits before timing. If parity passes, benchmark the Gate/Up production dimensions using rotating data larger than cache, then measure end-to-end. Reject on any bit difference, unrepeatable improvement, or model-wide regression. No hard bandwidth target is assumed.

### T2 — Separate `_tl4` tile-loop scheduling experiment

**Touchpoints:** `crates/kernels/src/linear_repacked.metal`, dispatch selection in the relevant Rust kernel module, direct GEMV tests/benchmarks under `crates/engine/tests/`.

Create an independently selectable four-tile schedule that overlaps independent integer extraction/dequantization work. Preserve each output accumulator's exact update order and production FMA contraction behavior; merely grouping code is not proof of FP identity. Keep this experiment separate from T1 so its contribution can be measured. Inspect compiler diagnostics or generated Metal representation when available for register use/spills; if disassembly is unavailable, state that limitation and rely on performance counters and direct A/B rather than asserting instruction-level effects.

Test extraction ring boundaries, final partial tiles, relevant lane/index cases, production tensors, and raw outputs. Benchmark the same rotating-buffer protocol as T1. Reject any correctness drift, spill-driven occupancy loss, or result within baseline noise.

### T3 — Tensor base-offset and placement audit (Q1)

**Touchpoints:** `crates/engine/tests/` (a focused alignment/placement probe), read-only inspection of `crates/engine/src/weights.rs`, and implementation notes. Modify weight loading only if a controlled result supports it.

Alternate tensor measurement order and vary controlled base offsets while keeping contents, kernel, dimensions, and allocation conditions fixed. Include repeated A/B/A/B order to separate tensor identity from thermal/run-order effects. First reproduce the reported same-shape Gate/Up spread; do not infer memory-channel striping from a single pair. Only if a reproducible offset effect remains should a separate implementation task propose layout/placement changes and their memory-budget impact.

### T4 — Launch/epilogue audit and bounded reduction

**Touchpoints:** `crates/engine/src/model.rs` around fused norm/RoPE/QKV/cache flow; `crates/kernels/src/elements.metal` for `norm_rope_qkv_cache`; related Rust dispatch code and focused tests.

The current checkout already selects the fused norm/RoPE/QKV/cache-append path by default; the separate cache append exists as a fallback. T4 first verifies the selected branch and dispatch census. Do not schedule “fold cache append” as a new optimization or claim 60 launches saved. Identify remaining independent one-threadgroup or launch-bound epilogues from measured traces. Any fusion must preserve output bits, cache destinations, synchronization, and fallback behavior. Implement only a separately specified candidate with measured headroom and user authorization.

### T5 — Grouped-query V reuse experiment

**Touchpoints:** `crates/kernels/src/attention.metal` around the decode MMA/PV loop (the current location is near line 1160); launch/config selection in `crates/kernels/src/attention.rs`; attention correctness/performance tests under `crates/engine/tests/`.

The decode mapping groups query heads that share a KV head in one threadgroup. Inspect whether V loads are duplicated at the device-load level and whether a tile can be shared through threadgroup memory. Prototype staging only if it fits the threadgroup memory and does not lower occupancy. Retain the established 13-split full-attention configuration unless an alternative is independently proven bit-exact; split count can affect floating-point grouping. Compare output vectors/cache behavior exactly and measure attention-only plus end-to-end latency. Additional barriers or shared-memory traffic may make this neutral or slower.

### T6 — End-to-end acceptance and continued optimization

**Touchpoints:** production chat harness and `spec/decode-boost-30pct/implementation_notes.md`; no changes to the engine are implied by this measurement task.

Run at least 16 paired, uninstrumented A/B samples at exactly 512 and 16,384 prefilled KV positions, both greedy and sampled (`temperature=1.0`, `top_k=64`, `top_p=0.95`). Launch directly without `gpuq`, confirm no other model process is active, and retain the engine's single-owner lock. Record exact per-sample time/tok/s, spread, revision, checkpoint, actual flags, context and per-layer KV lengths, device sampler route, physical footprint, swap before/after, and the measured traffic estimate. The primary sampled target is ≥19.50 tok/s at 512 and ≥18.00 tok/s at 16,384. If a target fails, record the measured ceiling and remaining budget to direct further work; continue optimization because this is an unmet acceptance criterion.

## Measurement and correctness protocol

- Use the production Metal compiler options, including the shipped fast-math setting. Do not compare kernels built with different math flags.
- Pin the actual production dispatch entry point, buffer bindings, tensor, strides, and dimensions in every direct test. Include a path identity assertion so a test cannot silently call a sibling implementation.
- Before stating a test covers a path, inject a targeted mutation (for example, corrupt one packed-weight index or output element) and demonstrate a diagnostic assertion failure. Revert it and demonstrate a clean pass. Record mutation and failure in implementation notes.
- Compare raw FP32 bits for projection outputs and attention outputs. Cover tile/ring wrap, tails, offsets, and production shapes. Compare full token sequences for greedy and exact logits/sampler state plus fixed-seed sequence for sampling.
- Use rotating buffers exceeding cache capacity for streaming benchmarks. A resident-buffer result is not a DRAM streaming result. Report bytes and compute GB/s using decimal units.
- Interleave A/B measurements and include median and spread. A gain must exceed noise and survive uninstrumented end-to-end measurement. Never infer total decode speed by summing isolated kernel improvements without measuring interactions.
- Use `/usr/bin/time -l` or the repository memory-proof method for physical footprint. Capture `sysctl -n vm.swapusage` before and after. Do not use `ru_maxrss` as total Metal memory.

## Risks and fallbacks

| Risk | Consequence | Response |
|---|---|---|
| 16k aggregate traffic cannot sustain the required ~256.3 GB/s | 18 tok/s fails even before all compute and dispatch costs | Measure mixed-workload effective bandwidth; use the result to target further legal optimization. Do not reduce KV precision, skip reads, or stop at the ceiling report. |
| Load hoist or `_tl4` changes compiler scheduling/FMA contraction | Raw output bits differ or shader slows | Reject that variant; retain production kernel and investigate a separately bounded schedule only after spec amendment. |
| More ILP increases registers or lowers occupancy | Isolated throughput regresses | Measure per-shape performance and available compiler diagnostics; remove the candidate. |
| Gate/Up spread is run-order or thermal noise | Placement change wastes time or harms layout | Repeat randomized/alternating measurements; close Q1 without code change if effect is not reproducible. |
| V staging duplicates barriers/shared-memory traffic | Attention kernel slows or changes reduction behavior | Keep 13-split baseline and reject the candidate. |
| Existing cache fusion is mistaken for new work | Inflated expected savings and unnecessary churn | Confirm dispatch census first; treat fusion as baseline unless a remaining redundant launch is measured. |
| Isolated result does not transfer to chat | No target-level improvement | End-to-end A/B is the acceptance authority. |

## Sequencing and dependencies

T-spec records the user's confirmed implementation scope. T0 pins path and baseline before any candidate. T1 first verifies that the candidate kernel is live; T1 and T2 are independent experiments, each gated on direct parity before performance work. T3 can run after T0 and informs any future placement proposal. T4 audits existing fusion before proposing a new fusion. T5 can proceed after baseline attention correctness and dispatch mapping are recorded. T6 combines only candidates that individually passed, then measures the actual targets. The user authorized implementation after confirming this scope; proceed task by task and continue until both targets pass.

## Requirement-to-task mapping

| Requirement | Tasks |
|---|---|
| User-confirmed scope, restrictions, and acceptance values | T-spec |
| R1, R3, R9, R10 | T0, T6 |
| R2, R5, R8, R11 | T0, T1, T2, T5, T6 |
| R4, R12 | T0, T1, T2, T3, T4, T5, T6 |
| R6 | T0, T3 |
| R7 | T0, T4 |
