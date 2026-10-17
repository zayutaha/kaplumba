# Technical plan: pure autoregressive decode performance

## Current roadmap — research amendment T92 (2026-10-17)

This section and [research.md](research.md) govern future work. The original
T0–T91 sections below are an implementation history, not permission to repeat
closed experiments. Both targets remain unmet. The latest user instruction authorizes focused
feasibility tests before implementation.

1. T92 reconciles primary external sources, live dispatch/timer source, stored
   control evidence, memory transcription and the latency budget.
2. T93 is complete: an existing production-shaped kernel test produced a
   one-dispatch capture via macOS 27 gpucapture; gpudebug replay yielded
   compiler statistics and limiter counters. Standalone metal compiler remains
   unavailable; no Xcode repair is needed for this route. See
   `evidence/t93-tooling/README.md`. No model was loaded.
3. T94 inventories exact Gate/Up, down, QKV/QK/O and head work and FP context,
   starting with the observed Integer and Complex pressure and managed
   occupancy, using the tested gpucapture/gpudebug route. Limiters are not
   interchangeable or additive. Continue
   using source and available diagnostics. Preserve the frozen raw-FP32 oracle.
   Distinguish math semantics, compiler lowering and runtime limiter evidence.
   Reconcile mapped/pinned weight aliases with charged footprint and resident
   pages without changing weight loading or creating a guessed task_info FFI.
4. T95 writes one candidate decision with requirement mapping, affected
   milliseconds, mechanism, prior rejection, exactness argument, discriminator
   and stop condition. Small contributions do not close the 11.352/10.418 ms
   reference gaps by themselves. Missing evidence leaves this gate open.
5. T96 implements that candidate only after T95 succeeds, verifies independent
   raw parity and a diagnosable fail-first mutation, then restores and passes.
   Focused feasibility checks are authorized by the latest instruction. Use
   isolated controls first and candidate-only model acceptance only when a
   concrete candidate passes its gates; preserve established model baselines.

Touchpoints: T92 changes this spec folder only. T93 may add a focused tooling
capability record/probe, but changes no product kernel. T94 begins read-only in
`linear_repacked.metal`, `linear.rs`, `model.rs`, `generate.rs`, `attention.rs`
and `weights.rs`. T95 amends design/tasks before T96 changes any product file.
No new interfaces, checkpoint formats, on-disk weight layouts or public flags
are introduced by T92. No reference checkout is modified.

| Requirement | Task / evidence |
|---|---|
| R1–R3, R11; AC2/AC3 | T94 numerical audit, T95 legality gate, T96 frozen-path fail-first checks |
| R4, R9, R12; AC4/AC5 | T92 budget, T95 contribution estimate, T6 acceptance still pending |
| R5/R13/R18/R19 | T92 applicability inventory, T93 diagnostics, T94 work inventory, T95 selection |
| R6–R8 | Closed T3/T4/T5 audits; preserve production routing and per-case split choice |
| R10/R20; AC6/AC7 | T92 accounting correction, T94 backing/alias reconciliation, future T6 resource evidence |
| R14/R15 | Completed T87/T88; benefit unmeasured |
| R16/R17 | Withdrawn production changes after T91; do not reapply |

Risks/fallbacks: native diagnostics may remain unavailable; record the actual
blocker instead of implementing from source counts. A tempting upstream fast
path may change FP ordering; reject it under AC3. Intrusive captures may change
scheduling; retain them as diagnostics and use uninstrumented acceptance only.
A low charged footprint may omit clean mapped residency; report both without
counting aliases twice. Evidence may support no target-closing candidate; leave
the target incomplete and report the missing mechanism. None is permission to
lower the target, change precision, or repeat a benchmark campaign.

---

## Design and data flow

This work measures and improves the existing one-token decode path. For each token, the engine reads packed model weights, computes projections and attention over the current unquantized KV cache, applies residual/norm/transform operations, projects the full vocabulary, then samples or selects the next token. The production chat loop already pipelines device sampling for `top_k=64`; this is baseline behavior to verify, not a proposed optimization. The mixed step remains constrained by weight traffic, growing KV traffic, integer dequantization work, serial reductions, launch/host gaps, and attention arithmetic.

Use the exact physical ledger in `spec.md`. It gives transfer lower bounds, not a decomposition of runtime. No component latency targets should be assigned until T0 measures current production dispatches on this checkout. The agreed end-to-end targets are ≥18.00 tok/s at 512-key prefill and ≥15.50 tok/s at 16,384-key prefill. At 16k, 15.50 tok/s requires about 220.69 GB/s for the accounted 14.239 GB of traffic; the 250.5 GB/s copy-only rate corresponds to about 17.59 tok/s before compute and overhead. Treat 15.50 as a practical acceptance target, not a hardware roofline. The short target requires about 225.35 GB/s for the 12.519 GB traffic ledger and saves about 11.35 ms from T79's 66.90 ms step. Measured limitations guide experiments but do not replace acceptance.

All kernel experiments use independent variants and paired measurements. First establish coverage on the actual production entry point. Then run an isolated kernel benchmark using real shapes and rotating buffers. Reuse the already-established model baseline; do not rerun it. Candidate end-to-end samples are evaluated against the required thresholds and inherited evidence. Fast-math and FP accumulation order are fixed to production. Do not change split count, cache format, vocabulary size, sampling semantics, or workload policy to gain speed.

## Investigation sequence and touchpoints

### T0 — Reuse baseline and verify sampler/path

**Touchpoints:** `crates/engine/src/chat.rs`, `crates/engine/src/sampler.rs`, `crates/engine/src/generate.rs`, existing device sampler/dispatch probes under `crates/engine/tests/`, and baseline evidence already recorded in `spec/native-mtp-decode-30pct/`.

Reuse the completed plain-decode measurements in `spec/native-mtp-decode-30pct/evidence/baseline.csv`; do not rerun baseline benchmarks or create a duplicate model-loading harness. The inherited evidence establishes 16k sampled decode at 12.990 tok/s, with the earlier short sampled runs around 14.2–14.4 tok/s. The short runs are not an exact 512-key baseline and must be labeled accordingly. Confirm the currently selected pipelined decode path at `chat.rs` around the device-sampling branch. For `temperature=1.0`, `top_k=64`, verify `device_params` is populated, device top-k and draw dispatches are used, and the host does not read logits back between tokens. Existing per-layer KV semantics at 16,384 are full-attention 16,384 keys and sliding 1,024-key window.

T0 is a source/evidence audit and has no new model benchmark. Candidate acceptance uses T6a's exact 512-token fixture and the inherited exact 16,384-token fixture, with `--max-new-tokens 256`; the named KV length is the prefill length and grows during generation. Measure `decode_tok_s` at temperature 1.0/top-k 64/top-p 0.95, with direct single-process model loading as required by the user. Reuse the inherited baseline and clearly label its different short-context conditions.

### T1 — Isolated live `fused2_2col` load scheduling

**Touchpoints:** `crates/kernels/src/linear_repacked.metal` around `linear_gemv_ishizuki_k3_fused2_2col`; actual dispatch/bindings in the relevant Rust kernel module; existing or new direct kernel tests in `crates/engine/tests/`.

The production Gate/Up path is `linear_gemv_ishizuki_k3_fused2_2col`; `fused2_co` is shadowed. Inspect the live body for independent weight-load scheduling opportunities. If there is no safe independent work to move earlier, record that and proceed to T2 without editing a dead path. Treat load concurrency as a source-level hypothesis until verified in generated compiler output; do not claim hardware outstanding-load counts from source syntax alone. Confirm the same function, buffers, dimensions, and compile flags are exercised by any direct test or candidate evaluation.

Compare raw FP32 output bits before timing. If parity passes, benchmark the Gate/Up production dimensions using rotating data larger than cache, then measure end-to-end. Reject on any bit difference, unrepeatable improvement, or model-wide regression. No hard bandwidth target is assumed.

### T2 — Compiler-unroll candidate gate

**Touchpoints:** `crates/kernels/src/linear_repacked.metal`, dispatch selection in the relevant Rust kernel module, direct GEMV tests/benchmarks under `crates/engine/tests/`.

The first candidate adds `#pragma unroll 2` to the existing 16-tile loop in the live kernel. It leaves the source body and accumulation order unchanged, but must still pass a raw-output comparison because compiler scheduling can change FP results. The first comparison used a row-major fixture with a column-major kernel and is invalid; rerun it with `reorder_tensor_to_colmajor` applied before deciding whether the candidate passes. This experiment stays separate from T1.

Directly dispatch the exact production function at K=5,376/N=21,504 and verify all output slots are written. Sabotage one store and require a useful unwritten-element failure, then revert and pass. Compare raw outputs with a no-pragma copy of the same source. Do not run a performance benchmark for a candidate that fails this correctness gate. Do not repeat model baseline runs.

### T2b — Interleave independent column dequantization

Prototype scheduling the two independent output columns' MCG extraction work together while preserving each accumulator's exact two-tile update order. Keep the pragma-only candidate out of the source until a trustworthy production-shaped raw-output oracle exists; the previous generated fixture produced non-finite outputs and its dynamic baseline pipeline was not a valid comparator. The existing fused MLP test reconstructs its baseline from current source, so extend its bounded source transformation to restore the pre-candidate accumulation order independently. Use it at K=16/256/592 to exercise the body and tail. Require fail-first corruption of a candidate accumulator to change the raw parity result, then add production-shape output coverage. Only benchmark an independently correct candidate. If no safe win appears, continue through remaining hot paths; targets remain open.

### T2c — Recheck compiler unroll with the repaired raw-output oracle

The earlier pragma experiment was not judged because its comparator fixture was invalid; it did not establish a parity failure. Use the now-independent source-derived comparator to test `#pragma unroll(2)` on the live fused2 K loop. Isolate this from T2b by constructing the no-pragma candidate reference from the same production source and schedule, differing only by the pragma. Compare raw FP32 output bits over K=16/256/592, include output-write coverage, and perform a targeted fail-first mutation. Then use the production K=5,376/N=21,504 shape, four rotating weight-buffer pairs, GPU-only timestamps, and five alternating samples to compare unroll(2) against the same-source no-pragma variant. Keep unroll(2) only if the median gain exceeds paired spread. Run model candidate samples only if isolated timing improves; reuse inherited baseline evidence and do not rerun its model measurements.

### T2d — Increase the live K-loop unroll factor

The current combined T2b+T2c candidate measures below both end-to-end targets. Test `#pragma unroll(4)` on the same live fused2 K loop as a distinct compiler scheduling candidate. Keep the loop body, tile ownership, tail, data loads, MCG extraction, per-accumulator update order, reduction, and compiler math flags unchanged. Extend the direct same-source oracle so the only comparator difference is removing the unroll directive; test K=16/256/592 and run a targeted fail-first accumulator mutation. If exact parity passes, compare the four-iteration candidate against the already recorded two-iteration candidate measurements; do not rerun the inherited baseline. Keep the factor only if its isolated kernel result and uninstrumented end-to-end samples improve beyond observed spread. A regression closes this candidate and leaves T6 open.

### T2e — Test an eight-iteration K-loop unroll

Unroll(4) did not improve streaming throughput over unroll(2), but its short loop exposure does not rule out a larger compiler scheduling window. Test `#pragma unroll(8)` on the same loop, holding T2b's arithmetic schedule fixed. Run raw-bit comparisons at K=16/256/592, the fail-first accumulator mutation, and production-shape output coverage before timing. Compare unroll(8) directly with the previously recorded unroll(2) candidate using the same rotating-buffer GPU timer and alternating order. Skip full model samples if the isolated median does not improve beyond the measured spread; otherwise run at least five exact-context sampled candidate runs at each context. Reject any output mismatch, occupancy/register issue, timing regression, or end-to-end regression. No baseline model rerun.

### T2f — Test a sixteen-iteration K-loop unroll

The unroll(8) window remains within noise. Test `#pragma unroll(16)` as a bounded attempt to eliminate most loop-control overhead for each simdgroup's K span. Hold all arithmetic and data ownership constant. Require raw parity, targeted fail-first, and production write coverage before candidate timing. Compare the production-shape candidate against dynamically compiled unroll(2) with the same five alternating GPU-timestamped samples and rotating buffers. Run full model acceptance only if the isolated result improves beyond noise; otherwise restore unroll(2) and continue to a different mechanism. No baseline model rerun.

### T2g — Isolate T2b's interleaved dequant schedule

The current end-to-end measurements combine T2b and T2c, so they do not establish whether independent-column dequant interleaving helps. Reuse the existing source-derived pre-T2b pipeline, which restores the original one-column-at-a-time schedule and storage declaration while leaving the candidate's unroll(2) directive in place. Compare that reference with the production T2b schedule at K=5,376/N=21,504 using the same four rotating A/B weight-buffer pairs, GPU-only timing, and five alternating samples. Both paths must pass the existing raw parity test first. Retain the schedule only if its median improvement exceeds the paired spread; otherwise revert it and re-run candidate end-to-end samples only after another change is independently beneficial. No baseline model rerun.

### T2h — Apply independent-column dequant scheduling to live o/down GEMV

The live `_colmajor_2col_sk2` kernel handles o_proj and down_proj and still dequantizes one output column's two K tiles before extracting the other column. Apply T2b's interleaving pattern to this kernel while preserving the update order of all four accumulators and the SK2 split/reduction structure. Add a source-derived original-schedule comparator that differs only in dequant instruction ordering. Exercise K=256/1024/5,376/21,504 at N=5,376, require raw FP32 equality, targeted fail-first, and production-output coverage. If correct, run a five-pair rotating-buffer GPU-timed A/B at production shape. Retain only if the median gain exceeds spread; if so, the current end-to-end candidate set already includes this dispatch only after the kernel is selected, and fresh five-run candidate samples per context verify the combined change. Do not rerun inherited baseline model measurements.

### T2i — Compare quad-shuffle neighbor loads with direct packed-word loads

The live fused2 kernel's `load_indexed_quad_words` loads one word per lane and uses `quad_shuffle` to obtain its adjacent word. Test a second helper that loads the exact two packed words directly from the same tile addresses, including the ring-wrap case, and use it only in the live `fused2_2col` candidate. The direct form may issue duplicate lane-level loads, while cache-line coalescing may make that cheaper than the shuffle and address path; this is a hypothesis only. Preserve decoded states, output ownership, all FP operations, reduction order, and production compiler options. Add a source-derived baseline that differs only in the load helper; require raw output equality and a fail-first index mutation before benchmarking the production Gate/Up shape with rotating buffers. Retain only a gain beyond paired spread. No inherited baseline model rerun; do not run a model candidate unless the isolated result is repeatable and useful.

### T2j — Manually widen the live fused2 K loop to four tiles

The prior `#pragma unroll(4/8/16)` directives did not widen the source loop's actual two-tile step and did not improve timing. Prototype an explicit four-tile window in the live fused2 kernel by combining two existing `SG*2` K-pairs per loop iteration, issuing all eight packed `uint2` loads before dequantization. Keep each simdgroup's original tile assignment and per-accumulator update order exactly: the second pair belongs at `tk+SG*2`, not `tk+2`. Handle a remaining 16-tile block with the original pair mapping and a final sub-16 tail with the original tail mapping. Use a dynamically reconstructed production two-tile comparator, verify raw f32 output parity at boundary and production K, and fail-first mutate a candidate load before measuring. Retain only a clear isolated gain. No inherited baseline model rerun.

### T2k — Hoist independent packed-word loads before quad shuffles

In the live fused2 kernel, `load_indexed_quad_words` currently performs a device load and dependent quad shuffle for each packed tile before moving to the next tile. Prototype issuing all independent `own = tile[word]` loads first, then performing the same neighbor shuffles, preserving each lane's exact pair of words and the existing dequant/accumulator sequence. Apply this to the main two-K-tile loop and its tail. Build a source-derived comparator that restores load-then-shuffle call order; require raw f32 parity, fail-first packed-word corruption, and output coverage before five alternating rotating-buffer production-shape samples. Keep only a clear gain beyond spread. No inherited baseline model rerun.

### T3 — Tensor base-offset and placement audit (Q1)

**Touchpoints:** `crates/engine/tests/` (a focused alignment/placement probe), read-only inspection of `crates/engine/src/weights.rs`, and implementation notes. Modify weight loading only if a controlled result supports it.

Reconcile the reported same-shape Gate/Up spread against `spec/decode-20tps-memory-side/findings/F3-live-kernels.md` before any new placement experiment. That evidence shows the two compared Gate kernels were `_colmajor_2col`, which is not the live decode path; the active Gate/Up kernel is `fused2_2col`. The live per-shape spread follows bytes per threadgroup and is not an identity-controlled placement result. Close the historical placement hypothesis as moot as posed; do not change weight placement or rerun model baselines on that premise.

### T4 — Launch/epilogue audit and bounded reduction

**Touchpoints:** `crates/engine/src/model.rs` around fused norm/RoPE/QKV/cache flow; `crates/kernels/src/elements.metal` for `norm_rope_qkv_cache`; related Rust dispatch code and focused tests.

The current checkout already selects the fused norm/RoPE/QKV/cache-append path for decode unless either `KAPLUMBA_NO_NORM_ROPE_CACHE` or `KAPLUMBA_NO_NORM_ROPE_QKV` is set. The static shipped census is 750 dispatches per step; 124 are one-threadgroup operations. The existing fused-vs-separate bit-exact test passes on real kernel shapes. Do not schedule cache append folding as new work or claim 60 launches saved. The remaining single-threadgroup reductions are constrained by their ordered arithmetic; no safe launch-fusion candidate is established by this audit. Leave engine source unchanged unless a separately measured, bit-exact candidate is found.

### T5 — Grouped-query V reuse experiment

**Touchpoints:** `crates/kernels/src/attention.metal` around the decode MMA/PV loop (the current location is near line 1160); launch/config selection in `crates/kernels/src/attention.rs`; attention correctness/performance tests under `crates/engine/tests/`.

The active `attention_decode_flash_512_8` path already instantiates the GQA-batched `attention_prefill_flash_body` with `PARTIALS=true`; its documented layout assigns query heads sharing one KV head to the same threadgroup and reads that KV stream as one group. The active body is in the shipped path from 512 keys onward. A direct comparison covers full-attention key counts through 24,576 and split tails. A one-half V-address sabotage fails that test, and the clean path passes. This is existing functionality, so do not add another shared-memory staging layer without evidence of duplicate device loads and a measured end-to-end benefit. Keep the established 13-split selection and leave the kernel unchanged in this audit.

### T6a — Freeze exact short-context input

The inherited native-MTP fixtures start at 8,192 tokens and provide no 512-token input. `decode_tok_s` excludes the first sampled token, so acceptance uses a 256-token generation (same as the inherited baseline) after prefill; the named context is the exact KV length at decode start, and grows during measurement. Freeze a 512-token prefix from the existing prose fixture, verify it through the checkpoint tokenizer's `encode_prompt`, and record byte count and SHA-256. The 16,384-token fixture is inherited and already verified. Do not hand-count whitespace or treat raw text length as token count.

### T6 — End-to-end acceptance and continued optimization

**Touchpoints:** production chat harness and `spec/decode-boost-30pct/implementation_notes.md`; no changes to the engine are implied by this measurement task.

Use `short-512.txt` and the inherited 16,384-token prompt fixture with `--max-new-tokens 256`. Run at least five valid uninstrumented candidate samples after each prefill in sampled mode (`temperature=1.0`, `top_k=64`, `top_p=0.95`). Before each model run, check `scripts/gpuq status` and launch with `scripts/gpuq try --`; keep one model process at a time. Reuse the established baseline evidence; do not rerun its model measurements. Record every candidate sample, median/spread, revision, checkpoint, actual flags, context and per-layer KV lengths, device sampler route, physical footprint, swap before/after, and the measured traffic estimate. The primary sampled targets are ≥18.00 tok/s after 512-key prefill and ≥15.50 tok/s after 16,384-key prefill. If a target fails, record the measured result and remaining budget to direct further work; continue optimization because this is an unmet acceptance criterion.

### T2l — One output pair per `fused2_2col` threadgroup

The active `encode_gemv_fused2` host path launches half as many threadgroups as the shader's `total_pairs` when Gate and Up have equal output width. Each group therefore processes two pairs through its grid-stride loop and executes the shared-memory reduction barrier twice. Compare a grid with one threadgroup per pair (`groups = (tiles_a + tiles_b) / 2`) against the current grid (`groups = tiles_a / 2`). Keep the production shader and all arithmetic unchanged. Directly verify raw output parity and complete output coverage, inject a binding/index sabotage that fails, then use alternating streaming GPU-timed samples. Reject if the higher group count loses beyond noise or shows no repeatable gain. Only a repeatable isolated gain qualifies for end-to-end candidate samples; no baseline rerun.

### T2m — Partial grid-stride iteration sweep

The T2l endpoint comparison was bit-exact but inconclusive. Sweep the production pair-grid counts at 1.25× and 1.5× the current group count in addition to both already-recorded endpoints. These choices leave a fraction of groups with one fewer grid-stride iteration while retaining Gate/Up pair locality in the groups that process both. Keep the shader, bindings, math, and output ownership unchanged. Verify bit identity and coverage for each count, then collect at least ten randomized/interleaved streaming samples per count plus same-grid A/A controls. Adopt only if the median paired gain exceeds the 95th-percentile absolute A/A difference and at least 9/10 paired rounds win; otherwise close this grid-shape axis.

### T2n — Final barrier guard rejected

The experiment compared conditional and unconditional post-write barriers in active `fused2_2col` on the T2m grid. Raw-bit equality and output coverage passed at four shapes. An inverted guard passed on the tested device and shapes; a lane-swap output mutation also passed due to repeated neighboring fixture values; `sum + 1.0` did fail, showing output comparison observes the tested path but not proving race detection. Two controlled ten-round timing sweeps yielded 7/20 conditional-barrier wins and negative median paired gains (-0.565 and -0.155 GB/s). Restore the unconditional barrier and remove the experimental comparator. Keep the measured evidence; do not run the model for a rejected kernel change.

### T2o — Fixed K-tile specialization rejected

The repacked checkpoint fixes Gate/Up at K=5,376, or 336 K tiles, while the active fused2 kernel loads K from the shape buffer. A same-source comparator with only `tiles_k` fixed to 336 matched active production raw FP32 outputs and full output coverage; a fail-first 320-tile specialization changed both Gate and Up. Ten controlled rounds measured 213.612 GB/s median for production and 209.579 GB/s for fixed-K (median paired delta -3.942 GB/s; fixed-K lost 10/10). Maximum absolute same-kernel A/A difference was 1.504 GB/s. Reject the specialization; no production dispatch change or model run.

### T2p — Further pair-grid refinement rejected

Tested 1,092, 1,176, and 1,260 groups between the retained 1,008 setting and the 1,344 endpoint. Raw FP32 parity and complete output coverage passed at 672/840/1,008/1,092/1,176/1,260/1,344 groups for short, tail, and production shapes; the existing fail-first Up-binding sabotage remained effective. Ten randomized rounds did not show a repeatable gain over the retained grid: paired medians were +0.170 GB/s (5/10 wins), +0.130 (5/10), and +0.135 (6/10), while maximum absolute same-grid A/A variation was 2.79 GB/s. The 1,344 endpoint median delta was -0.155 GB/s (4/10). Restore 1,008 groups; do not run model candidates.

### T2q — Actual Gate/Up binding order measured; no change

Loaded only the first four layers' Gate/Up trellis tensors from `~/.kaplumba/models/Gxma-repacked` through the production `TextWeights` mmap/zero-copy path. All eight tensors came from `model-00001-of-00002.safetensors`; all file ranges were 4-byte aligned and 43,352,064 bytes each. Production `fused2_2col` at 1,008 groups produced raw-bit-identical semantic outputs with Gate-first and Up-first bindings when output destinations were swapped too. Deliberately leaving outputs unswapped changed both results on every layer. Ten alternating 64-dispatch samples over four real layer pairs gave Up-first 7/10 wins, but median paired gain was only +0.488 GB/s against 2.780 GB/s maximum A/A variation. Reject the binding-order change and remove the probe. This was a checkpoint-backed isolated kernel measurement, not a model decode or baseline rerun.

### T2r — Load-schedule candidate for live QKV `fused3_sk2` (rejected)

The active QKV kernel processes four K tiles per loop but currently loads one tile's packed words, dequantizes, and accumulates before loading the next tile. The source-derived candidate issues the four independent `load_indexed_quad_words` calls first, then performs the existing four extraction/FMA blocks in the same order. Leave split ownership, all FP expressions, per-accumulator order, tail, and reduction unchanged. Compare against active `fused3_sk2` at K=5,376 with production Q/K/V widths 8,192/4,096/4,096. Require raw FP32 parity, full split output coverage, and fail-first packed-word corruption. Use rotating production-shaped weight buffers, randomized ten-round streaming A/B, and A/A controls. The candidate matched raw output bits and the fail-first `w2`→`t3` corruption was detected, but median paired gain was only +0.293 GB/s against median absolute A/A variation of 0.577 GB/s (maximum 2.996 GB/s). Reject and do not route it into the model; no model decode or baseline rerun.

### T2s — Interleave activation and packed-weight loads in live QKV `fused3_sk2` (rejected)

T2r moved all packed-word loads ahead of the four activation scalar loads. T2s alternated independent activation scalar loads and packed-word loads by K tile, then performed the original extraction/FMA blocks in exact order. It preserved every tile value, split ownership, arithmetic, tail, and reduction. Direct production-shape raw FP32 parity and fail-first packed-word corruption passed. In the extended 20-round streaming comparison it won 12/20, with median paired delta -0.005 GB/s versus median absolute A/A variation 1.711 GB/s (maximum 3.009 GB/s). Reject and do not route into the model; no model decode or baseline rerun.

### T2t — Vectorize MCG state decode in live QKV `fused3_sk2` (rejected)

`fused3_sk2` uses `extract_v_mcg_32_scalar`, which calls `decode_state_mcg` eight times. The existing non-split `fused3` sibling uses `extract_v_mcg_32`, which extracts the same eight state bits into `uint4` vectors and applies the same multiply/mask/half2-add transform. Across four production-shape fixtures, raw partial f32 differed by at most 6.68e-6, but exact fp16 values after split reduction matched. A state-index mutation was detected at finalized fp16. Ten alternating timing rounds measured -0.550 GB/s median paired delta, with only 2/10 wins; reject and do not run the model. No production change or inherited baseline rerun.

### T2u — Pair adjacent activation loads in live fused2 Gate/Up GEMV (rejected)

The active `fused2_2col` loop loads activation values at offsets `[0,1]` and `[8,9]` from each K tile as four scalar half reads. T2u loaded each adjacent pair as an aligned `half2` and converted its components to float at the same points. Raw f32 outputs and coverage were exact at K=5,376/N=21,504, and fail-first lane swap changed output. Ten randomized timing rounds showed 6/10 wins and +0.305 GB/s median paired gain, below +0.323 GB/s median absolute A/A variation (maximum 2.104). Reject; no production change, model decode, or baseline rerun.

### T2v — Four-simdgroup `fused2_2col` occupancy candidate (rejected)

The active fused2 kernel uses `SG=8`, 256 threads per group, and eight simdgroups cooperating on each output pair. T2v compared `SG=4`/128 threads at the same 1,008-group grid. Exact fp16 outputs after K accumulation matched on two rotating fixtures and a lane-offset sabotage changed outputs. Ten-round throughput was 8/10 wins with +0.440 GB/s median paired gain against +0.962 GB/s median absolute A/A variation. Reject and leave dispatch unchanged; no model or baseline run.

### T2w — Sixteen-simdgroup `fused2_2col` occupancy candidate (rejected)

Compare `SG=16`/512 threads per group with current `SG=8`/256 threads at the same 1,008-group grid. The device accepted 512-thread groups; post-accumulation fp16 output matched on two fixtures and fail-first lane-offset corruption changed output. Ten rounds lost 10/10, with median paired delta -9.5 GB/s. Reject and retain SG=8; no model/baseline run.

### T2x — Six-simdgroup `fused2_2col` occupancy candidate (rejected)

Compare `SG=6`/192 threads per group with current `SG=8`/256 threads at the same 1,008-group grid. Two rotating production fixtures had exact fp16 outputs/full coverage and fail-first lane-offset corruption changed output. Ten rounds had 6/10 wins and +0.052 GB/s median paired gain against +0.839 GB/s median absolute A/A variation. Reject and retain SG=8; no model/baseline run.

### T2y — Twelve-simdgroup `fused2_2col` occupancy candidate (rejected)

Compare `SG=12`/384 threads per group with current `SG=8`/256 threads at the same 1,008-group grid. The device accepted the group size; two rotating fixtures had exact fp16 output/full coverage and fail-first lane-offset corruption changed outputs. Ten rounds measured -3.5 GB/s median paired delta and lost 10/10. Reject and retain SG=8; no model/baseline run.

### T2z — Compare Gate/Up split-K route with 2-column route (rejected)

The active `encode_gemv_fused2_mlp` has an opt-in `KAPLUMBA_USE_SK` branch that dispatches `fused2_sk2` with twice as many split output jobs and finalizes the two partials. Compared this route at the direct kernel+finalizer level against current `fused2_2col`+`finalize_simd`, with identical weights, activation, signs, and dimensions. Exact finalized fp16 output/full coverage passed and fail-first swapped weights changed output. Ten rounds measured about 187.7 GB/s for split-K versus 210.9 GB/s for 2-column, losing 10/10 (about -23 GB/s paired). Reject; no host dispatch change/model/baseline rerun.

### T30 — Manual same-mapping four-iteration K unroll (rejected)

Native-MTP's model-free `arm_decode_u4` evidence reports a +5.2%/+9.5% gain from manually unrolling four iterations while preserving each thread's tile assignment and accumulation order (`spec/native-mtp-decode-30pct/evidence/fixtures/docqa-16384.txt`). Earlier compiler `#pragma unroll(4)` and T2j's widened four-tile schedule are distinct. T30 manually duplicated the existing two-tile body at `tk`, `tk+step`, `tk+2*step`, and `tk+3*step`, then retained the original two-tile loop for a short remainder before the scalar tail. Raw f32 output/full coverage passed at K=16/256/592/1,024/5,376; fail-first second-copy packed-load corruption changed output. Ten rounds measured -0.425 GB/s median paired delta with 1/10 wins. Reject; no production change/model/baseline rerun.

### T31 — Interleave Gate/Up pair jobs across the fused2 grid

The active fused2 kernel assigns the first `pairs_a` group IDs to Gate and the next `pairs_b` to Up. At the retained 1.5x grid (1,008 groups for 1,344 total pair jobs), this decides which groups take a second grid-stride iteration. Compare interleaved jobs (`even tg` → Gate pair `tg/2`; `odd tg` → Up pair `tg/2`) at the same grid widths. Preserve packed weights, activations, arithmetic, per-output accumulation order, and finalizers. Require raw f32 parity, full output coverage, and a fail-first pair-index mutation before isolated candidate timing. The inherited model baseline remains reused; do not repeat it.

### T32 — Remove fused2 scratch-reuse barrier for one-job groups

At the one-pair-per-group grid, `ntg == total_pairs`, so every threadgroup executes the grid-stride loop once. The second `threadgroup_barrier` protects reuse of `red` on a subsequent loop iteration and is redundant in this geometry. Build a source-derived candidate that removes only this post-store barrier and dispatch it at exactly `total_pairs` groups. Keep the pre-store reduction barrier, the current 1,008-group production path, all weight/activation accesses, arithmetic, output order, and the complete projection unchanged. Require raw f32 parity, full NaN-prefill coverage and a fail-first output mutation before isolated A/B/A timing against the unchanged kernel at the same one-pair grid. Also compare end-to-end only if the isolated gain clears A/A noise; reuse, never rerun, the inherited baseline.

### T33 — Compare default split-K and non-split fused3 Q/K/V projections

The active fused QKV path defaults to `linear_gemv_ishizuki_k3_fused3_sk2` plus `linear_finalize_simd3_sk2`. The existing alternate is `fused3_2col` plus `linear_finalize_simd3`. Compare both complete dispatch+finalizer routes at the checkpoint's Q/K/V dimensions (8,192/4,096/4,096 output widths, K=5,376) and the same transformed activation. Require exact finalized fp16 output for all three projections and a fail-first activation-stride mutation before randomized rotating A/B/A timing. Include finalizer costs in samples. Only consider routing production to non-split if it clears same-kernel controls and then improves end-to-end decode; reuse, never rerun, the inherited baseline.

### T34 — Hoist four packed loads in active `colmajor_2col_sk2`

The live `o_proj` and `down_proj` kernel loads activation scalars and then issues four independent packed-word loads for two K tiles × two output columns. Compare a source-derived version that issues those exact four weight loads before the activation scalar loads. Preserve packed indices, every activation value, MCG extraction, FP expressions/accumulation order, split mapping, tails, and finalizer. Require raw f32 partial parity, full NaN-prefill coverage, and fail-first packed-index mutation at K=5,376/N=5,376. If correctness passes, run rotating A/B/A with same-kernel controls on the actual active entry point; use end-to-end candidate runs only if the isolated improvement clears noise. Reuse, never rerun, the inherited model baseline.

### T35 — Interleave split and output-pair IDs in the two-column SK2 fallback

The default `encode_gemv_raw_sk2` route currently selects `_colmajor_1col_sk2`; `KAPLUMBA_NO_SK2_1COL=1` selects the existing two-column fallback. That fallback maps `tg` to output pair first and split second: `tn=tg%pairs_n; sk=tg/pairs_n`. Compare `tn=tg/SK; sk=tg%SK` at the identical `pairs_n*SK` grid. This changes only which independent pair/split job a threadgroup receives; the exact K interval, per-output accumulation and reduction remain unchanged. Require raw f32 split-buffer parity, complete NaN-prefill coverage, and a fail-first output-store mutation at K=5,376/N=5,376, then measure randomized rotating A/B/A with same-kernel controls. Reuse the established baseline; only run model candidates if timing clears noise.

### T36 — Expose the passing SK2 mapping as an opt-in production candidate

Add a separately named Metal pipeline that is identical to the active `colmajor_2col_sk2` except for the T35 pair/split group mapping, and add a route switch in `encode_gemv_raw_sk2` that selects it only when explicitly enabled. Default routing remains the current mapping for this candidate stage. Keep the production grid, bindings, dimensions, arithmetic, output layout, and `SK2_1COL` precedence unchanged. Extend exact dispatch/path tests so both names resolve and the candidate route is selectable. Require raw split-partial parity and fail-first output mutation through the candidate pipeline. Once built, run candidate-only end-to-end samples at both exact contexts with the confirmed Gxma-repacked checkpoint and sampling settings; reuse native-MTP baseline evidence and do not rerun baseline samples. Record decode_tok_s, 256-token generation, physical footprint, swap, context lengths, and every valid sample. If either target is missed, continue optimization rather than weakening acceptance.

### T37 — Interleave split and output-tile IDs in the default one-column SK2 kernel

The default route is `linear_gemv_ishizuki_k3_colmajor_1col_sk2`, with `tn=tg%tiles_n; sk=tg/tiles_n`, `SK=2`, and 672 groups at N=5,376. Compare the same job mapping as T35 (`tn=tg/SK; sk=tg%SK`) with an identical grid. Preserve one-column output ownership, K ranges, packed loads, arithmetic, partial-buffer layout, and finalizer. Require raw f32 partial parity, complete NaN-prefill coverage, and fail-first output mutation at K=5,376/N=5,376 before randomized rotating A/B/A with same-kernel controls. The active route makes this a direct test of the default decode path. Run candidate-only full-model samples only if isolated timing clears observed A/A noise; reuse all stored baseline samples without rerunning them.

### T38 — Add and evaluate the one-column mapping as a guarded model candidate

Add a separately named Metal kernel identical to the default one-column `colmajor_1col_sk2` except for T37's split/tile group mapping, plus an explicit opt-in route selector. Keep the current route as default during evaluation; preserve contig4 and existing one-column precedence, output buffer layout, bindings, grid size and all arithmetic. Require direct raw split-partial parity and fail-first output mutation through the candidate. Run only candidate end-to-end samples for exact 512 and 16,384 prefill contexts with the confirmed Gxma-repacked checkpoint, temperature 1.0/top-k 64/top-p 0.95, seed 42, 256 generated tokens and `decode_tok_s`. Capture physical-memory and swap evidence; do not rerun baseline. Keep the route only if both contexts improve over stored T2m candidate medians, and adopt it as default only after that gain is confirmed. If the target remains unmet, continue optimization.

### T39 — Hoist packed quad-word loads in default one-column SK2

The active one-column SK2 loop currently reads two activation tiles before issuing the independent indexed packed-word loads for those same K tiles. Compare a source-derived schedule that computes the same pointers and issues both `load_indexed_quad_words` reads before activation scalar loads, preserving all packed indices, extraction calls, FMA expression order, accumulator updates, split ownership, tails, and output layout. Test raw f32 split-partial parity, complete NaN-prefill coverage, and fail-first packed-index or output mutation at K/N=256 and 5,376. If correctness passes, run randomized rotating A/B/A at 672 groups with same-kernel controls. Keep the production source unchanged unless the isolated gain clears noise; then evaluate candidate-only model samples against stored T2m results without rerunning baseline.

### T40 — Increase one-column SK2 manual K-tile unroll from four to eight

The active one-column SK2 main loop explicitly accumulates two pairs of K tiles (four tiles) per loop iteration. Build a source-derived candidate that accumulates four consecutive pairs (eight tiles) in the same per-output sequence, advances the main-loop step accordingly, and leaves the pair remainder and scalar tail to cover all residual tiles. Preserve the split K interval, every activation/packed index, MCG extraction, FP expression and accumulator order, reduction tree, and output buffer. Require raw f32 split-partial parity, full NaN-prefill coverage, and fail-first corruption of one newly duplicated pair's K-tile address at K/N=5,376. Run randomized rotating A/B/A with same-kernel controls at the 672-group production grid. Proceed to candidate-only model measurement only if isolated gain clears noise; reuse baseline evidence.

### T41 — Compare default one-column SK2 with existing two-column SK4 route

At the production K/N=5,376 shape, compare the default one-column SK2 kernel plus two-split finalizer with the existing two-column SK4 kernel plus four-split finalizer. Preserve packed tensors, transformed activations, output signs, and exact production grids (672 groups for both). Require complete raw-partial coverage and exact finalized fp16 output before randomized rotating A/B/A timings that include both GEMV and finalizer dispatches. Add a fail-first mutation to a source-derived SK4 copy and require a finalized output mismatch. If SK4 clears same-kernel timing noise, test it as a candidate-only model route using the existing per-projection switches; do not rerun the baseline.

### T42 — Compare the existing unsplit one-column kernel with default SK2

Use the production `linear_gemv_ishizuki_k3_colmajor_1col` implementation at K/N=5,376 against `linear_gemv_ishizuki_k3_colmajor_1col_sk2` plus its production SK2 finalizer. Dispatch unsplit at the production one-group-per-output-tile grid (336 groups) and SK2 at its exact 672-group grid. Use identical packed weights, transformed activation, and signs. Require complete finite output coverage and bitwise equality of finalized fp16 outputs before any randomized rotating-buffer timing. The test must fail on a source-derived unsplit output-store mutation. If exact parity fails, stop and record the route as ineligible; if it passes, compare complete GEMV+finalizer paths under interleaved A/B/A timing with same-kernel noise controls. Do not load the model unless isolated gain clears noise, and then measure candidate-only against stored results. Never rerun the baseline.

### T43 — Reduce the default one-column SK2 main-loop unroll from four K tiles to two

Build a source-derived candidate from the production `_colmajor_1col_sk2` kernel by removing only the second pair (the `tk + step` block) from the main-loop body and stepping the loop by `step` instead of `2 * step`. Keep the same K split boundaries, activation and packed addresses, MCG extraction helper, per-accumulator update order, tails, reductions, and output layout. Compare raw f32 split partials at K/N=256 and 5,376 with NaN prefill, then source-derived output-store corruption at the production shape. If exact parity and fail-first pass, run randomized rotating A/B/A at 672 groups with same-kernel controls. Add no production route unless isolated gain clears the paired A/A spread; reuse stored end-to-end evidence and do not run the model baseline again.

### T44 — Test an intermediate six-tile one-column SK2 main-loop unroll

Build a source-derived candidate that adds one `tk + 2 * step` pair to the existing four-tile main-loop body and advances by `3 * step`. Preserve the exact accumulator update order, addresses, extraction, split, tails, reduction, and output layout. Require raw f32 parity and NaN-prefill coverage at K/N=256 and 5,376, plus fail-first output-store corruption. Only then compare with randomized rotating A/B/A at 672 groups and same-kernel noise controls. No production route or model run without an isolated gain outside A/A noise; baseline evidence stays reused.

### T45 — Interleave full-attention decode split/head workgroups

The live full-attention decode flash path dispatches `splits * kv_heads` independent threadgroups, currently enumerated split-major (`split = tgid / kv_heads`, `key_head = tgid % kv_heads`). Compare a source-derived head-major mapping (`key_head = tgid / splits`, `split = tgid % splits`) at the exact 16,384-key full-attention shape with 16 splits and four KV heads. Preserve every per-thread key traversal, online-softmax update, partial slot address, and combine input. Require bitwise-identical raw fp32 `(m,s,O)` partials, output coverage, and a fail-first partial-store mutation before a randomized rotating A/B/A timing against same-kernel controls. If the isolated result clears noise, switch only the production full-attention decode mapping and verify model candidates against stored baselines; do not repeat baseline measurements.

### T46 — Evaluate the existing one-column contig4 SK2 GEMV kernel

Compare the production default `_colmajor_1col_sk2` route with the existing `_colmajor_contig4_sk2` kernel at K/N=256 and 5,376 using identical packed weights and activations. Both routes emit two split partials to the same `SK2` finalizer and use the exact 672-group production grid at N=5,376. Require raw f32 split-partial equality, NaN-prefilled coverage, and fail-first corruption of the contig4 output store before randomized rotating A/B/A with same-kernel controls. If the alternate dequant/load schedule clears noise, run candidate-only end-to-end samples using the existing `KAPLUMBA_SK2_CONTIG4` selector against stored measurements; do not rerun the baseline.

### T47 — Run the active one-column SK2 kernel with a half-sized grid

The kernel grid-strides over `total_groups = tiles_n * SK`, so a 336-group grid at N=5,376 makes each threadgroup process two jobs (the two K splits for one output tile) in sequence, while the current 672-group grid processes one job per group. Compare the exact same production pipeline at 672 and 336 groups with identical buffers. Require bitwise raw partial equality and complete NaN-prefilled coverage at K/N=256 and 5,376, and demonstrate a fail-first output-store mutation on the exact kernel. Measure randomized rotating A/B/A with 672-group same-kernel controls. Add no production selector or route change unless the half-grid timing clears same-kernel noise; only then consider candidate-only model validation against stored results.

### T48 — Test a 512-group SK2 launch grid

Repeat T47 with a 512-group grid (rather than 672) on the identical production kernel and tensors. The grid-stride loop distributes 672 split/output jobs over 512 groups, leaving 160 groups with a second iteration. Preserve the pipeline, arithmetic, bindings, and output layout. Require raw partial parity, full NaN-prefill coverage, and fail-first output mutation, then randomized rotating A/B/A with same-kernel controls. Keep only if benefit clears noise; model validation is candidate-only and reuses stored baselines.

### T49 — Compare direct packed-word neighbor loads on the live one-column SK2 kernel

The active one-column SK2 kernel uses `load_indexed_quad_words`, which issues one packed-word load and obtains its neighbor with `quad_shuffle`. Build a source-derived comparator that changes only this helper to load the computed neighbor word directly, with wraparound at `WORDS`, while preserving both returned word order and every MCG/dequant/accumulation operation. Require raw f32 split parity and complete coverage at K/N=256 and 5,376, then fail-first corrupt the neighbor index at production shape. Only after those pass, run rotating A/B/A against the same-kernel control; keep no route change unless timing clears noise. Do not rerun model baselines.

### T50 — Compare the existing scalar MCG decode helper on the active SK2 kernel

Build a source-derived one-column SK2 comparator that changes only `extract_v_mcg_32` to assemble the same shifted 64-bit bit window and call the existing `extract_v_mcg_fast` decoder. Preserve packed loads, activation addresses, accumulator expression/order, split boundaries, reduction, and stores. Require raw f32 split parity and complete coverage at K/N=256 and 5,376, then fail-first perturb one extracted MCG state and require a mismatch. If exact parity passes, run rotating A/B/A at the production 672-group grid with same-kernel noise controls. No production change or model run unless isolated timing clears noise; reuse stored baselines.

### T51 — Hoist the second K-pair loads before first-pair dequantization

In a source-derived default one-column SK2 kernel, move only the independent second-pair activation loads, packed tile pointers, and indexed packed-word loads from after first-pair accumulation to immediately after the first pair's packed-word loads. Keep both pairs' existing MCG extraction and accumulator updates in the same order, with unchanged addresses, split boundaries, loop/tail control, reductions, and output layout. Require raw f32 split parity and full NaN-prefilled coverage at K/N=256 and 5,376, then fail-first corrupt the hoisted second-pair tile address. Only after correctness passes, run randomized rotating A/B/A with same-kernel controls at 672 groups. No production change or model run absent isolated gain beyond noise; reuse baseline evidence.

### T52 — Decode both adjacent K tiles before their accumulator updates

In a source-derived default one-column SK2 kernel, decode the already-loaded first and second packed K tiles into separate `v0`/`v1` arrays before applying either tile's existing accumulator expressions. Preserve the order of the two accumulator updates, packed/activation loads, MCG extraction, split/tail logic, and outputs. Require exact raw f32 partial parity and NaN-prefilled coverage at K/N=256 and 5,376; fail-first perturb a decoded value in `v1`. If both pass, compare randomized rotating A/B/A at 672 groups with same-kernel controls. No production change or model run absent benefit beyond noise; reuse stored baselines.

### T53 — Pair aligned activation loads in one-column SK2

In a source-derived default one-column SK2 kernel, replace scalar reads of activation components `[0,1]` and `[8,9]` with aligned `half2` reads, then assign the same four converted float scalars before the unchanged accumulator expressions. Cover both K-pair loops and the single-tile tail without changing addresses or arithmetic order. Require exact raw f32 partial parity and NaN-prefilled coverage at K/N=256 and 5,376; fail-first swap a pair's half components and observe a production-shaped output mismatch. If correctness passes, measure 20 randomized rotating A/B/A rounds at the 672-group production grid, excluding cold sample 0 and computing paired throughput deltas plus same-kernel bracket spread. Keep production unchanged and skip model timing absent isolated benefit beyond noise; do not rerun established baselines.

### T54 — Co-schedule matching Gate and Up output pairs

Build a source-derived `fused2_2col` candidate where each threadgroup owns one matching output-pair index and computes both Gate and Up projections, rather than selecting only one projection per job. Load each projection's own weights and activation base (`x` and `x + stride_x`); when `stride_x=0`, the input is shared. Preserve each of the eight output accumulators' existing K update sequence, MCG operations, reductions, and output addresses. Require raw f32 parity and complete NaN-prefilled coverage for both outputs at short and production Gate/Up shapes; fail-first corrupt the Up packed binding. If correct, compare total Gate+Up bytes at 672 dual-projection groups against production's 1,008-group 1.5x grid using randomized rotating A/B/A and bracket controls. Do not change production routing or run model candidates unless the isolated gain clears noise.

### T55 — Issue fused2 packed-weight reads before activation reads

In a source-derived production `fused2_2col` candidate, move only the eight independent indexed packed-word reads (four K tiles × two output columns) ahead of the activation scalar reads for the same loop iteration. Keep every pointer/index, each activation value, both vector MCG extractions, all per-accumulator update order, split/tail/control flow, and outputs unchanged. Require exact raw f32 Gate/Up outputs and full NaN-prefilled coverage at K=256/N=256 and K=5,376/N=21,504; fail-first mutate a packed tile address. If correct, compare total Gate+Up weight traffic at the retained 1,008-group grid with randomized rotating A/B/A and same-kernel bracket controls. No production change or model run absent isolated gain beyond noise; reuse established baseline.

### T56 — Measure the existing four-column fused2 MLP kernel

Compare the opt-in `linear_gemv_ishizuki_k3_fused2_4col` with the active `fused2_2col` Gate/Up route. The 4-column kernel assigns four consecutive output tiles to one group and halves the production grid to 672 groups. Keep the kernel sources unchanged; validate route selection through the existing `KAPLUMBA_FUSED2_4COL` selector and compare direct pipelines at identical tensors and compiler flags. Require exact raw f32 Gate/Up outputs and full NaN-prefilled coverage at K/N=256 and K=5,376/N=21,504; fail-first corrupt an output-column pointer. If correct, compare total Gate+Up traffic with 20 randomized rotating A/B/A rounds and same-kernel bracket controls. Only evaluate the guarded model candidate if the isolated result clears noise; never rerun the inherited baseline.

### T57 — Overlap independent MCG integer decode with half2 conversion

Build a source-derived fused2 kernel with an alternate `extract_v_mcg_32` schedule: compute both independent `uint4` MCG transforms (`c0` and `c1`) before unpacking/converting either set to `half2` and summing. Preserve all bit extraction, multiply/mask operations, half2 adds, float conversion, weight/activation addresses, and accumulator expressions. Require exact raw f32 Gate/Up equality and NaN-prefilled coverage at K/N=256 and K=5,376/N=21,504; fail-first perturb one decoded output. If exact, run 20 randomized rotating A/B/A rounds at the retained 1,008-group grid with same-kernel brackets. No production change or model candidate absent isolated gain beyond noise.

### T58 — Advance fused2 K pointers by recurrence

Build a source-derived active `fused2_2col` comparator that keeps its current two-tile loop, threadgroup ownership, weights, activation reads, decode helper, FP expressions, and reduction order but advances `xr0`, `xr1`, `t0_0`, `t1_0`, `t0_1`, and `t1_1` using fixed pointer increments between loop iterations. Initialize pointers at the exact current `sg * 2` tile, preserving the existing K-loop bound and scalar tail. Require exact raw f32 Gate/Up equality and NaN-prefilled coverage at K/N=256 and K=5,376/N=21,504; fail-first perturb a production packed-tile pointer and prove the diagnostic catches it. If correct, compare 20 randomized rotating A/B/A rounds of 64 dispatches at 1,008 groups with same-kernel brackets. No production change or model candidate unless the isolated gain exceeds bracket noise.

### T59 — Recheck four-simdgroup fused2 with the retained 1.5x grid

The earlier four-simdgroup candidate was measured at the original grid before T2m adopted the 1.5x grid. Build a source-derived active `fused2_2col` with `SG=4`, dispatch 128 threads per group, and compare it against production at the currently retained 1,008-group grid. Preserve source weights, all arithmetic and output ownership; expect raw f32 partials may differ due to the changed K reduction, so require exact model-visible fp16 Gate/Up equality after the existing finalization conversion and complete NaN-prefilled coverage at K/N=256 and K=5,376/N=21,504. Fail-first perturb the simdgroup-to-K starting offset and assert finalized output changes. If correct, run 20 randomized rotating A/B/A rounds of 64 dispatches at 1,008 groups with same-kernel brackets. No model run unless isolated gain clears noise.

### T60 — Decode the full fused2 two-tile step before ordered accumulation

Build a source-derived active `fused2_2col` comparator that gives the four independent MCG decodes in the current two-tile K step separate result arrays: (tile 0, output column 0), (tile 0, output column 1), (tile 1, output column 0), (tile 1, output column 1). Issue all four existing packed loads and decodes before the existing four accumulator expressions; preserve each expression and the complete per-accumulator order across K. Require exact raw f32 Gate/Up equality and NaN-prefilled coverage at K/N=256 and K=5,376/N=21,504; fail-first corrupt one of the four decoded values. If exact, run 20 randomized rotating A/B/A rounds of 64 dispatches at 1,008 groups with same-kernel brackets. No production change or model candidate unless the isolated gain clears noise.

### T61 — Test an intermediate ten-simdgroup fused2 geometry

Earlier equal-grid probes covered SG=4,6,8,12,16; SG6 was noise-level and SG12/16 lost. Test the unmeasured SG=10/320-thread geometry at the retained 1,008-group grid. Source-derive only `SG=10`, dispatch exactly 320 threads per group, and retain all per-lane math, output mapping, and K loop. Require exact finalized fp16 Gate/Up equality and full finite output coverage at K/N=256 and K=5,376/N=21,504; fail-first mutate the simdgroup K start. If correct, compare 20 randomized rotating A/B/A rounds of 64 dispatches at 1,008 groups with same-kernel brackets. No model run unless timing clears noise.

### T62 — Test a seven-simdgroup fused2 geometry

Test SG=7/224 threads at the retained 1,008-group grid. Source-derive only the simdgroup count and use exactly 224 threads/group. Preserve all lane math, output mapping, and K-loop semantics. Require exact finalized fp16 Gate/Up equality and full finite output coverage at K/N=256 and K=5,376/N=21,504; fail-first mutate the simdgroup K start. If correct, compare 20 randomized rotating A/B/A rounds of 64 dispatches at 1,008 groups with same-kernel brackets. No model run unless timing clears noise.

### T63 — Skip redundant boundary-word loads in fused2 quad decode

The active helper maps four lanes to overlapping adjacent word pairs, so each quad's lane 3 loads the same boundary word that the next quad's lane 0 already loads. Build a source-derived fused2 comparator whose loader skips the lane-3 global load; lanes 0-2 load unchanged words, lane 2 obtains its right word from the next quad's lane 0, and lane 3 reconstructs the duplicate lane-2 pair from simdgroup shuffles. Explicitly handle the lane-30/31 wrap to lane 0. Preserve the returned `uint2` bit patterns and all decode/accumulator code. Require exact raw f32 Gate/Up parity, NaN-prefilled coverage at K/N=256 and K=5,376/N=21,504, and fail-first corrupt a source lane index. If correct, run 20 randomized rotating A/B/A rounds of 64 dispatches at 1,008 groups with same-kernel brackets. No model run unless isolated timing clears noise.

### T64 — Specialize fused2 for the shared Gate/Up activation

On the shared-sign model route, the host sets `stride_x=0`, yet the active kernel loads `shape[3]` and computes `x_cur` through a per-pair condition. Build a source-derived comparator that replaces only those two statements with `const device half *x_cur = x;`, leaving the generic production kernel available for non-shared input. Require exact raw f32 Gate/Up parity and NaN-prefilled coverage at K/N=256 and K=5,376/N=21,504 with `stride_x=0`; fail-first offset `x_cur` by one half and prove the gate catches it. If correct, run 20 randomized rotating A/B/A rounds of 64 dispatches at 1,008 groups with same-kernel brackets. No production route change or model candidate unless isolated gain clears noise.

### T65 — Compare fused2 Gate/Up+GELU against the active two-kernel sequence

The existing `linear_gemv_ishizuki_k3_fused2_co_gelu` computes Gate and Up, applies the sign transforms and GELU, and writes the transformed fp16 activation in one dispatch. Compare its model-visible transformed fp16 output with the active `fused2_2col` GEMV followed by `linear_finalize_gated_gelu_and_down_input_transform`, at K/N=256 and K=5,376/N=21,504 with shared input. Fail-first corrupt one Gate packed-tile index and require a changed transformed output. If exact, measure the complete one-dispatch candidate against the complete two-dispatch production sequence using randomized rotating buffers and GPU timestamps. A parity failure rejects the candidate and closes this branch without timing. No model run unless the end-to-end kernel-sequence timing clears noise.

### T66 — Preserve active split-K reduction order in fused2+GELU

T65 found the old co-GELU kernel assigns simdgroups to output tiles and accumulates all K in each simdgroup, while active `fused2_2col` assigns the eight simdgroups across K and sums those partials in a fixed order. Prototype a source-derived co-GELU variant that retains the existing 128-output transform grouping but serially visits the active eight K partitions for each output simdgroup, applying the same subgroup shuffles and adding each partial in production order. Keep the packed decode, FMA expressions, tail ownership, and epilogue unchanged. Require exact transformed fp16 output and NaN-prefilled full-write coverage at K/N=256 and K=5,376/N=21,504, plus a fail-first packed-word mutation. Only if exact, compare this one-dispatch prototype with the full active GEMV+finalizer sequence using candidate-only rotating-buffer GPU timing. Keep production routing unchanged unless timing clears noise and a separate end-to-end candidate run proves benefit. No established baseline rerun.

### T67 — Test a three-column fused2 output tile

Derive a three-output-tile fused2 GEMV from the active `fused2_2col` arithmetic and eight-simdgroup K split. Each threadgroup computes three consecutive 16-value tiles from either Gate or Up; for N=21,504, this is 448 groups per projection (896 total), between the active 672 pairs/projection and rejected four-column's 336 quads/projection. Keep exact MCG extraction, accumulator order, and reduction order. Require raw f32 parity and NaN-prefilled coverage at divisible test shapes plus production K=5,376/N=21,504; fail-first mutate a packed-word tile. If exact, compare complete Gate+Up streaming traffic with active fused2_2col in randomized rotating A/B/A GPU-timestamped rounds. Candidate-only kernel timing; no model or baseline rerun.

### T68 — Evaluate four physical simdgroups with eight exact QKV K partitions

The active `fused3_sk2` launches one 256-thread group per tile/split and reduces eight simdgroup partials in order. Build a source-derived 128-thread candidate: each physical simdgroup serially computes two of the same eight virtual K partitions, writes each partial to the same ordered shared reduction slots, and sums slots 0–7 in the active order. Preserve both split boundaries, scalar MCG decode, all FMA expressions, output layout, and tail ownership. Require raw split-partial parity/full-write coverage at K=1,024, 1,056, and production K=5,376 with dimensions including actual Q/K/V widths, and fail-first one packed-word mutation. If exact, compare rotating-buffer QKV GEMV streaming against active 256-thread `fused3_sk2`. No model load or established baseline rerun.

### T69a — Add and validate the opt-in exact QKV SG4 route

Promote the T68 source-derived kernel to a separately named production pipeline. Select it only when `KAPLUMBA_QKV_SG4_SK2=1` and the split-K QKV route is enabled; leave the default 256-thread path unchanged. Keep the same QKV finalizer, buffers, group count, and output layout. Verify route identity, exact raw partials/final fp16 outputs, and fail-first packed-word corruption.

### T69b — Measure candidate-only decode at both acceptance contexts

After T69a correctness passes, take five valid candidate-only `decode_tok_s` samples at each exact prefill context, temperature 1.0/top-k=64/top-p=.95, 256 generated tokens, using the specified repacked checkpoint. Compare to the already stored baseline and current candidate evidence; do not rerun baseline. If the candidate does not meet target, keep the opt-in route only if it improves measured decode and continue with the next optimization.

### T70 — Test two physical simdgroups over eight ordered QKV K partitions

Starting from the exact SG4 candidate, compare 64-thread SG2 groups where each physical simdgroup serially computes four of the same eight virtual K partitions (`vsg = sg, sg+2, sg+4, sg+6`). Preserve each virtual partition's active arithmetic and reduction slot, split boundaries, group count, tail behavior, and finalizer. Build an isolated direct comparator with production Q/K/V shapes, raw partial parity/full-write checks across K=1,024/1,056/5,376, and fail-first packed-word mutation. Only if exact, compare rotating-buffer candidate timing against the promoted SG4 route; candidate-only timing, no established baseline rerun. Promote behind a separate opt-in only if the repeatable gain clears A/A variation, then measure candidate-only end-to-end decode. If rejected, preserve SG4 and continue to another live GEMV candidate.

### T71 — Evaluate exact SG2 virtual-eight scheduling on live Gate/Up fused2

Unlike the rejected QKV SG2 candidate, this test targets the dominant equal-width Gate/Up stream. Derive a 64-thread version of live `fused2_2col`: each physical simdgroup serially computes four of the existing eight virtual K partitions, preserving each partition's two-tile accumulator order and reduction slot. Keep 1,008 groups, both output pairs, the packed-word loader, sign stride, and kernel/finalizer boundaries. Require exact raw FP32 Gate/Up outputs, NaN-prefilled full coverage at short/tail/production K, and fail-first packed-word corruption. If exact, compare against T2m's retained 1,008-group production route with rotating buffers and A/A brackets. Candidate-only kernel timing; no model run or baseline rerun unless a repeatable gain clears A/A noise.

### T72 — Test exact SG4 virtual-eight scheduling on live Gate/Up fused2

Derive a 128-thread `fused2_2col` candidate where each physical simdgroup serially computes two of the same eight virtual K partitions (`vsg=sg` and `vsg=sg+4`). Preserve the active two-tile accumulator sequence within every virtual partition, eight reduction slots/order, 1,008-group grid, output pair jobs, packed loader, scalar tail, sign stride, finalizer boundary, and math flags. This is different from T2v: T2v changed K grouping and passed only at finalized fp16 output, while T72 requires exact active virtual-partition FP32 values. Require NaN-prefilled full coverage at short, tail, and production shapes and a fail-first packed-word mutation. If correct, use rotating buffers with A/A brackets against retained T2m production. Only a repeatable gain beyond noise advances to guarded production route and candidate-only decode; never rerun the established baseline.

### T73 — Test eight-tile manual unroll in split-K QKV GEMV

Derive a source-based `fused3_sk2` candidate that extends each active four-tile iteration with the next four K tiles. Preserve all eight ordered `acc0`/`acc1` update expressions, existing packed-word extraction, activation values, eight-simdgroup split ownership, main-loop/tail boundary coverage, reduction order, split finalizer, and math flags. Require bit-identical post-split FP16 Q/K/V outputs and NaN-prefilled full writes at K=1,024, 1,056, and 5,376; record raw FP32 partial deltas as diagnostics because compiler register scheduling can alter them, as established in T2t. Prove a targeted packed-word mutation fails. If correct, compare rotating-buffer streaming against the active route with A/A controls. No model run unless a repeatable isolated gain clears the A/A variation; never rerun the baseline.

### T74 — Test two-tile manual unroll in split-K QKV GEMV

Derive a source-based `fused3_sk2` candidate that computes only K tiles 0 and 1 in the main loop, then uses the existing split tail for remaining tiles. Set the main step/start to `SG*2` and retain activation/weight extraction and accumulator update order. Keep eight-simdgroup split ownership, exact tail coverage, partial reduction, finalizer, and math flags. Require bit-identical post-split FP16 outputs and NaN-prefilled full writes at K=1,024/1,056/5,376 across Q/K/V; report raw FP32 deltas diagnostically if present and prove a targeted packed-word mutation fails. Time rotating buffers against active four-tile production with A/A controls only after correctness. Model run only if a repeatable isolated gain clears noise; do not rerun the baseline.

### T75 — Test exact SG4 virtual-eight mapping in one-column SK2 GEMV

Derive a 128-thread candidate from active `linear_gemv_ishizuki_k3_colmajor_1col_sk2`; each physical simdgroup serially computes two original virtual partitions (`vsg=sg`, `sg+4`). Preserve each virtual partition's four-tile/two-pair schedule, accumulator order, SK2 boundary/tail, eight red slots and ordered reduction, output layout, and finalizer. Require bit-identical finalized FP16 output and NaN-prefilled full writes at K/N=256, 592, and production K/N=21,504/5,376, plus fail-first packed-word mutation. If correct, compare 672-group rotating-buffer timing against active production with A/A controls; model candidate only if the gain clears noise. Never rerun the baseline.

### T76 — Test exact SG2 virtual-eight mapping in one-column SK2 GEMV

Derive a 64-thread candidate from active `linear_gemv_ishizuki_k3_colmajor_1col_sk2`; each physical simdgroup serially computes four original virtual partitions (`vsg=sg,sg+2,sg+4,sg+6`). Preserve each virtual partition's paired four-tile loop, accumulator sequence, split/tail coverage, eight red slots and ordered reduction, output layout, and finalizer. Require exact raw partials and finalized FP16 output plus NaN-prefilled writes at K/N=256, 592, and production K/N=21,504/5,376; prove a packed-word mutation fails. If correct, time 672-group rotating-buffer streaming against active production with A/A controls. Model run only after a repeatable isolated gain clears noise; never rerun the baseline.

### T77 — Profile the current candidate decode step (completed)

Use the current shipped candidate and the frozen 512-token fixture with `KAPLUMBA_GPU_PROFILE=1 KAPLUMBA_GPU_PROFILE_DECODE=1`, temperature 1/top-k 64/top-p .95, and two generated tokens. This is one diagnostic run to attribute the current step, not a baseline throughput measurement. Record per-kernel GPU time, inter-boundary gaps, context, footprint and swap. Reuse the stored baseline; do not rerun it.

### T78 — Tune LM-head GEMV group cap without changing layer GEMV grids

The profile identifies `head/gemv` as a single 4.0 ms dispatch on a 262,144-wide vocabulary. The existing `KAPLUMBA_GEMV_MAX_GROUPS` knob limits threadgroups for all `encode_ishizuki_gemv` calls. Screen caps 4,096 and 2,048: all non-head decode projections have at most 1,344 16-output tiles, so both caps leave their production grids unchanged while reducing the LM-head grid from 16,384. First require exact 32-token greedy and seeded-sampled identity at the 512 context against the uncapped current candidate. Then collect five 256-token short-context samples per cap against stored T2m measurements. Only collect the expensive 16k samples if the short-context median is not below the stored range; a short-context regression is sufficient to reject a cap. Record memory and swap. Keep a cap only if the improvement clears the stored run spread and does not regress either context; never rerun the baseline. The cap changes scheduling only; complete vocabulary evaluation, logits, sampler ordering and RNG must remain identical.

### T79 — Validate combined QKV SG4 and split-major one-column SK2 routes

T69 showed small positive end-to-end deltas for QKV SG4; T38 showed small, noise-level deltas for the split-major one-column SK2 route. Their interaction has not been measured. Run the current candidate with both existing opt-ins (`KAPLUMBA_QKV_SG4_SK2=1`, `KAPLUMBA_SK2_1COL_INTERLEAVED=1`) at the exact 512 and 16,384 prefill contexts. Reuse the stored T2m values; do not rerun any baseline. Collect five direct, uninstrumented 256-token sampled runs per context, seed 42, temperature 1/top-k 64/top-p .95, and record actual prompt count, metrics, physical footprint and swaps. Keep both routes opt-in unless the combined median clears the stored candidate spread at both contexts. Existing standalone fail-first/parity checks cover each route; verify trace output confirms both routes are selected in the candidate binary. If this combination fails to reach targets, continue with a new kernel candidate.

### T80 — Screen a 896-group live Gate/Up fused2 grid

T2m tested 672, 840, 1,008, and 1,344 groups; T2p refined only above the retained 1,008 setting. Screen the unmeasured 896-group grid on unchanged active `fused2_2col`. Its grid-stride mapping assigns 896 of 1,008 Gate/Up pair jobs one job per group and 112 groups a second job, versus 336 groups doing a second job at 672 or 840 groups doing a second job at 1,008. Extend exact raw-output/NaN-prefill coverage to 896 at short, tail, and production shapes, and demonstrate a fail-first output/binding mutation still fails. Then compare randomized rotating-buffer streaming timing against 1,008 groups with same-kernel A/A controls. Reject without model runs if gain does not clear A/A noise; if it does, validate exact sampled identity and candidate-only end-to-end medians at both contexts against stored T2m data. Do not rerun the established baseline.

### T81 — Test a four-K-tile unroll in live Gate/Up fused2

The active `fused2_2col` kernel processes two adjacent K tiles per loop iteration and advances each simdgroup by 16 K tiles. Build an isolated source-derived comparator that folds two iterations together (four consecutive logical tiles in the same order: `tk+0`, `tk+1`, `tk+16`, `tk+17`), advances by 32, and leaves the existing remainder/tail path to cover non-multiple loop ranges. Preserve every activation and packed-word address, MCG extraction, accumulator FMA expression/order, split slot, threadgroup reduction, output store, math flag, and finalizer boundary. Require exact raw FP32 outputs and NaN-prefilled full coverage at K/N=256/256, 592/256, and production 5,376/21,504; exercise a tail-shaped K as well. A targeted tile/address corruption must fail the production-shape assertion. Only if exact, compare rotating-buffer streaming throughput against active fused2 with A/A controls. No model run unless the isolated gain clears noise; any subsequent decode is candidate-only and compared to stored evidence, never a baseline rerun.

### T82 — Attribute the current best candidate at 16k context

Use the combined T79 candidate (`KAPLUMBA_QKV_SG4_SK2=1`, `KAPLUMBA_SK2_1COL_INTERLEAVED=1`) with the inherited exact 16,384-token `prose-16384.txt` fixture, load only `~/.kaplumba/models/Gxma-repacked`, and set `KAPLUMBA_GPU_PROFILE=1 KAPLUMBA_GPU_PROFILE_DECODE=1`. Generate two sampled tokens (temperature 1, top-k 64, top-p .95, seed 42) to capture the post-prefill decode step; this is a diagnostic profile, not an acceptance throughput sample and not a baseline rerun. Record per-kernel GPU times, inter-boundary gap, memory footprint, and swap before/after. Use the profile to select the next long-context optimization. The model process must be singular and sequential.

### T83 — Pipeline two QK K-fragment loads in full-attention decode

In the active 512-dimension full-attention decode path, each 16-wide `d8` step loads two 8×8 K fragments and applies two MMAs to each `dots[b]`. Build a decode-only source-derived candidate that advances `d8` by 32, loads the current pair and next pair (`d8`, `d8+8`, `d8+16`, `d8+24`) before issuing their MMAs, and applies MMAs in the original per-`dots` order. Keep the split count, key tile, query/key addresses, online-softmax, PV loop, partial layout, and combine route unchanged. Require bitwise raw `(m,s,O)` partial equality, complete output coverage, and fail-first corruption of a candidate-only K-fragment address at 16k and a split-tail boundary. If exact, run rotating-buffer timing with active decode flash as control and same-kernel A/A samples. No model run unless the isolated gain clears noise; then only candidate validation at long context, reusing stored baselines.

### T84 — Pipeline two PV V-fragment loads in full-attention decode

In the active PV `kt` loop, each output-tile iteration loads one 8×8 V fragment and applies it to every valid query accumulator. Build a decode-only source-derived candidate that steps `j` by two, loads `bf[j]` and `bf[j+1]` (including the same straddle-tail behavior) before MMAs, then issues the two MMAs in ascending `j` for each `acc[b][j]`. Keep every online-softmax weight, V address, split/tile/key order, raw partial layout, and combine operation unchanged. Require exact finite raw `(m,s,O)` partials at 16,384 and 16,385 keys, plus a fail-first mutation of the second V-fragment address. If exact, use rotating key/value buffers for randomized streaming A/B/A with same-kernel controls. A repeatable paired median can justify an **opt-in, default-off** production route when isolated timing has large outliers; an end-to-end candidate check is still required before considering a default change. Reuse the established baseline and never rerun it.

### T85 — Candidate-only sampled decode acceptance check for T84

Build the release binary containing T84 and run the combined known candidate (`KAPLUMBA_QKV_SG4_SK2=1`, `KAPLUMBA_SK2_1COL_INTERLEAVED=1`) plus `KAPLUMBA_DECODE_PV_PIPELINE=1`. Force-load only `~/.kaplumba/models/Gxma-repacked`, one process at a time. Before every run, check `scripts/gpuq status` and use `scripts/gpuq try --`; if it exits 75, do non-GPU work and retry later. On 2026-10-17 the user explicitly authorized force-loading despite less than 14 GiB available; proceed with status/swap/footprint capture and keep the single-owner lock. Zero-swap-growth acceptance remains required. Use the stored exact 512-token fixture and exact 16,384-token prose fixture, device top-k=64, temperature 1, top-p .95, seed 42, and 256 generated tokens. Collect five uninstrumented candidate samples per context and compare only against the already-recorded candidate/baseline values; do not rerun baseline. Record per-run `decode_tok_s`, prompt count, physical footprint, process/global swap before and after, and median/range. Require zero swap growth for acceptance. Compare short median against T79's stored 14.946 tok/s (14.932–14.970); compare long median against T79's stored 13.345 tok/s (13.332–13.365). Retain T84 only if long-context gain clears the stored candidate spread and short median does not fall below the stored T79 median. Separately report whether the updated ≥18.00 tok/s short and ≥15.50 tok/s long targets pass.

### T86 — MCG instruction and throughput micro-probe

After T85, or while T85 is deferred for insufficient model-load memory, build a narrowly scoped Metal probe around the exact live MCG dequant helpers and production shapes (`fused2_2col` Gate/Up and live one-column SK2 projections). Compare (1) register-resident MCG decode with consumed outputs, (2) rotating-buffer load-only controls using the same address pattern, and (3) the complete load+MCG path. Use compiler output/disassembly when available to count emitted operations and identify scalarization or dependency chains; use GPU timestamps with warmup, repeated randomized order, A/A controls, and rotating buffers larger than cache for memory-bound cases. Verify decoded half bits against the production helper and run the production raw-FP32 parity oracle under the shipped fast-math flags. Report nanoseconds/code, codes/second, load-only and full-kernel deltas, and static emitted integer operations/code. Claim cycles/code only if a validated cycle counter and a contemporaneous GPU-frequency measurement are actually accessible; otherwise label cycles as unavailable and do not infer them from wall time. This is a diagnostic gate, not a shader optimization. Propose a new work-reduction implementation only if the result identifies a specific redundant instruction or bottleneck with an estimated benefit large enough to justify testing; do not repeat tile-scheduling or geometry sweeps already rejected.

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
| Mixed decode traffic and compute exceed the budgets at either context | The 18.00/15.50 tok/s targets fail despite a nominal copy-rate estimate | Measure the mixed workload and each limiting kernel; continue with a new, evidence-backed work-reduction hypothesis. Do not reduce KV precision, skip reads, or present the copy-only bound as achieved decode throughput. |
| Load hoist or `_tl4` changes compiler scheduling/FMA contraction | Raw output bits differ or shader slows | Reject that variant; retain production kernel and investigate a separately bounded schedule only after spec amendment. |
| More ILP increases registers or lowers occupancy | Isolated throughput regresses | Measure per-shape performance and available compiler diagnostics; remove the candidate. |
| Gate/Up spread is run-order or thermal noise | Placement change wastes time or harms layout | Repeat randomized/alternating measurements; close Q1 without code change if effect is not reproducible. |
| V staging duplicates barriers/shared-memory traffic | Attention kernel slows or changes reduction behavior | Keep 13-split baseline and reject the candidate. |
| Existing cache fusion is mistaken for new work | Inflated expected savings and unnecessary churn | Confirm dispatch census first; treat fusion as baseline unless a remaining redundant launch is measured. |
| Isolated result does not transfer to chat | No target-level improvement | End-to-end A/B is the acceptance authority. |

## Sequencing and dependencies

T-spec records the user's confirmed implementation scope and updated performance targets. T85 validates the T84 attention candidate. While its model run is memory-blocked, T86 may proceed independently with small synthetic buffers and no model loaded. T86 measures the exact live MCG path against memory and register-resident controls. Metal cycle counts are not assumed to be directly observable: report them only if a validated counter and GPU frequency are available, otherwise use measured nanoseconds/code and static emitted-operation counts. Do not resume speculative tile scheduling or geometry sweeps already rejected by T52–T80. Any later shader candidate needs exact mapping/output checks and paired timing before end-to-end evaluation. T6 combines only independently correct, repeatably beneficial candidates and measures the updated 18.00/15.50 tok/s targets. Continue until both targets pass.

## Requirement-to-task mapping

| Requirement | Tasks |
|---|---|
| User-confirmed scope, restrictions, and acceptance values | T-spec |
| R1, R3, R9, R10 | T0, T6a, T6 |
| R2, R5, R8, R11 | T0, T1, T2, T2b, T2c, T2d, T2e, T2f, T2g, T2h, T2i, T2j, T2k, T2l, T2m, T2n, T2o, T2p, T2q, T2r, T5, T6 |
| R4, R12 | T0, T1, T2, T2b, T2c, T2d, T2e, T2f, T2g, T2h, T2i, T2j, T2k, T2l, T2m, T2n, T2o, T2p, T2q, T2r, T3, T4, T5, T6a, T6 |
| R6 | T0, T3 |
| R7 | T0, T4 |
| R4, R9, R11 | T35, T36, T6 |
| R4, R5, R11 | T37, T6 |
| R4, R5, R9, R11 | T38, T6 |
| R5, R11 | T39 |
| R4, R5, R11 | T40, T6 |
| R2, R4, R5, R11 | T41 |
| R2, R4, R5, R11 | T42 |
| R4, R9, R11, R13 | T85, T86 |
| R2, R4, R5, R11 | T43 |
| R2, R4, R5, R11 | T44 |
| R2, R4, R5, R11 | T45 |
| R2, R4, R5, R11 | T46 |
| R2, R4, R5, R11 | T47 |
| R2, R4, R5, R11 | T48 |
| R2, R4, R5, R11 | T49 |
| R2, R4, R5, R11 | T50 |
| R2, R4, R5, R11 | T51 |
| R2, R4, R5, R11 | T52 |
| R2, R4, R5, R11 | T53 |
| R2, R4, R5, R11 | T54 |
| R2, R4, R5, R11 | T55 |
| R2, R4, R5, R11 | T56 |
| R2, R4, R5, R11 | T57 |
| R2, R4, R5, R11 | T58 |
| R2, R4, R5, R11 | T59 |
| R2, R4, R5, R11 | T60 |
| R2, R4, R5, R11 | T61 |
| R2, R4, R5, R11 | T62 |
| R2, R4, R5, R11 | T63 |
| R2, R4, R5, R11 | T64 |
| R2, R4, R5, R11 | T65 |
| R2, R4, R5, R11 | T66 |
| R2, R4, R5, R11 | T67 |
| R2, R4, R5, R11 | T68, T70, T71, T72, T73, T74, T75, T76 |
| R1, R2, R3, R4, R5, R9, R10, R11 | T69a, T69b, T71 (if advanced) |
| R1, R2, R3, R4, R5, R9, R10, R11 | T72 (only if advanced to an opt-in route) |

### T86 implementation details and diagnostic limits

`crates/engine/tests/mcg_throughput.rs` extracts the complete current
`fused2_2col` and `colmajor_1col_sk2` bodies and their exact shared helpers.
The full arms retain shipped `CompileOptions::new()` (observed fast math on),
1,008/672 groups, and 256 threads/group. Independently compare their raw FP32
outputs with the named shipped pipelines, including full production shapes;
compare decoded half bits against the CPU MCG mapping. Source-derived corrupted
multipliers must fail both projection families and the helper/register oracles.

The address-matched load controls replace extraction/decode with two finite
masked-word conversions. Both packed words remain consumed. Keep the full
source load/shuffle/address/activation/reduction structure; compiler scheduling
and accumulation simplification may change. A full-minus-control gap includes
these changes and cannot be called the isolated cost of MCG integer instructions.
A separate register loop evolves two runtime words and consumes all eight
canonical decoded half values through separate integer checksums, avoiding
cancellation/dead-code elimination. Its loop, recurrence, rounding, checksum,
launch and store overhead are included in aggregate ns/code.

Use four rotating buffers at production shapes and 20 randomized A/B/A rounds,
with 16 dispatches per streaming arm, and same-kernel bracket variation. The
register probe uses 16,384 threads × 128 iterations × eight codes. Record the
available counter sets and command-line compiler availability. If emitted
instructions and GPU cycles are unavailable, report them as unavailable; a
source-operator count or `/usr/bin/time` CPU cycle count is not GPU instruction
or cycle evidence. This diagnostic never enables a different model kernel.

### User stop of benchmark work

On 2026-10-17 the user stopped further measurements and directed implementation.
T85 is suspended. Terminate the owned benchmark coordinator and active model;
retain partial evidence without calling it acceptance. Subsequent implementation
uses CPU and direct-kernel correctness checks, with no timing/profiling runs.

### T87/T88 — Remove host dispatch bookkeeping

T87 replaces `linear.rs::env_flag`'s shared `Mutex<HashMap<String,bool>>`
with one `OnceLock<bool>` per known switch in a central declaration. Keep a
single cache per name across every call site; separate call-site caches would
change first-read semantics. Inline literal-name selection so warm reads use
the corresponding cached boolean. Tests run isolated child processes to verify
all names with absent/empty/zero/present/non-Unicode values and subsequent
environment changes; no model or GPU is needed.

T88 changes `sk2_kernel_name` to borrow precomputed names for rates 1–8, with
an owned fallback for other byte values to preserve the existing missing-name
error path. Keep contig4 > interleaved one-column > one-column > two-column
precedence. Test every boolean combination and supported rate against the old
name-format contract, plus unsupported boundary rates, and assert supported
results borrow storage. No new shader, route default, output format, launch
geometry, or sampler behavior is introduced.

Order: commit T87 with its correctness evidence before implementing T88.
Map R14 to T87, R15 to T88, and R1/R2/R3/R10/R11 to both. Existing throughput
measurements justify removing recurring dispatch bookkeeping; no numeric
speedup is inferred and no new timing is authorized.

### T89 — Explicit contiguous bit-field extraction in live MCG helpers

Existing T86 shows a full-versus-load-only gap on the live kernels; use that
result instead of repeating diagnostics. Prior `extract_bits` rejection in
`spec/engine-performance` addressed the non-contiguous `0x8fff8fff` hash mask.
It does not address the contiguous 16-bit input-state windows. Apple MSL
specification (2026-06-04), §6.4/Table 6.2, p.203 documents unsigned zero-extension
and requires offset+width <= operand width. The six offsets are 16/13/10/7/4/1,
all legal for uint width 32. Cross-word windows are unchanged.

Replace `(A_hi >> offset) & 0xffffu` with `extract_bits(A_hi, offset, 16u)` in
vector, scalar, and fast helpers. Keep hash/FMA/half-add contexts untouched;
this exposes bit-field extraction to the backend without changing arithmetic
or layout. Compiler emission/benefit is unproven because the CLI Metal toolchain
is unavailable; do not call source expressions validated hardware cycles.

Compare production entry points with a frozen pre-change helper reconstructed
independently of the candidate helper; use all current T86 production and tail
shapes and canonical half bits. Inject wrong field offset into the changed
production source to prove the test reaches it, restore and pass. Reuse direct
correctness tests; do not run profiling, baseline, or scheduling sweeps.
Map R2/R5/R11/R13/R16 to T89. Acceptance throughput remains outstanding under
the user's stop-measuring instruction.

T89 also updates the T57 overlap comparator's literal source anchors in
`fused_mlp_quad_words.rs` to the new extraction spelling, retaining its
scheduling-only comparison. The separate frozen pre-T89 oracle is unchanged.

### T90 — Packed-word alignment through bit-field insert

The vector/scalar helpers repeatedly form `(wa<<sh0)|(wb>>rsh0)`. With
`rsh0=32-sh0`, the shifted `wb` occupies exactly bits [0,sh0-1], and inserting
`wa` into [sh0,31] gives the identical uint. Apple MSL §6.4/Table 6.2 p.203
specifies that insertion takes the low `bits` bits of the insert operand;
offset+width=32 is legal. Production 3-bit lane shifts are 3/11/19/27 (and
complements 29/21/13/5); no full-width shift occurs.

Change only these two high-word alignment expressions, retain low-word and
cross-word operations. Reuse the frozen pre-T89 helper to compare actual
shipped Gate/Up, one-column SK2, and SG8/SG4 QKV raw FP32 outputs; corrupt the
insertion offset by one bit in production source and require diagnosable
failure, then restore. Keep T57's source-literal scheduling comparator aligned
with the production spelling; never rewrite the frozen oracle. Map R17 to
T90 and retain R1/R2/R3/R5/R10/R11/R13 restrictions. No shader scheduling/grid
sweep or baseline run. Fewer source operations are a hypothesis, not a verified
emitted instruction count or an achieved throughput target.

### T91 — Record the single verification and restore the validated shader

Run only the authorized 512-token-context / 256-output-token candidate check,
with T79 QKV SG4 and one-column interleaved opt-ins, temperature 1/top-k 64/
top-p .95/seed 42. Reuse stored evidence; do not rerun a baseline. Preserve
binary/source hashes, CLI output, queue/swap snapshots and literal time fields.
The observed 14.473 tok/s misses R4 and does not establish AC4 benefit.
Restore `linear_repacked.metal` and the T57 literal comparator from `8f31dfb`,
verify byte identity with the committed known implementation, and rebuild the
release CLI. Retain the frozen helper correctness oracle and evidence of the
rejected implementation. This rollback claims neither causal regression nor
a new measured rate for the restored binary. No second performance run.

### T92 — Research and hardware reality reconciliation

Research primary Apple Silicon GPU architecture, ExLlamaV3, and MLX/OMLX references.
Reconcile the 11.352 ms short-context / 10.418 ms long-context targets with physical
hardware rooflines (273 GB/s unified memory wire bandwidth, zero swap growth).
Eliminate profiler artifacts (boundary flush gaps) and unearned fusion claims.

### T93 — Diagnostic tooling and hardware limiter profile

Establish diagnostic profiling via macOS 27 `gpucapture`/`gpudebug`. Profile the live
Gate/Up kernel (`linear_gemv_ishizuki_k3_fused2_2col`): 502 instructions per thread,
452 ALU (35 INT16, 96 INT32, 48 FP16, 63 FP32), 52 temporary / 32 uniform registers,
0 spilled bytes. Limiter analysis establishes the kernel is heavily bounded by the
Integer+Complex unit (85.16% limiter / 65.30% utilization), whereas MMU is 12.37%
and LLC is 12.95%.

### T94 — Live projection work, FP behavior, and memory backing inventory

Inventory all five live projection families:
1. Gate/Up (60 layers): `fused2_2col` (K=5,376, N=21,504, 24.70 ms, 210.6 GB/s).
2. Down (60 layers): `colmajor_1col_sk2_interleaved` (K=21,504, N=5,376, 12.77 ms, 203.7 GB/s).
3. QKV (60 layers): sliding `fused3_sk2_sg4_v8`, full `fused2_2col` (11.09 ms, 2.024 GB).
4. O proj (60 layers): `colmajor_1col_sk2_interleaved` (7.12 ms, 162.3 GB/s).
5. LM Head: `linear_gemv_ishizuki_k6` (4.13 ms, 257.8 GB/s).
Confirm exact FP32 fast-math contraction requirements and zero swap growth across 11.7 GiB physical footprint.

### T95 — Candidate selection (Candidate R21)

Select Candidate R21: Vectorized `half4` unpack and packed `half2` addition in `extract_v_mcg_32`.
- Limiter targeted: 85.16% Integer+Complex ALU limiter and 48 scalar FP16 instructions per thread.
- Removable work: Replace 8 scalar `half2` unpacks and 8 scalar half additions with 4 vector-pair
  reinterprets via `as_type<half4>` and 4 packed `half2` vector additions (`h.xz + h.yw`).
- Numerical invariant: Strict bit-exact equality of raw FP32 projection bits with frozen baseline
  `fixtures/mcg_shift_mask.metal`.
- Rejection condition: Any 1-ULP deviation or increase in register spill rejects the candidate immediately.
Map R21 to T95 and T96; map R1/R2/R3/R5/R10/R11/R13/R18/R19/R20 to T95–T96.

### T96 — Candidate implementation and validation

Implement Candidate R21 in `crates/kernels/src/linear_repacked.metal`.
Verification protocol:
1. Sabotage test first: deliberately corrupt the candidate unpack (e.g. mutate `s01.x` by 1 ULP), run
   `cargo test -p kaplumba-engine --test mcg_throughput bitfield_projection_outputs_match_frozen_shift_mask_helpers`,
   confirm diagnosable test failure on production shapes.
2. Revert sabotage: run `mcg_throughput` and `live_kernel_bit_exact`, confirm 100% bit-exact pass.
3. Update `tasks.md` with status and commit hash.

### T97 — Recapture and compare R21 compiler/counter profile

Profile the live R21 Gate/Up PSO using macOS 27 `gpucapture`/`gpudebug` under the exact
T93 diagnostic route. Quantify the instruction count delta (ALU, FP16, INT32) and
Integer+Complex limiter against the pre-R21 baseline (502 instructions, 48 FP16,
85.16% limiter). Verify register footprint remains <= 52 registers with 0 spills.

### T98 — Eliminate redundant loop-exit barrier in 1col_sk2_interleaved

In `linear_gemv_ishizuki_k3_colmajor_1col_sk2_interleaved` (used by `o_proj` and `down_proj`),
remove the trailing `threadgroup_barrier(mem_flags::mem_threadgroup)` at line 2677.
Because `ntg == total_groups`, the outer loop iterates exactly once; the store to
`y` by `lid < 16u` completes independently, and forcing all 256 threads to synchronize
before kernel return is unnecessary latency. Verify with fail-first sabotage testing
and live production shape parity.

### T99 — Vectorize 32-bit half2 input activation loads in GEMV inner loops

In `crates/kernels/src/linear_repacked.metal`, replace the scalar 16-bit input loads:
`xr0[0], xr0[1], xr0[8], xr0[9]` and `xr1[0], xr1[1], xr1[8], xr1[9]` in `fused2_2col` (Gate/Up),
`1col_sk2` / `1col_sk2_interleaved` (Down/O), and `2col_sk2` / `2col_sk4` with 32-bit aligned `half2` vector loads:
```metal
const device half2 *xr0 = (const device half2 *)(x_cur + (tk + 0u) * 16u + r0);
const half2 xr0_01 = xr0[0];
const half2 xr0_89 = xr0[4];
const float p00 = float(xr0_01.x);
const float p01 = float(xr0_01.y);
const float p02 = float(xr0_89.x);
const float p03 = float(xr0_89.y);
```
Alignment proof: `r0 = (lane % 4u) * 2u` is strictly even (0, 2, 4, 6), and `tk` is a 16-element tile index,
so `(tk * 16u + r0) * sizeof(half)` is guaranteed to be a multiple of 4 bytes. `r0 + 8` is also even (8, 10, 12, 14),
so `xr0[4]` is guaranteed to be 4-byte aligned. Converts 8 scalar 16-bit memory operations into 4 32-bit operations
per loop trip. Preserves identical 16-bit values, identical scalar conversions, identical accumulation order,
and 100% bit-exact raw FP32/FP16 values.

### T100 — Eliminate thread stack spilling via struct/vector return in extract_v_mcg_32

In `crates/kernels/src/linear_repacked.metal`, replace the pass-by-pointer signature `extract_v_mcg_32(..., thread float v[8])`
with a direct struct return `mcg_v8 { float4 lo; float4 hi; }`.
Preserves exact scalar multiplication and addition order while eliminating addressable thread stack variables
that cause compiler spill risk under register pressure.

### T101 — Hoisted 4-load memory issue in 1col_sk2_interleaved (Down Projection)

In `linear_gemv_ishizuki_k3_colmajor_1col_sk2_interleaved` (down_proj, ~19.8% of decode step time), the loop unrolls two trips of the pair (`tk` and `tk + step`).
Previously, trip 2's weight quad-word loads (`x0_0`, `x1_0`) were issued only after trip 1's dequantization and accumulation finished.
Hoist the load of `x0_0` and `x1_0` to the top of the unroll step alongside `w0_0` and `w1_0`.
This issues all 4 quad-word loads (16 bytes per thread) to the memory hierarchy concurrently, hiding trip 2's DRAM access latency behind trip 1's MCG bitfield extraction and arithmetic.
Preserves exact accumulation order: `acc0 += p00 * v0_0 + ...`, then `acc0 += p10 * v1_0 + ...`, then `acc0 += q00 * vx0_0 + ...`, then `acc0 += q10 * vx1_0 + ...`.
Guarantees 100% bit-exact parity.

### T102 — Modernize QKV projection: hoist 4-load issue, half2 activation loads, and mcg_v8 struct return in fused3_sk2 and fused3_sk2_sg4_v8

In `linear_gemv_ishizuki_k3_fused3_sk2` and `linear_gemv_ishizuki_k3_fused3_sk2_sg4_v8` (QKV projection, ~8.9 ms / 13.3% of decode step time):
1. **Hoisted 4-load memory issue**: Hoist all four quad-word weight loads (`w0, w1, w2, w3`, 32 bytes per thread) to the top of the unroll step before dequantization, allowing all memory read requests to issue in parallel to DRAM/SLC.
2. **Vectorized 32-bit half2 input activation loads**: Replace the 16 scalar 16-bit loads (`xr0[0], xr0[1], xr0[8], xr0[9]` through `xr3`) with 8 aligned 32-bit `half2` vector loads (`xr0[0], xr0[4]`, etc.), halving activation load instructions.
3. **mcg_v8 struct return**: Replace `extract_v_mcg_32_scalar` and the addressable `thread float v[8]` stack array with `extract_v_mcg_32` returning `mcg_v8` struct by value, eliminating thread stack allocations and register spilling across all 60 layers.
Preserves exact scalar multiplication and addition order (`part0 += p00 * v0.lo.x + ...`, then `v1`, `v2`, `v3`). Guarantees 100% bit-exact raw FP32 parity.

### T103 — Modernize QKV 2-column single-pass GEMV (`fused3_2col`)

Route the single-pass QKV kernel by default after replacing scalar activation loads with aligned `half2` loads, hoisting the four packed quad-word loads, returning `mcg_v8` by value, and using a conditional loop-exit barrier. Preserve scalar accumulation order. Validate with the fused3 oracle and fail-first sabotage before benchmarking.

### T104 — Rebalance fused Gate/Up dispatch and unroll K3 two-column GEMV by two trips

In `crates/kernels/src/linear.rs`, use one threadgroup per paired output tile for fused2 Gate/Up. In `linear_repacked.metal`, issue the four first-trip and four second-trip packed quad-word loads before dequantization, then accumulate the two trips in the original serial order. Preserve the one-trip remainder and K tail. Keep the uniform exit barrier safe for multi-group grid-stride dispatch. Validate with `fused_bit_exact`, fail-first accumulator sabotage, and a clean zero-swap sustained decode sample before making any speed claim.

### T105 — Profile Gate/Up and Down; assess Split-K2 and FFN intermediate fusion

Collect GPU attribution and interleaved 64-token samples. Check the active K loop's tile coverage, try the existing Split-K2 Gate/Up route, and compare the finalizer's share to the decode step. Close this evaluation without product edits if the exact fusion candidates remain slower and Split-K2 loses. T105 results are in `evidence/t105-gateup-finalizer/summary.md`; Split-K2 is rejected (14.797 vs 15.580 tok/s), the requested 32-tile outer increment is already present, and the prior exact co-GELU option is slower. The raw intermediates account for about 20.6 MB logical read+write across all 60 layers, with an ideal bus time below 0.1 ms. This is too small to close the target gap alone.

### T106 — Test low-register Gate/Up dispatch

Prototype the existing `linear_gemv_ishizuki_k3_colmajor_contig4` independently
for Gate and Up, with one output tile per threadgroup and the existing exact
Gate/Up finalizer. Select it only through an opt-in environment switch so the
baseline remains directly measurable. Compare full transformed-fp16 output
against the independent co-GELU implementation at boundary and production
shapes, corrupt the candidate kernel output and require a diagnostic failure,
then run interleaved 64-token A/B/A/B/A/B hardware measurements. Keep the route
non-default if it loses. This evaluates the user-authorized low-accumulator
alternative before attempting a more complex paired kernel. Map R4/R5/R13 to
T106; preserve exact arithmetic and fixed-size scratch.

### T107 — Pair one-column Gate/Up outputs

Add a separate experimental MSL kernel and opt-in encoder branch. Each
threadgroup computes one output tile from Gate and the corresponding tile from
Up, using two independent one-column accumulators (two values per projection)
and the current exact scalar accumulation sequence. This keeps the current
single fused dispatch count while reducing the number of output columns held
per projection in each group. Write raw f32 Gate and Up results to existing
scratch buffers, then call the unchanged finalizer. Honor `stride_x` for the Up
activation pointer when input-sign vectors differ. The experiment must remain
non-default unless transformed-fp16 parity, sabotage, and interleaved end-to-end
measurements pass. Map R4/R5/R13 to T107; no KV or quality changes.

T107 outcome: exact parity and sabotage passed, but three interleaved 64-token
candidate samples were all below baseline (14.897 vs 15.569 tok/s median).
Leave the candidate opt-in and do not promote it. Results are recorded in
`evidence/t107-profile/summary.md` and `evidence/t107-paired-gateup/summary.md`.

### T108 — Launch one-column Gate/Up tiles together

Add a second experimental route that dispatches one column tile per
threadgroup, selecting Gate or Up from the group index. For equal production
widths, groups `[0, N/16)` cover Gate and `[N/16, 2N/16)` cover Up; the kernel
uses a single two-output-accumulator reduction and one selected packed-weight
stream per group. This avoids T106's separate launches and T107's two-stream
per-group resource pressure while exposing 2,688 groups in one launch. Use the
existing raw buffers and exact finalizer, with Up activation offset from
`stride_x`. Validate output bits and full writes, sabotage the selected output,
and keep the route opt-in unless A/B/A/B/A/B model runs show a gain.

T108 outcome: exactness and fail-first passed, but the combined one-column grid
was slower than `fused2_2col` (15.386 vs 15.571 tok/s median). Keep it opt-in;
the route is recorded in `evidence/t108-single-dispatch/summary.md` and must not
become default.

### T103 — Modernize QKV 2-column single-pass GEMV (fused3_2col) and route as default over split-K

In `linear_gemv_ishizuki_k3_fused3_2col` (QKV projection single-pass):
1. **Vectorized 32-bit half2 input activation loads**: Replace scalar 16-bit loads with aligned 32-bit `half2` vector loads (`xr0[0], xr0[4]`, etc.).
2. **Quad-word load hoisting**: Hoist all 4 quad-word loads (`load_indexed_quad_words(t0_0, word, target_lane, last_lane)`, etc.) together to the top of the unroll step before dequantization, issuing all DRAM requests concurrently.
3. **mcg_v8 struct return by value**: Replace `extract_v_mcg_32(..., v)` with `mcg_v8` return by value consumed directly into accumulators, eliminating thread stack allocations across all 60 layers.
4. **Conditional loop-exit barrier**: Replace redundant barrier with `if (tg + ntg < total_pairs) threadgroup_barrier(...)`.
5. **Default routing**: Route QKV to `fused3_2col` by default (`if env_flag("KAPLUMBA_USE_SK") || env_flag("KAPLUMBA_QKV_SK2")`), eliminating split-K partial reduction buffer allocation and finalization pass for Gemma 4 31B.
Preserves exact scalar multiplication and addition order (`acc0 += p00 * v0.lo.x + ...`). Guarantees 100% bit-exact parity.

### T109 — Modernize live O-projection `colmajor_2col`

The O-projection host route in `crates/kernels/src/linear.rs` selects
`linear_gemv_ishizuki_k3_colmajor_2col` for the production K=4096/N=5376
shape. Modernize only that Metal kernel: use the established indexed quad-word
helper and by-value `mcg_v8`, aligned `half2` activation loads, and a paired
two-trip K schedule that hoists the eight packed-word loads before dequantizing.
Preserve the order of every update to the four accumulators, the K remainder,
the shared reduction, and a mandatory pre-reduction barrier. The trailing
grid-stride barrier is conditional on `tn + ntg < pairs_n`.

Requirement mapping: bit-exact O projection and no quality loss → direct O
case in `live_kernel_bit_exact`; fused-route regression → `fused_bit_exact`;
path observability → inject +10 into O-only `acc0_0`, require the live test to
fail at O, restore and require a clean pass; throughput impact → interleaved
64-token A/B measurements through `scripts/gpuq try --`. Do not claim the 18
tok/s acceptance target unless sustained measurement reaches it.

#### T110 result

The prototype was implemented and validated, but not retained. The interleaved
baseline/candidate/baseline 64-token runs measured 15.652/15.655/15.668 tok/s.
The candidate's two-run median was 15.6615 tok/s, only 0.0095 tok/s above the
single interleaved baseline sample and indistinguishable from run-to-run noise.
It does not satisfy the plan's measured-throughput retention criterion. The
GPU-side chain and accompanying runtime/test changes were reverted; the exact
GPU token→embedding experiment and negative performance result are recorded in
`implementation_notes.md`. Existing host row staging remains the production
path.

### T111 — Pre-submit the device-token sparse decode step

T110's producer-tail embedding lookup did not improve latency because the next
encoder was still withheld until after the previous token's host EOS check. For
T111, the deferred step will instead start with the existing exact
`encode_embedding_scaled` dispatch, reading its input token ID from the
previous command buffer's device-written ping-pong slot and the original sparse
embedding table. Encode layer 0 and the remaining forward after that lookup,
then commit the command buffer before waiting for the previous step. The single
Metal queue guarantees the producer's token write precedes the embedding read
and the embedding write to `hidden_a` precedes layer 0.

This permits one speculative forward to execute when the previous sampled token
is EOS or an output callback fails. On either path, wait for the submitted
forward and retract its one KV cursor position before returning. The extra
forward's token/logits are ignored and do not enter generated output. Host
callbacks still run in token order. Preserve synchronous known-token, prefill,
and profiled paths. Direct mapped-table reads may affect memory pressure, so
measure swap and retain only on repeatable A/B/A throughput gain. Exactness,
rollback, buffer ordering, and the 18 tok/s mission gate are specified by T111
in `tasks.md`.

#### T111 result

The eager-submit prototype preserved real-model token text and per-turn cache
positions against the barrier path, but regressed measured decode. Interleaved
64-token A/B/A/B/A/B samples were candidate 15.426, 14.791, 13.794 tok/s and
baseline 15.654, 15.616, 15.654 tok/s. The candidate median (14.791) was 5.5%
below baseline (15.654). Runtime and test changes were reverted; the release
binary was rebuilt from the restored source. T111 is closed as a negative
result. The original host row-gather/deferred-submit path remains active.

### T110 — Chain the next sparse embedding lookup on the GPU

The current steady-state sparse path encodes the next forward into deferred
buffers, waits for the current forward, reads the sampled token, copies that
token's raw embedding row from the mapped table on the CPU, then submits the
next forward. The next forward's layer 0 and remaining kernels are already
encoded before the wait; the post-wait work is token/EOS handling, the mapped
row copy, and commit. The proposed 1.5–2.5 ms cost is unmeasured.

Use the existing `encode_embedding_scaled` path, without a new approximation or
copy kernel. After the current forward's head writes `token_ids_decode[next_slot]`,
append the exact embedding lookup to the same producer encoder and write its
scaled FP16 result directly to `scratch.hidden_a`. The next deferred forward
skips its embedding dispatch and reads that buffer as layer 0 input. Queue order
ensures the producer's head, embedding lookup, and next forward execute in that
order. Keep the next forward unsubmitted until host EOS/error handling allows
it; this preserves discard of abandoned KV/sampler work. Continue to use CPU
row gathering for prefill, synchronous/profiled paths, and known-token initial
steps. Do not add the embedding mapping to the residency set or copy the full
table. Preserve odd byte offsets and BF16 widening exactly.

Requirement mapping: exact chained token→embedding→forward dependency and
BF16/FP16 parity → focused GPU integration test against the synchronous row
path plus fail-first corruption; EOS discard and submit ordering → chat and CLI
pipeline tests; full projection regression → `live_kernel_bit_exact` and
`fused_bit_exact`; performance value → interleaved 64-token model runs using
`scripts/gpuq try --`. If mapped-table reads increase swap or fail to improve
measured decode throughput, revert the runtime change and retain the negative
result. T110 tests this steady-state mechanism; the full 18 tok/s mission gate
remains unchanged.

### T112 — Fuse post-attention residual/norm with dual Gate/Up sign transforms

**Review decision:** approved for implementation as the next auxiliary-kernel
candidate. The supplied per-kernel profile identifies 3.65 ms/token across
post-attention residual normalization, pre-FFN normalization, and norm/sign
transform work. Source confirms that this checkpoint takes the separate path
because Gate and Up input sign vectors differ. Existing composite kernels cover
shared-sign cases only. GEMV schedule work has already been extensively
measured; the head is near the bus ceiling. This candidate directly removes
intermediate dispatches on the live differing-sign decode path while preserving
all model arithmetic.

**Design:** Add a dedicated `post_attn_pre_ffn_dual_transform` Metal kernel and
pipeline. Keep the current reductions and arithmetic sequence: accumulate
post-attention projection squares; apply the post-attention norm scale; add the
residual and round to `half`; accumulate the rounded residual result's squares;
apply the pre-FFN norm scale and round to `half`; independently multiply that
half value by Gate and Up input signs; run the existing SIMD butterfly for each
projection; and round each output to `half`. Write the residual result to
`scratch.hidden_b`, Gate's transform at offset zero of `scratch.transformed`,
and Up's transform at offset `2 * hidden_size` bytes. Do not change the existing
shared-sign or prefill paths. In `model.rs`, select this fused path only for
single-token decode with Gate and Up permutation mode 1 and differing signs;
fall back unchanged for all other cases. T113's interleaved model runs showed a
repeatable sustained gain; the route is now default-on, with
`KAPLUMBA_NO_POST_ATTN_DUAL_TRANSFORM` as the baseline comparison override.

**Exactness gate:** Add an integration test that compares all three output
buffers bit-for-bit against the existing sequential `ElementsKernels` and
`LinearKernels` path. Cover a one-block boundary and production width 5,376,
distinct Gate/Up signs, full output initialization/coverage, and canaries around
the transformed regions. Sabotage the Up output arithmetic and prove this test
fails diagnostically before restoring it and getting a clean pass. Then run
`live_kernel_bit_exact` and `fused_bit_exact`.

**Sequence:** T112 implements and proves exactness with the candidate opt-in.
T113 performs the release model benchmark after the memory gate permits a valid
load, compares candidate and baseline in alternating order, and either retains
the opt-in or reverts its selection. This task targets an auxiliary cost; it
cannot alone satisfy the end-to-end 18 tok/s requirement.

#### T113 result

The six supplied A/B/A/B/A/B 64-token runs measured baseline 15.580, 15.484,
15.703 tok/s (median 15.580) and candidate 15.638, 15.801, 15.801 tok/s
(median 15.801), a +1.42% improvement. All token text matched bit-for-bit and
the model locked 12,046,221,312 bytes with no swap inflation. T112 is now the
default differing-sign route. T113 remains a local gain and does not meet the
18 tok/s target.

### T114 — Fuse input RMSNorm with distinct Q/K/V transforms

**Review decision:** approved for implementation based on the supplied dispatch
census and the current source path. The target currently runs RMSNorm plus two
sign transforms, and a third where V exists. User profiling attributes about
1.31 ms/token to this norm/transform boundary. One kernel can remove those
launches while writing all outputs needed by the existing QKV projections.

**Exactness design:** Add `input_norm_and_qkv_multi_transform`. Launch one
threadgroup of 1,024 threads. Preserve the current 256-thread norm's arithmetic:
only lanes 0–255 accumulate `input[i] * input[i]` at stride 256; lanes 256–1023
write zero partials. Reduce the 1,024-element array from stride 512 so the
resulting tree is bit-identical to the current 256-thread tree (the extra first
level only adds zeros). Retain the same `rsqrt` expression and `half(input *
inverse * weight)` rounding. All 32 simdgroups then map 128-element blocks with
`b = sg; b += 32`, write `normed`, and independently execute the existing
sign-multiply/Hadamard/fp16 output sequence for Q, K, and optional V. Outputs
occupy half-element offsets 0, `width`, and `2*width`. When V is absent, use a
valid placeholder binding but do not read V signs or write its segment.

**Routing and validation:** The candidate was initially opt-in with
`KAPLUMBA_QKV_MULTI_TRANSFORM=1` on the non-shared-sign decode path. T115
passed the benchmark gate and promoted it to default; the baseline is available
with `KAPLUMBA_NO_QKV_MULTI_TRANSFORM`. Preserve the shared-sign fused path,
cross-layer precompute, and prefill path. Compare
normed/Q/K/V raw half bits with existing sequential GPU kernels at width 128 and
5,376, with and without V, distinct sign vectors, output canaries, and a
fail-first K/V corruption. Then run `live_kernel_bit_exact` and
`fused_bit_exact`. Benchmark the model with the mandated `gpuq try` command and
promote only on interleaved sustained gain without swap growth. This candidate
does not alter the overall 18 tok/s acceptance gate.

### T115 — Benchmark the multi-sign QKV candidate

Run alternating default/candidate 64-token samples through `scripts/gpuq try --`.
Promote only if median sustained rate improves without swap growth and all 64
generated tokens remain identical. The supplied T115 samples met this gate:
candidate median 15.890 tok/s versus baseline 15.798 (+0.092 tok/s), identical
text, and no swap growth.

### T116a — Evaluate Gate/Up second-trip activation prefetch

**Review decision:** Approved for a model-free, source-derived experiment only.
The historical unroll results close the wider-unroll branch; T116a tests an
independent activation-read scheduling change with the existing tile ownership.
Production integration requires both exact parity and a timing win beyond A/A
spread. The current limiter evidence targets MCG/integer issue, so accumulator
reduction changes are excluded from this task.

**Evidence and discriminator:** The current production family is
`linear_gemv_ishizuki_k3_fused2_2col`, 25.2 ms/token in the supplied profile.
T93/T97 measured the Integer+Complex unit as the dominant limiter on this
kernel. T2j's manual four-tile expansion lost 4/5 isolated pairs; T81's
four-tile candidate failed production raw FP32 parity. Do not repeat wider
unrolling. Instead move only the second trip's four aligned activation `half2`
loads (`tk+SG*2` and `tk+SG*2+1`) before first-trip decode/accumulation. This
can overlap activation reads with the current trip's integer-heavy MCG decode,
without creating additional decoded vectors or changing the FP update order.

**Sequence:** In `crates/engine/tests/fused_mlp_quad_words.rs`, construct a
same-source candidate pipeline and comparator. First test full raw-f32 equality
and NaN-prefilled output coverage for K=256 and K=5,376, shared and distinct
input-sign stride cases. Sabotage a second-trip activation address and require
a diagnostic failure, then restore and pass. Only then run randomized
rotating-buffer GPU timestamp A/B/A pairs against the shipped pipeline with
same-kernel A/A controls. Promote the source schedule only if the median gain
clears measured control noise. A model benchmark is a later gate and may run
only when `gpuq status` permits it. This candidate does not alter the one-column
Down/O kernel or its reduction tree.

**Requirement mapping:** R5/R13/R19 → T116a source-derived exact candidate,
fail-first, and limiter-targeted discriminator; R2/R11 → exact direct test and
sabotage; R4/R9 → isolated timing first, then a separately authorized model
measurement through `gpuq try --` if the isolated gate passes.

### T116b — Evaluate Down/O second-trip activation prefetch

The active Down/O path is `linear_gemv_ishizuki_k3_colmajor_1col_sk2_interleaved`.
Its loop issues both packed-word pairs near the top, processes the first pair
through MCG decode and two accumulators, and then reads the second pair's
activation vectors. Prototype a source-derived candidate that moves only those
second-pair activation half2 reads before first-pair decode. Preserve SK2 tile
ownership, exact accumulator update order, split boundary, tail, simdgroup
shuffles, shared reduction, output layout, and barriers. Compare raw FP32 split
partials against production at K=1,024/N=256 (the first shape exercising two
trips) and K/N=5,376, with NaN-prefill coverage and
fail-first second-pair activation-address corruption. Only on exact parity,
compare using rotating-buffer GPU-timestamped A/B/A with A/A controls. Keep the
candidate independent of T116a. T43/T44 reject other SK2 unroll widths, so do
not change its K step.

### T117 — Fuse O-projection finalization with post-attention dual Gate/Up transform

**Context & Motivation:**
For `Gxma-repacked`, Gate and Up have differing input signs (`!gate_up_share_input_signs`).
Currently, O-projection executes GEMV into `scratch.raw`, followed by
`linear_finalize_simd_sk2` (or `linear_finalize_simd`) writing `scratch.proj` to DRAM.
Then `post_attn_pre_ffn_dual_transform` reads `scratch.proj` from DRAM, computes
post-attention RMSNorm, adds residual `input`, computes pre-FFN RMSNorm, and computes
dual Gate and Up Hadamard/sign transforms into `scratch.transformed`.
This costs 60 unnecessary intermediate DRAM roundtrips (10.75 KB each = 645 KB/token)
and 60 extra kernel dispatches per token.

**Technical Design:**
1. Metal Shaders (`crates/kernels/src/linear.metal`):
   - `linear_finalize_o_proj_and_dual_transform_sk2`: 1 threadgroup of 1024 threads (32 simdgroups).
     - Step 1: 32 simdgroups reduce `raw[base] + raw[base + n]`, apply `transform_simd` and `o_out_signs`, storing into `shared_buf[5376]`.
     - Step 2: Threads `lid < 256u` accumulate sum-of-squares with step 256u (preserving exact 256-thread RMSNorm addition order); tree reduction down to `partial[0]`; compute `inv1`.
     - Step 3: Threads `lid < 256u` compute `normed1`, add `residual[i]`, store `hidden_b[i] = hb`, store `shared_buf[i] = hb`, and accumulate `hb * hb` with step 256u; tree reduction down to `partial[0]`; compute `inv2`.
     - Step 4: 32 simdgroups compute Gate and Up Hadamard/sign transforms from `shared_buf`, writing `transformed[base]` and `transformed[width + base]`.
   - `linear_finalize_o_proj_and_dual_transform`: identical to `_sk2` except Step 1 reads un-split `raw[base]`.
2. Rust Encoders (`crates/kernels/src/linear.rs`):
   - Add pipeline compilation for both kernels.
   - Add `encode_finalize_o_proj_and_dual_transform_sk2` and `encode_finalize_o_proj_and_dual_transform`.
3. Model Integration (`crates/engine/src/model.rs`):
   - In single-token decode for `!gate_up_share_input_signs` when `gate_proj.permutation_mode == 1 && up_proj.permutation_mode == 1`:
     - Dispatch `encode_input_transform` for `o_proj`.
     - Dispatch `encode_gemv_raw_sk2` (or `encode_gemv_raw` if `KAPLUMBA_O_NOSK`) into `scratch.raw`.
     - Dispatch `encode_finalize_o_proj_and_dual_transform_sk2` (or `encode_finalize_o_proj_and_dual_transform`).
     - Opt-out flag: `KAPLUMBA_NO_FINALIZE_O_DUAL_TRANSFORM` restores the sequential path.
4. Correctness & Verification:
   - Direct integration test comparing sequential vs fused output across boundary (`width=128`) and production (`width=5376`) shapes, asserting 100% bit-exact equality on `hidden_b` and `transformed` (Gate, Up, and canaries).
   - Mandatory fail-first sabotage (e.g. mutate `inv1` or output values), confirm test failure with diagnosable message, restore and confirm clean pass.
5. Benchmark & Promotion:
   - Alternating A/B 64-token hardware benchmarks via `scripts/gpuq try --`.

### T118 — Overlap host text streaming and detokenization with GPU forward execution

**Context & Motivation:**
In the pipelined decode loops of `crates/engine/src/chat.rs` and `crates/engine/src/generate.rs`, the host previously waited for step N's GPU execution to complete via `wait()`, read the predicted token, and executed `output_result`:
- `detokenizer.push(token)`
- `reply.push_str(&chunk)`
- `on_text(&chunk)` (in the CLI, this is `print!("{chunk}"); io::stdout().flush()`).
Only *after* `output_result` returned did the loop stage the deferred sparse embedding row and call `enc.commit_terminal()`.
Because terminal I/O and `stdout().flush()` require synchronous OS write syscalls and terminal updates taking 1.0–2.5 ms per token, the GPU sat 100% idle between step N finishing and step N+1 being submitted. This caused interactive chat to run at ~15.5 tok/s despite the underlying GPU forward path running at 16.14+ tok/s.

**Technical Design:**
1. Chat Loop (`crates/engine/src/chat.rs`):
   - At iteration `step > 0`:
     - Wait for `previous.wait()`.
     - Read `token = self.model.read_host_token(step - 1)`.
     - Check EOS: if `self.eos_ids.contains(&token)`, discard deferred row, retract caches, and break.
     - **Immediately stage and submit step N+1:**
       `self.model.stage_pipelined_embedding_row(&mut enc, step % 2)?;`
       `enc.commit_terminal()?;`
       `prev = Some(enc);`
     - **Execute host text processing in parallel with GPU execution:**
       Run `output_result` (`generated.push`, `detokenizer.push`, `on_text(&chunk)`).
       If an error occurs (e.g. Broken Pipe), wait on `prev.take()`, retract cache, reset GPU caches, and exit cleanly.
   - At `step == 0`:
     - `pending` was encoded with `Some(token)` from prefill; stage and commit it to GPU so `prev = Some(enc)`.
2. Generator Loop (`crates/engine/src/generate.rs`):
   - Mirror the same structure: after `in_flight_enc.wait()` and the EOS check, stage the deferred row and commit `next_enc.commit_terminal()`.
   - Update `in_flight_enc = next_enc`.
   - Run `output_result` (`detokenizer.push`, `on_text(&chunk)`) while `next_enc` executes on the GPU.
3. Verification & Correctness:
   - Structural assertion in `crates/engine/tests/multi_turn_chat.rs`:
     Verify that `stage_pipelined_embedding_row` and `commit_terminal` precede `output_result` / `on_text`.
   - Fail-first sabotage verification on the ordering assertion.
   - Run `tests/multi_turn_chat.rs` suite and verify 100% bit-exact parity across turns.
4. Benchmarking:
   - Multi-turn interactive chat benchmark with the exact user prompt sequence (`hi`, `you tell me?`, `Idk? Write a long para first?`).
   - Demonstrate sustained throughput exceeding 16.0+ tok/s.

