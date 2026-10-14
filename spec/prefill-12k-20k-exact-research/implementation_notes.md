# Research handover

Scope initially confirmed by user: current branch/Gxma-repacked/M4 Pro; fresh 12k–20k prompts; exact raw FP32/FP16 and identical greedy/fixed-seed tokens. Subsequently expanded explicitly: “you can implement the spec too. no approval needed just implement the spec and ensure we get to 150t/s (at least).” Implementation and testing are now authorized; the 150 target must be measured honestly.

Source pin: `7178dee`; working tree clean before creating this folder. Existing decode research is separate.

Initial source finding: `model.rs:4179` sets text projection permutation mode 1 for checkpoint layout `colmajor`; `linear.rs:3740` excludes mode 1 from REGPIPE research eligibility. Therefore historical row-major REGPIPE measurements are not a current Gxma-repacked baseline.

Initial attention finding: `attention.metal:1600` full flash loop iterates its entire dispatch key range; `:1690` applies causal/window masks after QK; PV still executes on zero probabilities. Whole masked tiles are a candidate, subject to uniformity and bit-exactness probes. Sliding scalar GQA already avoids dead-key loads (`:834`) and zero-weight PV (`:894`), so the same claim must not be made about its expensive arithmetic.

Prior negative experiments read: `spec/prefill-24k-90tps/pragma_peak_report.md` rejects pragma/unroll and split accumulator fixes; corrects native MMA ceiling to ~8.30 TFLOPS and rejects transferring transcription results to shipping source. `spec/engine-performance/implementation_notes.md` reports many failed GEMM retile/prefetch experiments. Treat these as historical evidence, not new measurements.

## R1 — current production baseline

Unchanged `7178dee` build: `cargo build --offline --release -p kaplumba-cli --target-dir /tmp/kaplumba-prefill-audit/target -j 2` (44.81 s). Input is `"Explain the theory of relativity. "` repeated 2000 times plus `" Summarize the key points briefly."`, then newline and `/exit`. Fresh chat, no prefix reuse. Command: `scripts/gpuq try -- /usr/bin/time -l env KAPLUMBA_GPU_PROFILE=1 <binary> --model ~/.kaplumba/models/Gxma-repacked --chat --max-new-tokens 1 --temperature 0 --seed 42 < chat12k.txt`. Raw output: `evidence/baseline12k.txt`.

Actual 12,021 prefill tokens, 12 chunks, 60 layers; TTFT 155,107 ms → 77.500 prompt tokens/s. GPU own 154,572.379 ms, gap 191.750 ms, span 155,092.533 ms. Linear subtotal 112,541.803 ms (72.6% of TTFT); attention 40,435.108 ms (26.1%). This is one instrumented attribution sample, not a stable performance claim. The CLI's `6059 tok/s` is its one-generated-token decode accounting artifact; it is not prefill throughput.

Load 2396 ms; mlock weights 12,046,221,312 bytes, failed/evictable 0. Peak RSS 13,368,213,504 bytes; charged footprint 3,724,472,248 bytes. Neither footprint alone represents all clean mapped weights. Global swap 1331.56 MiB before/after, per-process swaps 0. Low top-unused warning was present; the user had explicitly authorized loading. GPU model process exited.

Checkpoint tensor inventory contains 29,286,727,680 text linear weights (exclude LM head and non-trellis tensors), hence 58,573,455,360 multiply/add FLOPs per prompt token. 150 tok/s needs 8.786 TFLOPS for these projections alone, before attention. The historical ~8.30-TFLOPS estimate was initially cited here, then WITHDRAWN after the source audit below found operation-count/output-storage bugs. Preserve exactness; do not promise 150 from a fixture rate or a small kernel gain.

Primary references: [FlashAttention-2](https://arxiv.org/abs/2307.08691) motivates reducing work and improving partitioning; its CUDA speedups do not establish M4 speedups. [Apple MPP guide](https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf), §§2.3.2–2.3.3, discusses operand reuse and tile walk order; its tensor acceleration targets M5, so it does not provide a new native M4 operation or a justified peak multiplier. Durable reference `reference/omlx/omlx/custom_kernels/bonsai/csrc/quantized.h:1636` confirms native 8×8 fragment mapping. No AGPL code ported.

## R2/R3 — isolated qualification

`probes.md` preserves complete temporary Swift sources. Compile with `swiftc -O <probe.swift> -o <probe>`; run through `scripts/gpuq try --`. Read shipping `.metal` at runtime and use current fast math. No source flags/accumulation order changed.

Colmajor REGPIPE: 7 row-count fixtures at K=N=256 plus M=1024 at K/N=5376/21504, 21504/5376 and 5376/16384. Raw FP32 differs in zero elements against actual `linear_gemm_mma`. Deliberately advancing prefetch by TWO K chunks instead of one changes raw outputs; large cases fail on 22,020,094 / 5,505,024 / 16,777,213 elements respectively. Timings across 16 ABBA pairs: REGPIPE saves 3.992% / 5.209% / 4.625%, each 16/16 positive pairs. 4SG and K32 are ~2.7–4.6% slower and rejected. Production test running on unmodified routing fails with selected id 1 instead of required id 3; output comparisons alone cannot conceal a fallback.

Attention probes: 144 small comparisons (BQ 1/2, tails, key counts 1–257, arbitrary rotated positions, finite random inputs and all-dead windows), plus 24 large comparisons through 20,480 keys, have exact raw FP32 state and FP16 output. Deliberately skipping the first LIVE tile fails both state/output comparison. This does not prove arbitrary extreme/signed-zero or non-finite behavior; further edge checks precede implementation. Pruning saves ~45% on the first 1024-query/1024-key chunk, but only ~2–3% on the final long-context chunk. Transpose alone is mixed/small; do not infer a large integrated gain. Timings and A/A spreads are in `evidence/attention_probe.txt`.

The first attention harness used an unnecessarily slow per-element `Data` slicing comparator and was terminated during its final timings, after preserving partial output. The corrected harness uses typed raw pointer comparisons; all correctness and timings were rerun. This changed the host comparison implementation, not the shader.

## I1/I2 — production REGPIPE selection

`linear.rs` now admits permutation mode 1 only for integer-3 MCG REGPIPE. Existing 4SG/K32 fallbacks and baseline override remain. Added exact raw-buffer capture and mode-1 dispatcher/canary/finalized-bit test to `tile_mma_variants.rs`. Initial test detects unchanged fallback at q=33/K=N=256, selected id 1 instead of 3. Actual production REGPIPE shader sabotage (`knext = kbase + 2*KCHUNK`) fails raw FP32 at element 0: actual `0xc1fdfb44`, reference `0xc18dad56`. Sabotage reverted; `linear.metal` has no permanent change in this step.

Verified after restoration, release build, serial GPU: kernel tile suite 5 passed/1 ignored subprocess entry (entry was exercised by its parent test); engine repack GEMM suite 3 passed; engine linear suite 9 passed, worst normalized CPU-reference GEMM error still 2.1603336e-3. These are affected suites, not a claim that every repository test passed. Logs in `evidence/`.

## Important rejected attention candidate

A finite signed-zero fixture defeats whole-tile pruning. Queries all 1; key 128 all 10 and other keys 0; values before/after that winner arranged as negative values, winner −0, future tile +0. The original zero-probability PV changes accumulator zero signs; skipping it does not. At 257 keys/3 queries, both BQ1 and BQ2 differ in 32,768 FP16 elements and 32,768 raw FP32 state elements. Prune+transpose fails too; transpose alone agrees. `evidence/attention_edge.txt`. Do not implement whole-tile skipping under the user's exact-bit contract. Investigating QK-only skipping with the original softmax/PV retained instead.

## Withdrawn initial native-rate estimate

Initial rerun printed 8.31 TFLOPS; `evidence/mma_peak.txt` is preserved as INVALID feasibility evidence. The advertised 24/32 chains were actually 22/30, every store overlapped, half operands were filled through an f32 pointer, and shared-memory bytes were printed as register counts. The resulting ~141.9-tok/s forecast is withdrawn. Source inspection discovered this after the initial run; the agent explicitly corrected its earlier user-facing ceiling statement.

## P2 — measurement repair and additional tile tests

`mma_peak.rs` now issues/stores true 24/32 chains, uses distinct initial seeds and output regions per chain and SIMD group, writes dense finite half operands as half, initializes output to NaN canaries, checks every stored element was computed, and labels static threadgroup memory in bytes. Removed universal/model ceiling forecasts. Source audit initially fails on shared SIMD-group output storage; deliberate missing `MMA(e7)` fails with 23 vs 24 calls. Actual GPU sabotage fails at `live24 sg=0 chain=23 element=0 value=185`. Restored source audit passes both tests and the GPU instrument passes controls: best fixture rate 7.68 TFLOPS; live16/live8 ×1.994 and iteration doubling ×1.968. This remains a fixture observation, not a universal limit.

Independent temporary probe uses exact 8/16/24/32 operations, distinct outputs for every chain/SG, distinct B fragments, loop-varying A operands, correct half data, NaN canaries, geometry equality at 1/2/4/8/16 SGs per threadgroup, and a missing-chain mutation. Observed ~7.0–7.46 TFLOPS; changing threadgroup density did not reveal a hidden 2× rate. Its missing-chain mutation is detected and iteration doubling is ~2×. `evidence/native_peak.txt`; source in `probes.md`.

Two further temporary 24-accumulator GEMMs preserve raw outputs on tested fixtures but lose to shipping REGPIPE. 128q×96n/K32 tile: −0.54% / −2.39% / −2.10% vs original baseline on gate/down/O shapes; REGPIPE is ~4.6–5.0% faster than that baseline. 256q×48n/K64 tile: +0.72% / −0.18% / −1.09% vs original, inside spread and again inferior to REGPIPE. Both rejected; neither exists in product code. These cover two untried ways to increase operand reuse without changing K-sum order. Sources/generators and logs preserved; no claim of production-path coverage for rejected prototypes.

## Further attention experiments / P1

QK-only skipping preserves the signed-zero fixture but measures −1.48% at 12k, +0.75% at 16k and +0.58% at 20k, with long-context effects comparable to A/A spread. Rejected. No attention shader modification ships. Query transpose is also rejected as mixed/small. `evidence/qk_probe.txt`, `qk_edge.txt`.

Direct comparison of existing BQ1/BQ2 shaders, exact raw pass state and FP16 outputs: zero differences on key tails, query tails, rotated positions, all-dead windows, finite signed-zero fixture and large 12k/16k/20k shapes. Ten ABBA pairs per shape: BQ1 is faster at 1024/2048/4096 keys by 6.71%/6.18%/2.45%; BQ2 is faster at 8192/12288/16384/20480 by roughly 2.32%/4.78%/5.97%/6.73% (ratios from paired times; log gain column expresses BQ1 relative to BQ2). Therefore trial crossover 8192 replaces 16384. Earlier historical recommendations to force BQ1 everywhere do not reproduce here. `evidence/bq_probe.txt`, `bq_sweep.txt`.

Production test covers keys 8191/8192/8193/12288/16384/20480, odd query counts 3/5, automatic dispatch FP16 comparison to explicit BQ1, and every raw FP32 O/m/s bit retained by the explicit pass kernels. Raw pass-state evidence is specifically about that state-writing path, not a claim to have inspected every private register in the plain kernels. Old crossover fails policy assertion (1 vs 2 at 8192). Actual BQ2-only output corruption (`+1` at its first fragment element) fails production output at element 0, reference bits 13940 vs actual 15773. Restored shader is byte-identical to HEAD; affected attention suites pass: 4 main/17 pass-exact/4 default-off/4 production pass-gate. Mutation logs preserved. New crossover remains subject to isolated real-model R/B comparison.

## Pending real-model test setup

Temporary owned worktree `/tmp/kaplumba-prefill-audit/quality-worktree`, base `11d47fa`, separate `/tmp/kaplumba-prefill-audit/quality-target`. Shipping ChatSession copied verbatim into a temporary external Rust harness except namespace adjustment and diagnostic token/logit capture. Actual engine weights, kernels, cache and pipelined sampler are used. Tokens print after each actual `generated.push`; capped initial logits are saved AFTER TTFT timing. Matrix selection is asserted using `last_gemm_mma_variant`.

Temporary-only atomic threshold hook switches legacy 16384 / trial 8192 in one binary without a process-cached environment variable. A=original GEMM+16384; R=REGPIPE+16384; B=REGPIPE+8192. R is included at 12k to isolate policy gain. Greedy and temperature-0.7/seed-42 chat, budget 32 tokens; all sessions freshly reset, no prefix reuse. Additional 16k/20k greedy pairs and short-chat pairs. Cache capacities are prepared and pages touched before timing equally for all arms, with caches empty, to remove unfair A-only allocation/growth costs. This measures fresh-prompt TTFT with warm allocations, not load-inclusive cold start. Only one model is loaded. All temporary hooks are outside the product tree and will be removed.
