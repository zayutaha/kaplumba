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

Checkpoint tensor inventory contains 29,286,727,680 text linear weights (exclude LM head and non-trellis tensors), hence 58,573,455,360 multiply/add FLOPs per prompt token. 150 tok/s needs 8.786 TFLOPS for these projections alone, before attention. Historical corrected native MMA issue probe measured ~8.30 TFLOPS (`spec/prefill-24k-90tps/pragma_peak_report.md`). This is a serious feasibility constraint, not a formal proof that every possible algorithm is capped there. Preserve exactness; do not promise 150 from a small kernel gain.

Primary references: [FlashAttention-2](https://arxiv.org/abs/2307.08691) motivates reducing work and improving partitioning; its CUDA speedups do not establish M4 speedups. [Apple MPP guide](https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf), §§2.3.2–2.3.3, discusses operand reuse and tile walk order; its tensor acceleration targets M5, so it does not provide a new native M4 operation or a justified peak multiplier. Durable reference `reference/omlx/omlx/custom_kernels/bonsai/csrc/quantized.h:1636` confirms native 8×8 fragment mapping. No AGPL code ported.
