# 66 Idea sweep: exact prefill wins beyond spec 65

## Goal
Generate, check against the code and rank NEW exact ideas that cut fresh paste5k TTFT (today ~12.3 s, 4,788 tokens),
so the coordinator can pick the next experiments. Ideas, not implementation.

## Facts every idea must respect (all measured; see spec 63/64/65 evidence)
- GPU busy 11.89 s:
  - dense GGUF projections 4.95 s (q8_0 2.10, q6k 1.45, q5k 0.60, iq4xs 0.37, q4k 0.34);
  - routed experts 4.48 s (4.94 TFLOPS in production vs 5.8-6.0 in a standalone microbench; cause under study in S1c);
  - expert repack 0.65 s; attention 0.61; GDN 0.39; hyper-connections 0.39; bf16→f32 0.17; MoE glue 0.23.
- SSD: 46.3 GB per paste, unique-expert floor ~46.1 GB, at most 7.71 GB/s → ≥6.0 s. Re-reads are only 0.21 GB.
- Killed already:
  - new expert kernels (S1a: tail/coop/quad, all ≤ m32l);
  - ANE (not bitwise);
  - lossless compression (1.009x);
  - 800 tok/s.
- CPU: 1.65 TFLOPS on whole exact jobs, without slowing the GPU (X2).
- Rules: bitwise-identical output; peak memory ≤ baseline + 500 MB; no quantisation change; no new hardware;
  C++/ObjC++/Metal only.

## Requirements
1. Each idea: the mechanism, the code location (file:line), the saving estimate with arithmetic (MEASURED/DERIVED/GUESS),
   exactness argument, memory cost, the risk, and a ≤1-day experiment that would confirm or kill it.
2. At least 8 ideas per worker, ranked by expected seconds saved × probability. No ideas already killed above.
3. A small microbench is allowed (through gpujob) only to sanity-check a top idea's key number.

## Acceptance
out/ideas-report.md with the ranked table and the per-idea sections; out/summary.txt with the top 3.
