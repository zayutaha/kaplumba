# L25 — GPU kernel ms/cycle — stance: literature

## Lens verdict (read first)

No GPU-kernel method in the literature can deliver 2x here. At 10.7 GB the cycle is 168.2 ms with
τ = 2.055 (FACTS.md:15) and the calibrated model puts ALL fixed GPU+host work at G = 32.73 ms/cycle
(FACTS.md:131). 24.4 tok/s needs a 84.2 ms cycle, i.e. 84 ms must be removed — 2.5× the entire GPU+host
bucket. Even hiding 100% of G gives 14.7 tok/s (FACTS.md:137). My independent derivation agrees:
168.2 − 32.73 = 135.5 ms → 2.055/0.1355 = 15.2 tok/s (DERIVED). At 15 GB the GPU bucket is 41.03 ms
(MoE 16.68, dense GGUF 15.22; FACTS.md:40-47); no 10.7 GB per-bucket ledger exists (FACTS.md:48), so
the ~33 ms G is the only defensible 10.7 GB bound. **Ceiling for this lens ≈ +1–3 tok/s (≈15 tok/s
total), not 24.4.** The two records below are the only literature techniques that are exact, not
already killed, and cheaply falsifiable offline; both are small.

## Literature scan — methods already dead here (do not re-propose)

| method (paper/engine) | verdict here | source |
|---|---|---|
| CUDA graphs / persistent command buffers (vLLM, TensorRT-LLM inflight batching) | KILL, +3–5% at best; T16 fusion 0.041 ms/cycle vs 3 ms gate | `70-sixteen-at-10gb/ideas/EXTREME_LOG.md:44`, `70-sixteen-at-10gb/implementation_notes.md:56-57` |
| LUT / bit-serial matvec (T-MAC 2024, LUT-GEMM) | KILL: codebook has only 8 distinct values so a 7-select chain beats a LUT; oMLX forbids dynamic table index on Apple | `spec/engine-performance/spec.md:178`, `.../implementation_notes.md:826`, `reference/omlx/omlx/custom_kernels/bonsai/csrc/quantized.h:612-613` |
| oMLX gate/up concat fusion | KILL −2.3% | `spec/engine-performance/spec.md:179` |
| llama.cpp graph fusion (`ggml-metal-fusion.cpp`, TOPK_MOE/MOE_REDUCE) | reductions change summation order; local instance = killed T16 | `70-sixteen-at-10gb/ideas/LOG.md:283` |
| exllamav3 coalesced trellis staging | 15% slower here | repo `AGENTS.md` §7 reference list |
| Marlin/Machete tensor-core INT4 GEMM | N/A — no tensor cores on Apple GPU; dense q80 already 182–240 GB/s (67–88% of peak) | `19-dense-kernel-bandwidth/implementation_notes.md:6-8` |

---

### IDEA one-wave grid-stride GGUF decode kernels + cold autotune
- lens / stance: L25 / literature (exllamav3 `exl3_gemv.cu:58-61,168-169`, `:kernel.cuh:295`; cold-autotune from `exllamav3 coop_autotune.cu:329-339`, both surfaced in `70-sixteen-at-10gb/ideas/LOG.md:281-285`).
- mechanism: launch the `gguf_linear.metal` / `moe_gguf.metal` decode kernels with threadgroups capped at one co-resident GPU wave, grid-striding over output tiles; keep each tile's K-partition fixed. Tune tile/row parameters offline with an L2-thrash buffer before every timed sample so A/B is not fooled by L2 warmth (the project's own adopted methodology, LOG.md:285). This targets the launch/ramp/tail cost idea 19 identified as the real per-dispatch gap, not kernel MAC throughput.
- exact because: only the mapping of output tiles to threadgroups changes; each output element keeps the same dequantisation, the same K order and the same accumulation order (fixed K-partition is explicit). Bit-identical outputs; sampling distribution unchanged.
- memory delta: 0 MB at runtime (the L2-thrash scratch is test-only and freed). Total stays ≤10.7 GB.
- gain arithmetic: measured q80 dispatch 0.0377 ms for 6.97 MB = 182 GB/s; pure DRAM time at 273 GB/s is 6.97e6/273e9 = 0.0255 ms, gap ≈ 0.0122 ms/dispatch (DERIVED). 168 dense dispatches/cycle (idea 19 notes:17; T16 counts 165.2) → optimistic ceiling 168×0.0122 = **2.05 ms/cycle** (GUESS upper bound — pf2's 2-payload variant already measured 0% gain, notes:11-15, so most of this gap is NOT tail-wave). Cycle 168.2 → 166.2 → 2.055/0.1662 = **12.37 tok/s, +1.5%** (DERIVED).
- dead-list check: closest is idea 19's pf2 variant (0% gain, KILL) and 70 reference-mining idea 1 (same technique, GUESS, never measured — `LOG.md:281-282`). Not a re-proposal of a killed idea: the one-wave cap was never measured; pf2 null is a caution, not a kill of launch geometry. Changed condition: none claimed.
- cheapest offline test: existing `build/engine-tests/gguf-projection-benchmark <metallib> q80 2560 2560 none 150` (idea 19 notes:6-8), A/B with/without threadgroup cap, cold-autotuned with an L2-thrash buffer; require >5% per-dispatch delta and bitwise output equality. No model load.
- confidence: low-med — mechanism addresses a measured per-dispatch gap, but pf2's null shows that gap is probably launch overhead a cap cannot remove.

### IDEA skip padded verify rows in dense kernels (variable-row EAGLE/Medusa-style verification)
- lens / stance: L25 / literature — the GPU-kernel instance of dynamic-shape/variable-token verification used by EAGLE, Medusa and vLLM speculative schedulers (2023-2025); here it is `gguf_linear.metal` passing the active verify-row count instead of padding to 8.
- mechanism: `gguf_linear.metal` documents that padded rows are computed and discarded; pass the active verify-row count to the decode kernel and skip those rows' ALU. Real `auto` histogram (1→513, 2→795, … 8→58, mean 2.32, 96.88% <8) is already verified on 1,859 committed cycles (`70-sixteen-at-10gb/ideas/SHORTLIST.md:55-66`).
- exact because: kept rows are independent and summation order is unchanged; this adds no row and removes no live row — no change to acceptance or sampling (`SHORTLIST.md:66`).
- memory delta: 0 MB. Total stays ≤10.7 GB.
- gain arithmetic: rows_skipped/32 = 17.7% = 2.66 ms of a 15 ms dense budget (MEASURED/derived in `SHORTLIST.md:60-62`). Cycle 168.2 → 165.5 → 2.055/0.1655 = **12.42 tok/s, +1.9%** (DERIVED, and an ALU upper bound — dense tiles have fixed weight-bound cost, so wall-clock may be ~0).
- dead-list check: not killed — CONDITIONAL in `SHORTLIST.md:55-66`, awaiting DRAM-cold GPU A/B. Closest kill is T16 dense fusion 0.041 ms/cycle (`70 implementation_notes.md:56-57`); different mechanism (row skipping, not dispatch fusion). No re-proposal of a dead idea.
- cheapest offline test: DRAM-cold GPU A/B of `gguf_linear.metal` at verifyRows 1..8 with L2-thrash between samples, using the saved row histogram; kill if wall time is flat across 1..8 (fixed tile cost). No model load.
- confidence: med-low — exactness and relevance are already verified; only the wall-clock win is unproven and likely small.
