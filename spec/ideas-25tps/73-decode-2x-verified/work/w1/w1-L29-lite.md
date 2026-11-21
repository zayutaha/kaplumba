# L29 / literature — ANE for anything bit-exact

## Bottom line
**Zero actionable ideas.** No 2023–2026 paper or engine known to me (model knowledge, no web) provides a
bit-exact ANE compute path, and every literature route that *is* exact in principle (speculative sampling with an
ANE drafter) is killed on this box by latency, not exactness. More fundamentally, even a perfect ANE win can only
touch the fixed-time term: FACTS.md:131-138 gives 14.7 tok/s if *all* fixed GPU+host work is hidden, far below the
24.4 target. The ANE cannot touch the 472.6 MB/token of SSD reads that dominate the 81.85 ms/token
(FACTS.md:14,33). Lens closed, consistent with the archaeologist's L29 report (`w1-L29-arch.md:3-8`).

## Literature coverage — what was considered, and why none survives
(Claims about papers/engines are from model knowledge, no web. All box numbers are MEASURED on disk.)

| Paper / engine (2023–2026) | Method | Exact to shipped GPU chain? | New here? | Disposition |
|---|---|---|---|---|
| Apple Core ML / `AppleNeuralEngine.framework` (private SPI, `aned`, `ANECompilerService`); reverse-engineering work (h11ane / libANE / "sarge") | Fixed-function INT8/FP16 systolic inference; private SPI cuts dispatch to ~20–30 µs | **No** — no IEEE-754 FP32 pipe, tree/systolic accumulation. MEASURED here: ~17-bit fixed-point accumulator, 44% elements differ ≥1 ULP, ~5e-4 abs error (`PREFILL_LOG.md:147-149`; `58-prefill-800-exact/ane_exact_math.md:257-276`) | **No** — engine already has `runtime/ane/` on the private ANE interface (`reference/splash/DEVELOPMENT.md:2223`) | KILL: private SPI submits the same bitstream to the same silicon; arithmetic unchanged (`ane_exact_math.md:259-276`) |
| Splash's own ANE FFN split (`--ane on`, W8A8; `reference/splash/DEVELOPMENT.md:2784-2944`; `runtime/ops/AneFfn.cpp`) | Split dense prefill FFN by channel: GPU leading, ANE remainder | **No** — explicitly approximate, tolerates 10% rel-RMS / 2.5–2.8% int8 error (`w1-L29-arch.md:29-34`) | **No** — already in tree, flag ON by default but model/row/silicon gated off; MEASURED `ane_ffn_bytes=0`, `ane_ms=0` at BASE (`w1-L29-arch.md:36-41`) | KILL: prefill-only, dense-only, ≥512 rows; decode has 1–8 rows (FACTS.md:15). Touches 0 bytes/token, 0 ms/cycle |
| ExBLAS / ReproBLAS; Dekker/Veltkamp hi–lo splitting, TwoSum/TwoProd, Kahan/Neumaier compensated summation | Produce a *canonical exact/reproducible* dot product via superaccumulators or error-free transforms | **No, and worse than "no"** — these target a canonical exact result, not a bit-match to *this* GPU's sequential FP32 FMA chain (FACTS-equivalent: `ane_exact_math.md:89-114` counterexample). To match the GPU you must emulate per-k rounding; ANE cannot emit intermediate products (`ane_exact_math.md:143-151`) | **No** — already investigated as Route 2 (`ane_exact_math.md:141-181`); needs 128 GB/layer and 12.3 TB DRAM (`:158-174`) | KILL: capacity/bandwidth impossible, and result would differ from the GPU reference anyway |
| Speculative decoding (Leviathan et al. 2023; Chen et al. 2023; SpecInfer / Miao et al. 2023; tree drafts) | Any draft source is distribution-exact — acceptance uses target probs, so an ANE drafter would be exact | **Yes, in principle** (no output change; only τ changes) | **No** — ANE drafter is idea 18, HARD KILLED on latency: small-batch M=8 utilization <10%, 9.0 ms ANE+GPU split vs 5.5–7.0 ms GPU, net −3–8% (`18-ane-drafter/feasibility.md:32-36`; `F8a-a.md:24`; `F8b-a.md:32`) | KILL: literature proves exactness, not speed; hardware small-batch collapse + two device syncs remain |
| Mobile co-inference engines (PowerInfer-2 USENIX ATC 2024; MNN / TNN / ncnn; coremltools LLM conversion) | CPU/GPU/NPU operator-level cooperation; quantized INT8/FP16 LLM inference | **No** — lossy quantization, not bit-exact to a FP32 reference; phone NPU ≠ Apple ANE | **No** — not applicable to this exactness-mandated MoE decode | KILL: violates exactness rule; no new mechanism |
| Quantized-LLM inference (GPTQ, AWQ, SmoothQuant, LLM.int8(), EXL3 / IQ formats) | Lower precision for throughput | **No** — lossy | **No** — shipped model already IQ3_S; spec forbids format change (spec.md:28-29) | KILL: barred by exactness |

## Why this closes the lens (not just a "no idea today")
- The ANE is a fixed-function approximate inference accelerator. Bit-exact identity to the shipped GPU kernel is
  mathematically impossible on this silicon — no FP32 pipe, no exposed accumulator, non-IEEE tree reduction
  (`ane_exact_math.md:305-309`; `PREFILL_LOG.md:148-152`). This is a hardware property, not a tuning gap.
- Even the only literature-exact use (drafting) cannot be made fast: the drafter's work is already inside the GPU
  window and splitting it across ANE adds two device synchronizations (`w1-L24-lite.md:29-37`;
  `18-ane-drafter/feasibility.md:25-36`).
- There are **no ANE bytes to reclaim** for the memory ledger: BASE MEASURED `ane_ffn_bytes = 0`
  (`w1-L29-arch.md:36-38`), so no reshuffle lever exists either.

## Formal answer
Per LENSES.md §Output, **zero idea records** are submitted. Reason: L29 asks for bit-exact ANE compute; the on-disk
exact-math analysis proves no ANE route can be bit-exact (`ane_exact_math.md:36`; `PREFILL_LOG.md:147-152`), the one
literature-exact route (ANE drafter) is latency-killed (`18-ane-drafter/feasibility.md:32-36`), and the maximum
 conceivable ANE gain lies entirely in the fixed-time term whose complete removal still gives only 14.7 tok/s
(FACTS.md:137-138) — well short of 24.4. No changed condition since the kills: still M4 Pro, still exactness-
mandatory, still 24 GiB, still MoE decode.

Cheapest verification for the coordinator (no model load): re-read `ane_exact_math.md:286-295` (summary table,
all five routes "0.000 s") and `w1-L29-arch.md:67-75` (per-route kill list). No offline script needed — the kill is
source- and measurement-backed already.
