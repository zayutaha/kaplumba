# L29 — ANE for bit-exact work — physicist report

## Ceiling (derive before proposing)

The lever this lens could touch is **fixed compute/host time only**, never SSD bytes. From FACTS:
- BASE = 12.19 tok/s, τ = 2.055 tok/cycle, wall = 81.85 ms/token = 168.2 ms/cycle (`FACTS.md:14-15`, MEASURED-derived).
- Calibrated frame: wall_cycle = G + B·(1−f)/R, with **G = 32.73 ms/cycle** of fixed GPU+host work (`FACTS.md:131`, DERIVED by the coordinator). Today overlap o ≈ 0.
- Absolute compute-side ceiling: if **all** fixed work were free/hidden (h = 1), frame gives **14.7 tok/s** (`FACTS.md:138`).

So the most this entire lens family (L25–L29) can ever yield is:
- max gain = 14.7 − 12.19 = **+2.5 tok/s = +20.6%**, i.e. (14.7−12.19)/(24.4−12.19) = **20.6% of the required gain** — even at the physically impossible limit of zero fixed compute.
- Even h = 1 **plus** SSD at 6.69 GB/s **plus** removing all 12.4% wasted bytes reaches only 23.1 tok/s (`FACTS.md:142`), still short of 24.4. The target is byte/SSD-bound; a compute lens like ANE is structurally incapable of 2x.

ANE specifically can address only a strict subset of G (GPU kernels), cannot touch host time, and cannot be bit-exact (below). Realisable bound = **0**.

---

### IDEA ANE offload — hard NO-GO, ≤0 realisable gain (bound record, not a proposal)
- lens / stance: L29 / physicist. This is a ceiling-and-kill record: the lens is closed, so zero positive ideas are proposed.
- mechanism: No viable mechanism exists. (a) Every quant format carrying the model weights — GGUF Q8_0/Q4_K/Q5_K/Q6_K and the routed-expert IQ2_S/IQ3_S/IQ4_XS/Q2_0 — has **no exact ANE encoding**; int8 blockwise (incl. Q8_0 block-32 layout) is placed on CPU, not ANE (`58-prefill-800-exact/implementation_notes.md:100-108,179-180`). (b) The M4 Pro ANE has no IEEE-754 FP32 pipe (~17-bit fixed-point accumulator): ANE output differs from the GPU fp16-in/fp32-acc reference on ~44% of elements (≥1 ulp) with a ~5e-4 absolute-error floor (`58-prefill-800-exact/implementation_notes.md:77-79,122-129,179-180`; `70-sixteen-at-10gb/ideas/PREFILL_LOG.md:148-149`). (c) FP16 expansion of the weights is ~31.5 GB > 24 GiB RAM (`PREFILL_LOG.md:148-149`). (d) Dense kernels already run at 91–93% of tensor ceiling (`PREFILL_LOG.md:143`), so there is no headroom to hand off. The one numerics-unconstrained piece is the DFlash drafter (sampling is verify-gated, so any q preserves output distribution — `18-ane-drafter/feasibility.md:232`), but that is killed on speed, not exactness (see below).
- exact because: It is not exact — that is the disqualifier. Bit-exactness is impossible for every weight-carrying op: no exact ANE format and ~44% differing elements mean greedy tokens and the sampling distribution would change. Integer-sum / hi-lo-EFT / GPU-repair routes were each killed: integer sum ≠ sequential fp32, EFT needs ~12.3 TB DRAM, repair needs full GPU recompute (`PREFILL_LOG.md:150`). Drafter numerics are the sole exception (verify-gated), but ANE is slower there too.
- memory delta: Positive, i.e. forbidden. ANE fp16 copy +197 MB over the resident 269 MB; int8 does not save because Core ML weights are mapped into root daemons (`aned`, `ANECompilerService`) with ≥50–100 MB of JIT/buffers (`18-ane-drafter/feasibility.md:221-224`). Total must stay ≤10.7 GB; ANE breaks it.
- gain arithmetic: 
  - Ceiling for all compute: 14.7 tok/s (h=1, `FACTS.md:138`) = +2.5 tok/s = 20.6% of the needed gain (DERIVED). ANE can reach strictly less.
  - Drafter — the only exactness-free target — elimination ceiling: drafter 5.5–7.0 ms/cycle is a GUESS (`FACTS.md:48`); removing all 7.0 ms → wall 168.2→161.2 ms → τ/wall = 2.055/0.1612 = **12.75 tok/s (+0.56, +4.6%)** (DERIVED, optimistic). Real ANE is 3–4× slower than GPU at draft batch M=8 (4.5 ms vs 1.2 ms backbone; whole drafter ≥9.0 ms vs 5.5–7.0 GPU) plus two device syncs of 1.0–1.5 ms/cycle (`18-ane-drafter/feasibility.md:31-36,187-188,203`; `60-decode-speed-freebuff/ideas.md:151`) → net **−0.2 tok/s** (DERIVED) and ANE throughput itself drops 12–14% under GPU load (`58-prefill-800-exact/implementation_notes.md:gpu_ane_concurrency` section). Spec-18 verdict: net −3% to −8% tg/s (`18-ane-drafter/feasibility.md:26`).
- dead-list check: Directly and repeatedly killed on identical hardware/format/rules — nothing changed. `18-ane-drafter/feasibility.md:25-26` = HARD NO-GO (net slowdown); `50-prefill-gpu-20pct/implementation_notes.md:8` = ANE FFN split is W8A8 requantization, forbidden; `58-prefill-800-exact/implementation_notes.md:75-79,179-180` = T5 NO-GO; `70-sixteen-at-10gb/ideas/PREFILL_LOG.md:147-150` = "2x KILL"; `60-decode-speed-freebuff/ideas.md:151` = drafter split ≥9 ms; `README.md:27` lists the original "+6%" ANE-drafter guess, superseded by the feasibility kill; `README.md:22` + `FACTS.md:119` kill dense-kernel bandwidth (19). Closest apparent survivor (README:18/27, +6%) is invalidated by spec-18 feasibility with measured GUESS numbers. No changed condition exists to re-open it.
- cheapest offline test: None needed — the disqualifying evidence is already on disk. To reconfirm without the model: re-run the spec-58 T5 exactness reporter (`58-prefill-800-exact/.../t5/tools/*.py`, `evidence/t5/exactness.json`, `ane_placement_timing.log`, `gpu_ane_concurrency.log`) and check the ~44%-differ / CPU-placement rows; no GPU or model load. Sabotage check already recorded there: CPU-placed int8-blockwise rows are the live negative control.
- confidence: **high** — four independent prior investigations (specs 18, 50, 58 T5, 70-K) plus a hard analytical ceiling (14.7 tok/s) on the whole compute lens, all on this exact M4 Pro box and quant format.

## Conclusion
Zero positive ideas for L29. ANE cannot be used for anything bit-exact in this pipeline (no exact format, ~44% differing elements, ~5e-4 error floor), and the one numerics-exempt use (drafter) is 3–4× slower plus sync/memory penalties. Independently, even a *perfect* compute-offload lens tops out at 14.7 tok/s — 20.6% of the gap — so ANE can never be part of a 2x path. The target is SSD/byte-bound; effort belongs in L17–L24 (overlap) and L01–L09 (bytes/hits), not compute.
