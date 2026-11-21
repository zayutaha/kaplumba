# L29 — ANE for anything bit-exact — contrarian report

## Attack the frame first (the three questions)

**What must be true for ANE to contribute to 24.4?** Three things, all at once: (1) an op big enough to
move an 81.85 ms/token wall, (2) either bit-exact or verify-exempt, and (3) runnable on ANE in a
CoreML-supported format without growing the 10.7 GB footprint. The frame's own equation kills the
lens before any of that is examined.

**Which FACTS number makes it impossible?** The IO term, not the exactness numbers. From `model/frame.py:5-9`,
B = 472.6 × 2.055 = 971 MB/cycle and io = B(1−f)/R = 971×0.699/4.84 ≈ **140 ms/cycle**, versus
G = 32.73 ms/cycle — IO is **4.3× all fixed compute** (DERIVED from `frame.py:9,14`; MEASURED inputs).
`frame.py:15` defines the h=1 wall as `max(G, io)`, so with io ≫ G the compute-offload ceiling is
**14.65 tok/s** (`frame.py:37`, reproduced by running it; = FACTS.md:138's 14.7). Critically, that ceiling is
*independent of G*: I stressed G from 32.7 to 140 ms and the ceiling stays 14.65 until G itself exceeds io.
So the usual frame objection ("G is a fit to flags-OFF points, unmeasured at 10.7 GB — `FACTS.md:48,20-21`")
does not apply here at all. Even a perfect, free, bit-exact ANE that erased 100% of compute leaves
140 ms/cycle → 14.65 tok/s, only **+2.46 of the +12.21 needed (20%)**. The 2x gap is byte/SSD-bound;
`frame.py` reaches 37.7 tok/s with Belady + h=1 + 6.69 GB/s (bytes/SSD), and ANE contributes zero to any of those three levers.

**The angle everyone missed:** the lens title is a category error. In this pipeline there is no workload
that is simultaneously *big*, *bit-exact-required*, and *ANE-eligible*: every op ≥2.5 ms/cycle is either
weight-carrying (no exact ANE encoding, ~44% elements differ, ~5e-4 absolute error —
`58-prefill-800-exact/implementation_notes.md:75-79,178-184`) or p-producing (LM head / router: one ulp
flips argmax / the `u·q < p` test). The sole numerics-*exempt* op — the drafter proposal — is not
bit-exact by definition and is slower on ANE. Intersection = ∅. ANE is not "hard but low-value"; it is
the wrong lens by construction, and lens D (L25–L29) should be closed as a family.

---

### IDEA Lens empty: no bit-exact ANE workload big enough to matter — BOUND / NO-GO record
- lens / stance: L29 / contrarian. (Ceiling-and-kill record, not a positive proposal; zero positive ideas.)
- mechanism: No viable mechanism exists. (a) Q8_0/Q4_K/Q5_K/Q6_K and expert IQ2_S/IQ3_S/IQ4_XS/Q2_0 have
  no exact ANE weight format; blockwise int8 in the Q8_0 block-32 layout is *placed on the CPU*, not ANE
  (`58-prefill-800-exact/implementation_notes.md:75-79,97-101,178-184`; `70-sixteen-at-10gb/ideas/PREFILL_LOG.md:147`).
  (b) M4 Pro ANE has no IEEE-754 FP32 pipe (~17-bit fixed-point accumulator): 44% of elements differ ≥1 ulp
  with a ~5e-4 absolute floor, and the differing elements are reduction-order/rounding effects not fixable by
  any fp16 weight choice (`58…/implementation_notes.md:75-79,122-129`; `PREFILL_LOG.md:147-149`). (c) fp16
  expansion of the routed weights is 31.5 GB > 24 GiB RAM (`PREFILL_LOG.md:148`); integer-sum, hi-lo EFT and
  GPU-repair routes are each killed (integer sum ≠ sequential fp32, EFT needs 12.3 TB DRAM, repair = full GPU
  recompute — `PREFILL_LOG.md:150`). (d) Dense kernels are already 91–93% of tensor ceiling, so there is no
  headroom to hand off (`PREFILL_LOG.md:143`; `FACTS.md:119`).
- exact because: It is not exact — that is the disqualifier. Greedy tokens and the sampling distribution
  would change on any weight-carrying ANE op. Even the escape hatch fails: the target LM head and DraftSelector
  must stay on GPU (1.27 GB fp16 + 254 MB codebooks, no ANE top-k, no memory growth), so a split drafter needs
  two device syncs (`18-ane-drafter/feasibility.md:33-36`).
- memory delta: Positive, i.e. forbidden. ANE fp16 drafter copy = +197 MB over the resident 269 MB; int8 saves
  only 36 MB before CoreML's weights/JIT in root daemons (`aned`, `ANECompilerService`) add ≥50–100 MB
  (`18-ane-drafter/feasibility.md:216-224`). Steady 10.60 GB / peak 11.61 GB already leaves no headroom
  (`FACTS.md:17,50-62`; `spec.md:17-18,31`).
- gain arithmetic: Compute-offload ceiling = 14.65 tok/s (h=1, `frame.py:37`; FACTS:138) = +2.46 tok/s =
  20% of the required gain (DERIVED). Making ANE itself faster cannot move this: with h=1 the wall is
  `max(G,io) = io ≈ 140 ms/cycle`, independent of G (DERIVED from `frame.py:15`). To reach 24.4 the frame
  needs 174–392 MB/token depending on R/h/f (`frame.py` x-needed table; `FACTS.md:144`), i.e. a bytes cut;
  ANE changes bytes/token by 0. Realisable ANE gain = **0**.
- dead-list check: Same hardware, same formats, same rules — no changed condition. `18-ane-drafter/feasibility.md:24-26`
  HARD NO-GO (net −3…−8%); `50-prefill-gpu-20pct/implementation_notes.md:8` (ANE FFN split is W8A8
  requantization, forbidden); `58-prefill-800-exact/implementation_notes.md:178-184` T5 NO-GO;
  `PREFILL_LOG.md:145-150` "2x KILL"; `60-decode-speed-freebuff/ideas.md:151` (drafter split ≥9 ms);
  `README.md:27` (+6% guess, superseded by spec-18 feasibility); `FACTS.md:119` (dense bandwidth, 19).
- cheapest offline test: None needed — disqualifying evidence is on disk. To reconfirm without the model,
  re-run the spec-58 T5 exactness reporter (`evidence/t5/exactness.json`, `ane_placement_timing.log`,
  `gpu_ane_concurrency.log`): the ~44%-differ rows and the CPU-placed int8-blockwise rows are the live
  negative controls. Separately, run `python3 model/frame.py` and confirm h=1 = 14.65 for any G < io.
- confidence: high — four independent prior investigations (specs 18, 50, 58 T5, 70-K) on this exact M4 Pro,
  plus a frame ceiling that is mathematically independent of the one unmeasured number (G).

### IDEA ANE-drafter overlap — the only numerics-exempt angle, fails the changed-condition test — NO-GO record
- lens / stance: L29 / contrarian. This is the "angle everyone missed": the drafter is *verify-gated*, so it
  is exempt from bit-exactness (`18-ane-drafter/feasibility.md:232-240`) — the lens's "bit-exact" premise does
  not apply to it. It is still a NO-GO on speed/memory, not exactness.
- mechanism: Spec 18's original plan — run DFlash backbone on ANE while GPU does the verify tail, so the
  drafter leaves the critical path. Killed because drafting is 100% serial: `t+1` conditions on the target
  hidden state and anchor token from `t` (`feasibility.md:27-31`), so there is no concurrency to exploit.
  At draft batch M=8, ANE utilisation <10%: backbone ~4.5 ms vs 1.2–1.5 ms GPU (3–4× slower), plus ~1.0–1.5 ms
  of two device syncs → ≥9.0 ms total vs 5.5–7.0 ms today (`feasibility.md:31-36,182-188,203`). ANE throughput
  also drops 12–14% under GPU load (`58…/implementation_notes.md` gpu_ane_concurrency section).
- exact because: It *is* exact, and that is why the idea is worth stating: speculative sampling is
  distribution-exact for any proposal q provided acceptance uses that same q; `sampling.metal` already uses
  GPU-computed `draft_probs`, so no sampler change is needed and ANE numerical differences can only change τ,
  never the emitted tokens (`18-ane-drafter/feasibility.md:232-240`). It fails purely on being slower.
- memory delta: +197 MB (fp16) or, at best, int8 −36 MB before ≥50–100 MB of CoreML root-daemon/JIT overhead —
  i.e. no reduction, likely a rise, against the ≤10.7 GB cap (`18-ane-drafter/feasibility.md:216-224`).
- gain arithmetic: Removing the drafter entirely (impossible, but as a bound): 168.2 → 161.2 ms/cycle →
  12.75 tok/s (+0.56, +4.6%) (DERIVED from `FACTS.md:15,48`; τ/wall). ANE actually *adds* 2–3.5 ms/cycle:
  wall 170.2–171.7 ms → ~12.0 tok/s (−0.2 tok/s); spec 18's independent verdict is −3% to −8% tg/s
  (`18-ane-drafter/feasibility.md:24-25`). Far below the +12.21 needed, and negative.
- dead-list check: Closest dead idea is idea 18 itself (`README.md:27`, +6% estimate), killed by
  `18-ane-drafter/feasibility.md:24-26` on identical hardware/format/rules; `60-decode-speed-freebuff/ideas.md:151`
  concurs. No changed condition: no new ANE SPI, no format change, no drafter retraining allowed (`spec.md:19`),
  memory rule unchanged. Cannot be re-proposed.
- cheapest offline test: The spec-18 CoreML/ANE timing harness (`t5/ane_bench/main.swift`, no LLM loaded, same
  as spec 58) plus the recorded draft inputs; a GUESS-level latency of ≥6 ms for the backbone already fails
  the gate (`18-ane-drafter/plan.md`, T2: ANE latency ≤ GPU). Changing the outcome would require ANE ≤1.5 ms
  at M=8 *and* zero added device syncs — neither is plausible on this box.
- confidence: high — serial-dependency proof plus 3–4× measured-class latency gap, both from a prior
  investigation on this exact hardware.

## Conclusion
Zero positive ideas. ANE cannot do any bit-exact op in this pipeline, and the one numerics-exempt op is 3–4×
slower with extra syncs and memory. Independently, the frame's compute-offload ceiling (14.65 tok/s) is
G-independent and covers only 20% of the gap; the target is byte/SSD-bound (`FACTS.md:33,144`; `frame.py:37-40`).
Lens D (L25–L29) should be closed as a family; effort belongs in L01–L09 (bytes/hits) and L17–L24 (overlap).
