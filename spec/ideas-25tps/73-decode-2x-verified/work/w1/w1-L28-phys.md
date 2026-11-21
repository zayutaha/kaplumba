# L28 / physicist — CPU P-cores (SME/AMX/NEON) as a second compute engine for arriving experts

## Bound first (this is the contribution of the physicist stance)

All gain arithmetic below uses only FACTS.md numbers and the coordinator-calibrated frame
(`model/speed_model.py` / `frame.py`, FACTS.md:128-149). Where I extend a measurement to 10.7 GB I label it
GUESS; arithmetic on FACTS numbers is DERIVED.

**1. L28 is an `h`-only lever — it cannot touch the term that dominates wall time.**
`wall_cycle = G + B(1−f)/R` with G = 32.73 ms/cycle fixed GPU+host, B = 971 MB/cycle, f = 0.301,
R = 4.84 GB/s → read term 140.3 ms, wall 173.0 ms (model) vs measured 168.2 ms/cycle
(FACTS.md:14-15,131-134). The SSD term is **4.3× the entire fixed term**. Moving expert matvec from Metal
to CPU leaves B, f, R and τ unchanged; it only raises `h` (the share of G hidden under reads). So no L28
design can change bytes/token, hit %, or committed tokens/cycle — the three levers the spec says 2x needs.

**2. Absolute ceiling of the whole lens: 14.7 tok/s (+20.6%), not 24.4.**
`frame.py` at h = 1 (hide *all* fixed GPU+host work) → 14.7 tok/s (FACTS.md:137; recomputed
173.0 − 32.73 = 140.3 ms → 2055/140.3 = 14.65, DERIVED). L28 can never exceed h = 1, and in practice only
the GPU kernel slice of G is movable, so **14.7 is a hard upper bound on this lens alone**. Even the
three-lever stack `h=1 + R=6.69 GB/s + −12.4% wasted bytes` = 23.1 tok/s (FACTS.md:142) — still short of
24.4, and L28 supplies only one of those three levers.

**3. Realisable bound = the expert-related GPU bucket, ≈ 16.7–19.3 ms/cycle.**
Only MoE 16.68 ms + expert repack 2.59 ms are plausibly movable (15 GB ledger FACTS.md:43-45; no 10.7 GB
bucket exists, FACTS.md:48 — applying it is a GUESS). Dense GGUF 15.22 ms, hyper-conn/GDN/attention/router
≈5.85 ms and all host work must stay (bit-exactness + P16, below). Hiding that bucket:
- model base 173.0 ms: −16.68 → 156.3 ms → **13.15 tok/s**; −19.27 → 153.7 ms → **13.37 tok/s** (DERIVED)
- measured base 168.2 ms: −16.68 → 151.5 ms → **13.56 tok/s**; −19.27 → 148.9 ms → **13.80 tok/s** (DERIVED)

So the **whole prize is +8–13% (≈13.2–13.8 tok/s)**, and "make expert compute literally free" is already a
better bound than any CPU implementation can achieve. Even 100% of MoE compute deleted is 13.15–13.56.

**4. Physics of the overlap window is favourable but not decisive.** The demand-expert wait at BASE is
large (FACTS: §Cycle ledger 65.8 ms demand wait @15 GB; SSD term 140 ms/cycle @10.7 GB derived above), and
expert bytes land over that window (avg read 2.405 MB, FACTS.md:70). A single-expert matvec is ~3.3 M MAC
and ~2 MB, so 840 routed invocations/cycle (409/token × τ 2.055, FACTS.md:14-15) ≈ 1.7 GB of weight reads
→ ≥6 ms/cycle at 273 GB/s shared bandwidth (DERIVED from FACTS §Baseline byte arithmetic) — comfortably
less than the read window. *But* the shipped stack already fills that window with GPU
`SPLASH_EXPERT_EXECUTION=overlap` / `ResidentSplitOverlap` resident-expert compute
(splash-chat:26; ExpertStore.hpp:150, ExpertStore.cpp:4093-4117), so the CPU pool is a **third** engine
sharing the unified-memory bus and the P-cores already running 14 SSD readers at P-core QoS
(splash-chat:31, SsdReaders.cpp:523; D18/P17 kills). Overlap is physically possible; it is not free.

---

### IDEA 1 — CPU matvec of arriving MISS experts, inside the existing read window

- **lens / stance:** L28, physicist — bound-derived realisable part of the lens; the only L28 mechanism
  that can move the needle is hiding the MoE/repack bucket (§3), everything else is ≤1.5%.
- **mechanism:** On completion of a miss read (`ExpertStore::load` / `SsdReaders::Batch::end`), run a
  scalar/NEON dequant+matvec for that expert's quant format (IQ2_S/IQ3_XXS/IQ3_S/IQ4_XS gate+up, Q2_0/IQ4_NL
  down — FACTS.md:68-69) on a **low-QoS** pool; write the bf16 partial into a combine buffer keyed
  `(cycle, layer, row, rank)`. The decode graph drops those experts' tiles from the main MoE dispatch but
  still runs `moe_expert_load` so future arena hits survive. Fixed combine order = current tile order. Add
  **zero** new GPU events/host steps: each extra host step is ≈3.5 ms/cycle (70/LOG.md:15-17, cited by
  w1-L28-inte), which would erase most of the ≈16.7 ms prize. Shipped gate in spec 15 (never run):
  ≤0.5 ms/expert/token and ≥+8% tg/s (15/spec.md:11,14).
- **exact because:** no route, top-k, router weight or dequant-table change; bitwise identity requires the
  CPU routine to match Metal `matmul2d` fp32 accumulation order and bf16 store across all six quant formats.
  Precedent FOR: CPU P-core SME/NEON FP matmuls were 100% bitwise-identical over 17 M elements in spec 58
  T19/T21a (58-prefill-800-exact/ane_prefill.md:217-219). Precedent AGAINST: whole-layer CPU decode compute
  was built and rejected as "non-deterministic ... a race or a hazard, not rounding" (P16,
  70/SIXTY_LOG.md:401-408); the six-format quantized dequant path is a harder bitwise target than the dense
  FP kernel that already passed. **This is an unproven gate, not a property of "fixed order".**
- **memory delta:** ≈0 to −few MB. Reuse staging buffers (unified memory, no copy); a combine buffer of
  8 rows × 2560 × 2 B × 48 layers × 2 = ~4 MB (DERIVED from FACTS.md:66-67), carved from the 0.35–0.40 GB
  non-Metal residual (FACTS.md:60). If CPU consumes the raw staged format directly, the 2.59 ms repack
  kernel can also be dropped for those experts (no extra RAM). Total stays ≤10.7 GB.
- **gain arithmetic:** §2–3 above. Hard ceiling h=1 → 14.7 tok/s (+20.6%, FACTS.md:137). Realisable:
  hide MoE 16.68 ms + repack 2.59 ms → **13.2–13.8 tok/s (+8–13%)** (DERIVED, both bases shown in §3).
  Removing only the missing-expert half (hit 52%, FACTS.md:14) → ~12.5–12.9 tok/s. All of these are far
  below 24.4; L28 cannot be the 2x path even in its fantasy bound.
- **dead-list check:** closest is **R15 cpu-experts-on-arrival** — it is OPEN/PARTIAL, *not killed*: never
  built, the two required measurements (GPU MoE vs overhead; CPU per-expert matvec) are not on disk
  (README.md:19; F8a-a.md:21, F8a-b.md:20, F8a-c.md:19). So a re-proposal is permitted without an
  invalidation. But every sub-variant is killed and must be avoided: **P15** SME/AMX saturated at 2 threads
  (3.23 TFLOPS at 2/4/10 threads; E-cluster 0.13–0.16 TFLOPS; production already uses 2 sgemm workers,
  70/SIXTY_LOG.md:394-398); **P16** CPU whole layers 4× slower + non-deterministic (SIXTY_LOG.md:401-408);
  **P17** no CPU repack path, readers already P-core QoS (SIXTY_LOG.md:409-413); **D18** readers self-assign
  P-core QoS, fix already shipped (SIXTY_LOG.md:157-162); **R18** ANE accelerator −3–8% (F8a-a.md:24).
  Changed condition worth noting: at 10.7 GB the read window is larger than the old 15 GB regime's, giving
  more overlap headroom — but since R15 was never killed, the honest status is "gate still unrun", not
  "old kill invalidated".
- **cheapest offline test:** (a) the bound arithmetic in §2–3 (done here, no tool); (b) CPU single-expert
  IQ3_S dequant+matvec microbench on 2 P-cores over saved expert bytes (~2 MB each, no model load), gate
  ≤0.5 ms/expert/token (15/spec.md:11); (c) bit-identity unit test: CPU matvec + fixed-order combine on
  saved staged bytes vs Metal kernel output on the same bytes, repeated to catch the P16 race/hazard;
  (d) confirm the P-core pool is low-QoS so it does not slow the 8+6 readers (SsdReaders.cpp:523). None
  require loading the model.
- **confidence:** **low–med.** The gain is capped at +8–13% even if everything works (fantasy +20.6%), the
  exactness gate has never passed for quantized MoE, and the one CPU/GPU hybrid that was built showed a
  non-determinism hazard. Worth one cheap microbench, not a build programme.

---

### IDEA 2 — SME/AMX matrix units as the "second engine" — KILL, bound ≈ 0

- **lens / stance:** L28, physicist — the sub-variant the lens title names - must be bounded separately.
- **mechanism:** route expert dequant+matvec through Apple's SME (AMX) matrix coprocessor on the P-cores.
- **exact because:** irrelevant — it is dead on the throughput bound, before exactness is considered. (FP32
  SME was bitwise-exact in spec 58 T19/T21a, ane_prefill.md:217-219, so exactness alone would not kill it.)
- **memory delta:** 0.
- **gain arithmetic:** **0 tok/s.** Measured thread sweep 1/2/4/10 → 1.59/3.23/3.31/3.23 TFLOPS: SME
  throughput saturates at 2 threads, and production already uses 2 sgemm workers = both P-cluster SME
  units (70/SIXTY_LOG.md:394-398). E-cluster has no usable SME (0.13–0.16 TFLOPS). There is therefore
  **zero spare matrix-unit throughput** to add; hidden G = 0 → cycle unchanged 168.2 ms → 12.19 tok/s.
  Further CPU gain there is panel-memory-bound, not matrix-unit-bound (SIXTY_LOG.md:398). Any NEON-fp32
  variant is Idea 1, not this idea.
- **dead-list check:** exact duplicate of **P15 KILL** (70/SIXTY_LOG.md:394-398); also adjacent to
  P17 KILL (no CPU SME path in splash-exact, SIXTY_LOG.md:409-413). No changed condition.
- **cheapest offline test:** none — the kill microbench is already on disk. Re-running would only confirm.
- **confidence:** **high KILL.** Measured saturation, no spare units, MEASURED not GUESS.

## Bottom line for the coordinator
L28 can buy at most **+8–13% (≈13.2–13.8 tok/s)**, with an unbreakable **+20.6% (14.7 tok/s) fantasy
ceiling**, against a 24.4 target. It does not move bytes/token, hit rate or τ — the levers 2x actually
needs. Spend one cheap CPU-matvec microbench on it (the never-run R15 gate); do not fund a build. The SME/AMX
sub-variant is already killed by measurement.
