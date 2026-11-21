# L25 — GPU kernel ms per cycle (stance: physicist)

## Bound before ideas

Base: 12.19 tok/s, τ = 2.055 tok/cycle, 168.2 ms/cycle at 10.7 GB (FACTS.md:12,15).
Target: 41.0 ms/token (FACTS.md:32). This lens can only touch the fixed GPU/host term G.

1. **Absolute bound.** The calibrated frame has G = 32.73 ms/cycle fixed GPU+host, with no overlap
   today (FACTS.md:131-134). Even setting G = 0 — every kernel and every host step free — gives
   **14.7 tok/s** (FACTS.md:138; my ratio check: 2.055·1000/(168.2−32.73) = 15.2 tok/s, DERIVED).
   So the entire GPU-kernel family can add at most **+20–24%**, not the +100% required. L25 alone
   cannot reach 24.4 tok/s; 24.4 needs G ≈ 0 *and* the SSD levers (FACTS.md:139-145).
2. **Independent roofline bound (DERIVED).** @15 GB the whole GPU budget is 41.03 ms/cycle
   (MoE 16.68, dense GGUF 15.22, repack 2.59, hc 1.55, GDN 1.11, attention 1.01, router 0.92,
   float proj 0.86; FACTS.md:42-47). Per cycle that GPU must stream ≈3.62 GB resident dense
   weights (FACTS.md:55) + 0.523 GB drafter (FACTS.md:56) + 409 routes/token × τ₁₅ 1.88 ×
   ≈2.08 MB/expert (FACTS.md:15,70) ≈ 1.60 GB arena ≈ **5.74 GB/cycle**. At the M4 Pro's
   273 GB/s peak (AGENTS.md:268) the floor is **21.0 ms/cycle**, i.e. ≤20 ms saved → 13.9 tok/s.
   Both bounds agree: L25's ceiling is ~14–15 tok/s. (Assumption flagged: every dense weight is
   read once per cycle; the 15 GB kernel ledger is being applied to a 10.7 GB cycle — no 10.7 GB
   op-timer ledger exists, FACTS.md:48.)
3. **Realisable part is far below the bound.** The shipped kernels are already near their own
   shape limits: MoE routes are grouped by expert so each tile streams its weights once
   (`runtime/metal/kernels/shared/moe.metal:6`). R19 killed the dense-bandwidth rewrite — isolated
   q80 runs at 182–240 GB/s, so the "118 GB/s" was profiler contention (README.md:22,
   `w0-F8a-a.md:25`); dispatch fusion yielded 0.041 ms/cycle vs a 3 ms gate (70 T16,
   `w0-F8c-a.md:94`); and cutting GPU time 20% while SSD-bound bought only ~7 ms wall
   (`w0-F8a-a.md:81`). Any L25 gain must therefore be a small, stackable remainder, never the 2x.

## Idea records

### IDEA Skip inactive verify rows inside dense GGUF tiles
- lens / stance: L25 / physicist (take the ALU headroom that survives the bandwidth kill).
- mechanism: `runtime/metal/kernels/shared/gguf_linear.metal:142` states padding rows of a 32-row
  tile (`runtime/ops/LinearGguf.cpp:345`) are computed and discarded. Pass the active-row count
  (cap 4 at 10.7 GB, FACTS.md:75) into the dense dispatch and skip whole row-spans that cannot be
  committed; keep the same weight streaming and the same per-row accumulation order.
- exact because: dense rows are independent (W·x per row); dropping a row that is never read
  changes no kept value and no summation order. Correctness proxy already tested bit-identically
  for the analogous 4-row cap in the sampler (70 SHORTLIST `ideas/SHORTLIST.md:70-81`).
- memory delta: 0 MB (tile scratch unchanged; if anything slightly fewer live rows).
- gain arithmetic: measured upper bound at 15 GB is 17.7% of dense ALU = 2.66 ms of 15.22 ms
  (70 `SHORTLIST.md:55-66`; FACTS.md:43). At 10.7 GB the cap-4 rule makes ≥half the 8 lanes
  padding, so 2.66 ms is conservative (DERIVED, not measured at 10.7 GB). 2.055·1000/(168.2−2.66)
  = **12.41 tok/s, +1.8%** (DERIVED). If tile cost is fixed by weight streaming, gain = 0 — the
  source itself says these are "full tiles at fixed cost" (SHORTLIST.md:60).
- dead-list check: closest kill is R19 dense-kernel-bandwidth (README.md:22) — dead on achieved
  GB/s, not on per-tile ALU rows; and 70 T16 fusion (`w0-F8c-a.md:94`) — dead on dispatch count.
  Changed condition: this targets work *inside* one dispatch, which neither test measured.
  Weaker kill still applies: GPU −20% → −7 ms wall (`w0-F8a-a.md:81`), so expect ≤2 ms and < spread.
- cheapest offline test: replay the 1,859 committed cycles in the spec-68 traces (histogram in
  SHORTLIST.md:58) under the 10.7 GB cap-4 rule and recompute active/total dense rows; statically
  check `gguf_linear.metal:142` and its consumer that no discarded row feeds a kept output. Kill
  if recomputed headroom <2 ms/cycle or if any kept row depends on a padding row.
- confidence: **low** — large upper bound (2.66 ms) but the weight-bound fixed-tile caveat and the
  measured 20%-GPU→7-ms-wall result make a real wall-clock win unlikely.

## No second idea survives

The other L25 candidates are dead on arithmetic or exactness, and I propose none:
- MoE tile-shape / kernel-family retuning is **not exact**: `runtime/metal/kernels/common/moe_expert_slab.h:13-22`
  documents that GGUF MoE results are *not batch-invariant* — a row's output depends on how many
  rows share its expert tile and on the tile family. Any change to grouping or family changes tokens.
- MoE per-arrival compute (L18) already killed: whole bucket is 16.7 ms and each extra host step
  costs ~3.5 ms/cycle (`w0-F8b-a.md:37`); direct-to-Metal reads killed by the repack layout
  (`w0-F8b-b.md:28`); ANE offload killed (`w0-F8a-a.md:24`).
- Dense q8_0/q6k rewrite, dispatch fusion, persistent command buffer, spin removal, shared expert
  in the wait window: all killed with ≤1.5 ms/cycle ceilings (FACTS.md:119-121; `w0-F8a-c.md:70,93`;
  `w0-F8a-a.md:78-81`).

**Physicist verdict:** L25 contributes at most +1.8% (one conditional, possibly-zero idea); its
information-theoretic ceiling is ~+20%, so it cannot be part of any 2x story beyond minor stacking.
