# L02 Memory reshuffle — stance: integrator (w1-L02-inte)

## What today's shipped stack does that BLOCKS this lens

L02's only output is "more arena slots → higher hit → fewer SSD bytes." Four shipped facts neuter that
chain before any pair is considered:

1. **The page-cache L2 makes the cache-size curve a poor proxy for speed.** `READ_CACHE=1` routes expert
   reads through a cacheable fd; Cached Files ≈3.7–3.9 GB now serve f=0.301 of bytes for free
   (FACTS.md:17,87-88,131). The flags-on marginal cost is 0.142 ms/MB, not 0.2068 (FACTS.md:19-24).
   Proof of the discount: D30 bought +5 pt hit / −10% reads and got **tok/s 9.095 vs 9.055 (flat, paired
   −0.11 inside spread 0.80)** (`w0-F8d-a.md:34`, 72N:121-128). L02's entire gain channel is exactly the
   one D30 showed does not pay here.
2. **The largest movable block is the τ engine, not a free donor.** Drafter = 0.523 GB
   (FACTS.md:56); τ=2.055 comes from DFlash (FACTS.md:15,73-76). Donating it drops τ toward ~1 and is
   far net-negative (L02 phys, w1-L02-phys.md:19-22). Its only "shrink" is codebook int8 −0.125 GB — a
   forbidden quantisation change with unproven sampled exactness (FACTS.md:56-62, 48 notes:8).
3. **Every remaining donor is forbidden, feature-loss, or already killed.** State-staging 0.119 GB is
   user-parked feature loss (48 notes:11,14,58; FACTS.md:62 calls it "feature loss"; exactness of GDN
   snapshot recompute unproven). D04/D05/D06 reclaimed ~0 bytes (`w0-F8d-a.md:8-10`); D22/D23 need the
   forbidden +4 GB (`w0-F8d-a.md:26-27`); D26 = reverted 15 GB config (`w0-F8d-a.md:30`). L06 confirms
   slots are already variable-size per format, so there is no padding to recover
   (w1-L06-phys.md:11-23; ≤1.1 MB alignment waste, 0 gain from byte-constrained realloc, :43-58).
4. **The arena sits on the flat part of the curve, just above the cliff.** 2362 slots vs ~2064 needed
   per cycle (69 `implementation_notes.md:143-145`); local slope only 0.0107 pp hit/slot (L02 phys:13-15,
   from 69 notes:127-134). A donated 56–116 slots buys 0.6–1.2 pp hit = +0.07…+0.27 tok/s.

**Consequence:** L02 has no clean donor and ≤+0.27 tok/s at h=0. It is not a 2x lever (absolute capacity
bound ≈14.5 tok/s, w1-L02-phys.md:19-22). Its only honest role is a small *stackable byte-cut* whose
value is set by other lenses. The two pairs below are the ones that genuinely multiply (change the
exchange rate of that byte cut); I also flag the pair that does NOT.

---

### IDEA 1 — Overlap-gated arena donation (L02 × C-lens overlap h,R)
- lens / stance: L02 memory reshuffle / integrator. Pair: the byte cut from extra slots × the frame
  levers (hide fixed work h, raise SSD rate R) that set the price of every byte.
- mechanism: If the user un-parks the state-staging donation, add its 0.119 GB (≈56 slots, 2362→~2419)
  to the shared arena via the existing dynamic-slot path (48 notes:21-22; FACTS.md:53-62). **Do not
  fund it standalone:** schedule it behind the C-lens work so the saved bytes are charged at R=6.69
  with G=32.73 ms hidden (FACTS.md:131-132,139-142). No new structure: reuse `ExpertStore` slot counts
  and `SPLASH_EXPERT_SLOTS_*`; codebook and staging lanes untouched.
- exact because: only which experts are resident changes; gate/up/down bytes, the matvec, logits and the
  sampler are untouched, so greedy tokens and the sampling distribution are identical. The state tier
  is a cache, not state — KEEP_LANE resume and 16K KV stay resident (48 notes:11). CAVEAT carried from
  L02 phys:42 and 48 notes:58 — bit-exact recompute of evicted GDN snapshots and lane-eviction exactness
  are unproven, and the user twice declined the feature loss. Exactness is a gate, not established.
- memory delta: −119 MB state staging, +119 MB arena (~56 slots); phys_footprint neutral or ~−40 MB
  (live 15 GB: 14.36→14.32 steady, 48 notes:51). No Cached Files / wired growth.
- gain arithmetic: DERIVED. At h=0: +56 slots ×0.0107 pp = +0.60 pp hit (52.0→52.6%), MB/token
  472.1→465.3, wall −0.97 ms → **12.22→12.36 tok/s (+0.14)**; flags-off slope gives only +0.07
  (L02 phys:45-50). At h=1,R=6.69: ΔMB/token −12.1 ⇒ ΔB/cycle = −12.1×2.055 = −24.9 MB ⇒ ΔX =
  −24.9×0.699/6.69 = −2.60 ms ⇒ cycle 101.5→98.9 ms ⇒ **20.25→20.78 tok/s (+0.53)**. Overlap
  roughly **doubles** the gain (the pair multiplies: overlap sets the byte exchange rate). The full
  +0.244 GB (incl. forbidden codebook) gives +0.27 at h=0 / ~+0.5 at h=1,R=6.69. Even the full stack
  h=1+6.69 with −12.4% bytes is only 23.1 tok/s (FACTS.md:142) — **nowhere near 24.4.**
- dead-list check: closest kills are spec-48 arm C (donate 118 MB +58 slots, +5.1% tg/s at 15 GB,
  **parked by user as feature loss**, 48 notes:51-58), D04/D05/D06 (0 bytes reclaimed, F8d-a.md:8-10),
  D22/D23 (gain only at forbidden +4 GB, F8d-a.md:26-27), D26 (=reverted 15 GB config, F8d-a.md:30).
  Changed condition: the C-lens overlap levers (h, R=6.69, f) are NEW and were absent at every kill —
  they double the value of the saved bytes. But they do **not** change the donor's exactness/parked
  status or clear the +3% bar, so the idea survives only as a conditional stackable, never as a 2x path.
- cheapest offline test: (1) replay `69…/t3/oracle/routes.jsonl` at 2362 and 2418 slots with the
  `(block,expert)` LRU of `bench/analyze_routes.py` (69 notes:123-134) — kill if 2362→2418 < +0.3 pt.
  (2) Static source check in `wt-59-t4i`: prove every path reading a lost GDN snapshot recomputes from a
  retained prefix with the same kernel; any SSD-state read that can miss → kill on exactness. (3) Feed
  the measured ΔMB/token to `model/speed_model.py` (FACTS.md:129) at h=0 and h=1,R=6.69; sabotage: force
  f=1 → gain must go to 0. No model load, no build.
- confidence: **low** — physically realisable and footprint-neutral, but the bytes are two orders of
  magnitude short of 185 MB/token, the only donor is a user-parked feature loss, and overlap at best
  doubles a +0.14 tok/s effect.

### IDEA 2 — Co-plan misses/token × bytes-per-miss (L02 × L04 bytes-per-miss recoding)
- lens / stance: L02 memory reshuffle / integrator. Pair: the **product** bytes/token = (misses/token) ×
  (bytes/miss). L02 cuts the first factor (more slots → higher hit); L04 cuts the second (lossless
  field-wise recoding on SSD, w1-L04-phys.md:34-40). They are the only two byte levers that multiply at
  the equation level, so R6 must model them jointly, not add their tok/s.
- mechanism: Run L04's field-wise recoding (split scale/grid/sign, entropy-code grid indices; bit-exact
  inverse in the staging→arena repack, w1-L04-phys.md:44-59) **and**, in the same forecast, add the
  L02 slots donated by IDEA 1. The read path wins twice on the same bytes; no data structure is shared,
  which is exactly why the factors are independent and the gains compose by multiplication of ratios.
- exact because: L02 changes residency only; L04 is a bit-exact inverse to identical arena bytes
  (w1-L04-phys.md:53-56, split/code round-trip already demonstrated). Neither touches gate/up/down
  values, the matvec, or q/p in the sampler → greedy tokens and sampling distribution unchanged.
- memory delta: L02 as IDEA 1 (−119/+119 MB, footprint neutral); L04 = 0 MB steady (on-disk layout
  only), provided the decompression scratch fits the existing 0.220 GB staging lane (w1-L04-phys.md:57-59).
- gain arithmetic: DERIVED from FACTS. misses/token = 409×0.48 = 196.3, bytes/miss = 2.405 →
  472.6 MB/token (FACTS.md:14-15,70). L02(+116 slots): misses×0.974; L04(best measured whole-shard
  −10.6%, w1-L04-phys.md:39): bytes/miss×0.894. Product 472.6×0.974×0.894 = **411.6 MB/token**
  → 14.76+0.142×411.6 = **73.2 ms → 13.66 tok/s**. Cross term is only +0.28 pp (0.974×0.894 = 0.8708
  vs 1−0.026−0.106 = 0.868): the multiplication is real but weak at these magnitudes. L02 alone 12.49,
  L04 alone 13.37. Under the full overlap stack (h=1,R=6.69) the same −12.9% bytes is ≈23.3 tok/s
  (cf. FACTS.md:142's 23.1 at −12.4%) — **still short of 24.4.**
- dead-list check: L02 donors killed as in IDEA 1. L04's closest kill = "47 byte dedup / lossless
  compression of experts" (0.0000% dups, zstd −19 3.9%) and "70 IQ3_S scale dedup" (2.56% whole shard,
  **0% on the SSD read path**), both KILL with **no changed condition** (w1-L04-phys.md:66-77,
  README.md:28). So the pair is a modelling instruction for R6, not a newly revived 2x route.
- cheapest offline test: replay `routes.jsonl` for the hit factor (as IDEA 1); histogram the 9-bit grid
  indices on an 8 MiB shard sample (handover.md:27) for the bytes/miss factor; multiply the two ratios
  and feed to `model/speed_model.py`. Sabotage: hold L04 ratio at 1.0 → output must equal L02-only.
- confidence: **low** for reaching 24.4 (needs −60.9% whole-shard bytes, w1-L04-phys.md:15), **med** that
  the factorization is the correct way to compose L02 with byte-per-miss work in the stack forecast.

## Pair that does NOT multiply — flag for R6
**L01 (better replacement) × L02 (more slots) is a substitution, not a multiplication.** The cache curve
flattens as hit rises: LRU 2362→3000 gains 6.8 pp (0.0107 pp/slot) but Belady 2362→3000 gains only 5.6 pp
(0.0088 pp/slot); and the Belady-minus-LRU gap shrinks 21.1 pp @2362 → 20.0 @3000 → 15.0 @4000
(69 notes:127-134). Adding slots to a poorly-replacing cache helps more, while better replacement
lowers the value of extra slots — each erodes the other's payoff. L03 (lossless in-RAM compaction) and
L06 (packing) are substitutes for the same reason: they also only grow effective capacity on the same
concave curve, and L03 adds a decode tax charged on 2.1× more accesses than the misses it saves
(w1-L03-phys.md:57-74), while L06 found 0 realisable gain (w1-L06-phys.md:43-58). Co-funding any of these
with L02 and adding their tok/s is wrong; the forecast must apply each to the shared hit curve once.

## Integrator bottom line
L02 is exhausted under the rules: no clean donor, ≤+0.27 tok/s standalone (~14.5 tok/s absolute capacity
bound), and the page-cache L2 discounts its one output. It only combines multiplicatively with levers
that change the *price* of a saved byte (overlap h,R — roughly doubles its value) or the *other factor*
of bytes/token (L04 bytes-per-miss), and even the full overlap stack with both byte cuts lands at
≈23.3 tok/s < 24.4. Zero L02 ideas are a path to 2x; treat it as a ≤0.5 tok/s stackable conditional in
R6, and only if the user un-parks the state-staging donation and the GDN exactness proof passes. Spend
the kill budget on the frame levers (h, R) and bytes-per-miss / tokens-per-byte lenses instead.
