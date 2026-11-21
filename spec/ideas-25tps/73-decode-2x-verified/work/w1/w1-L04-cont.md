# w1-L04-cont — L04 (lossless recoding on SSD), stance = contrarian

## Verdict up front
**Zero ideas.** L04 cannot contribute to 24.4 by its own mechanism, and the *only* arithmetic in which it does
is built on an uncalibrated parameter. I explain why below, then give the one falsifiable kill test.

## 1. The FACTS number that makes it impossible
FACTS.md:33 — 24.4 tok/s needs **≤185 MB/token = ÷2.56 bytes/token**. The best *measured* lossless cut of
expert bytes is **3.9% zstd** (`47-cache-99-bound/spec.md:23`, `splash-memory-trim-r9/implementation_notes.md:2`)
and **10.42%** for the single best split-scale/code format on an 8 MiB IQ4_NL/Q2_0 sample
(`splash-mtp-memory-lifetime/handover.md:27`); whole-shard IQ3_S scale dedup is **2.56%, and 0% on the SSD
read path** (`70-sixteen-at-10gb/ideas/SHORTLIST.md:198-204`). DERIVED from FACTS.md:20,24
(`wall = 14.76 + 0.142·MB`):

| lossless byte cut | MB/token | tok/s |
|---|---|---|
| 0% (BASE) | 472.6 | 12.19 |
| −3.9% (measured zstd) | 454.2 | 12.62 |
| −10.6% (generous shard-weighted, L04-phys:39) | 422.5 | 13.38 |
| −50% (physically impossible at ≥3.4 bpw) | 236.3 | 20.70 |
| **−60.9% (needed)** | 184.7 | **24.39** |

Even a physically impossible halving of *all* read bytes stops at 20.7 tok/s. This is the same conclusion as
w1-L04-phys.md:15-17; I restate it only to anchor the frame attack below.

## 2. Attack the frame — three errors in how L04 is being priced

**Attack A — L04 fights the wrong term.** Bytes/token = misses/token × bytes/miss. At BASE misses/token =
409×0.480 = **196.5** (FACTS.md:14), while bytes/miss ≈ 2.405 MB (FACTS.md:70). Replacement already cuts the
*first* factor: Belady 74.2% hit → ~254 MB/token → 19.7 tok/s with **no recoding at all** (FACTS.md:36-38).
Recoding can only touch the second factor, and the second factor is already bit-packed at 3.44 bpw for IQ3_S
(`QuantFormat.h:157`: 110 native bytes / 256 weights; 9-bit grid indices + 4-bit group scale in 32-bit words,
`QuantFormat.h:32-34`) and ~7.83 bits/byte overall (`47-cache-99-bound/spec.md:23`). There is almost no
entropy left to reclaim. A lens that cannot change hit rate or τ is structurally barred from a 2x that needs
÷2.56.

**Attack B — the byte→tok/s slope was never tested on a pure byte cut.** The 0.142 ms/MB slope
(FACTS.md:24) is fitted from the *arena-size sweep*, which moves hit rate and bytes together. L04 is the
opposite intervention: bytes fall, hit rate and τ stay flat. The two measured nulls already show the model
over-predicts when those move independently — D23 +0.76 predicted vs +0.39 actual (FACTS.md:26), D30 hit
+5 pt with tok/s flat because its binary lacked READ_CACHE so f=0 (FACTS.md:25,135). There is **no measured
point** where bytes were cut by ~10% at constant hit rate; the gain arithmetic in L04-phys:64 and L04-inte:51
is an extrapolation of an untested linearity. On top of that, a decode must be paid on *every* read including
the f=0.301 page-cache hits (FACTS.md:133): a CPU pass costs ≥97 ms/cycle against only 14.9 ms/cycle saved
(L04-inte.md:20-24), and the GPU-fused alternative adds arithmetic decode to a one-thread-per-group kernel
whose repack is already 2.59 ms/cycle @15 GB (FACTS.md:44) — no measurement shows it is free. The mandatory
fixed-size padded blocks for random per-expert reads (gguf_repack.metal:237, 16 KiB alignment,
ExpertStore.cpp:303-305) further cap the ratio below the generous estimate.

**Attack C — L04's only route to 24.4 rests on an uncalibrated flag.** The one calculation where L04 clears
24.4 is L04-inte.md:108: with **h=1** (all 32.73 ms fixed time hidden), R=6.69, f=0.30, plus the −12.4%
unused-prefetch cut, L04's −10.6% takes 23.1 → **25.9 tok/s**. But FACTS.md:136 explicitly says
`h = share of G hidden under SSD reads, NOT calibrated`, and FACTS.md:148 says SSD busy % at 10.7 GB is
**NOT measured**. Strip h=1 and the same L04 gives 13.38 tok/s (§1). So L04 is not a 2x lever; it is a
marginal carry in a forecast whose decisive parameter has never been measured. With zstd's measured −3.9%
instead of the generous −10.6% it misses even there (24.1, L04-inte.md:109) — i.e. its contribution is
smaller than the uncertainty in h.

## 3. The angle everyone missed
**Recoding changes what the page cache caches, so f is not a constant you can multiply.** READ_CACHE routes
the *coded blob* through a cacheable F_RDAHEAD fd (ExpertStore.cpp:386-395; FACTS.md:87-88), and
f=0.301 is a **byte** fraction measured on native blobs. Smaller blobs mean the fixed 3.7–3.9 GB Cached Files
holds more experts, so f may rise — but f enters as **(1−f)**, so a higher f *shrinks L04's own byte-cut
payoff*: at f=0.301 the −10.6% cut saves 14.9 ms/cycle; at f=0.35 it saves ~13.8 ms/cycle (DERIVED from
FACTS.md:131-133). The integrator's "f feedback doubles L04's payoff" (L04-inte.md:82-84) is really the
*separate* f lever doing the work, not L04; L04 and its own feedback partially cancel. Conversely, if f is
locality-bound rather than capacity-bound it does not move at all, and this pair is void — the direction and
magnitude of Δf are unmeasured. R6 must treat f and the byte cut jointly, not add them.

Second-order point: the 12.4% unused prefetch (80.78 GB, FACTS.md:13) is what warms the page cache to
f=0.301. Any byte cut that includes prefetch bytes (L04 applied to the whole blob) must be checked against
f falling when that prefetch is removed — the two share the same (1−f) factor (L04-inte.md:97-103).

## 4. Why zero ideas
- Information bound (§1) kills a 61% cut; measured lossless ratios are ≤10.4% and the format is already
  ~7.83 bits/byte.
- Decode cost (Attack B) has no viable free path; GPU fusion is unproven and the padded-block constraint caps
  the ratio.
- The sole 24.4 path (Attack C) is an uncalibrated overlay on h=1, not a measured contribution.
- Dead-list check: closest kills are "byte dedup / lossless compression of experts" (0.0000% non-zero dups,
  zstd −19 3.9%, xz 3.5%, `47-cache-99-bound/spec.md:22-23`) and "IQ3_S scale dedup" (2.56% whole shard,
  **0% on the SSD read path**, `SHORTLIST.md:198-204`), plus generic zstd (FACTS.md:116,
  `README.md:28`). **No changed condition exists that lifts the byte ratio**; field-wise coding is a subset
  of the already-measured split-scale/code variant. Re-proposing it as a 2x lever would violate spec.md:38-39.

## 5. Cheapest kill test (offline, no model)
Reuse the 8 MiB IQ4_NL/Q2_0 samples (`handover.md:27`) and the 256 MB shard sample
(`47-cache-99-bound/spec.md:23`): build fixed-size padded per-group blocks, histogram the 9-bit grid indices,
fit an arithmetic coder, measure whole-shard bits/byte and require a byte-identical round-trip. Sabotage:
flip one grid index or sign bit; decoded blob must differ, else the round-trip check is blind. Feed the
measured ratio and two f values to `model/speed_model.py` / `frame.py` at h=0 and h=1,R=6.69.
**KILL gate: <15% whole-shard byte cut** (<30% needed even alongside Belady, FACTS.md:37) — and regardless of
ratio, mark L04 "cannot reach 24.4 alone" because of §1.

confidence: **high** that L04 is not a path to 24.4; **low** that it is worth a stage at all (bounded ≤+1.5
tok/s, contingent on unmeasured GPU-fusion cost and an uncalibrated h).
