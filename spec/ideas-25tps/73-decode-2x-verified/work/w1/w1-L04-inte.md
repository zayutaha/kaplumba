# w1-L04-inte — L04 (lossless recoding on SSD), stance = integrator

Scope: pairs that multiply, and what today's shipped stack blocks. L04 cuts **bytes/miss** only —
it does not touch hit rate, τ, q or the sampler (w1-L04-phys.md:44-59). The byte-per-miss ×
misses-per-token factorization with L02 is already written in w1-L02-inte.md:73-103; I do not repeat it.
All gain arithmetic below uses FACTS.md numbers only. Frame constants (FACTS.md:131-133): G=32.73 ms/cyc,
R=4.84 GB/s, f=0.301, τ=2.055, B=472.6×2.055=970.98 MB/cyc, wall=G+B(1−f)/R=172.9 ms (11.89 tok/s
frame vs 12.19 measured, within 3%).

## What today's shipped stack BLOCKS this lens (the integrator's real finding)

1. **The read path already unpacks bits in the GPU kernel — but only for fixed-offset native GGUF rows.**
   `moe_expert_load` calls `gguf_repack_group`, which reads row n at `staging + sources[..] + n*q.row_bytes`
   and unpacks the bit-string codes per 32-wide group (gguf_repack.metal:11-19,38-62,224-240). It assumes
   **fixed-size, byte-addressable rows**. The PACKED file 16-KiB-aligns every expert projection and maps a
   fixed offset per expert (ExpertStore.cpp:303-305,321-324). A variable-length entropy code breaks both
   assumptions → random per-expert reads die. So any L04 code must be **per-group fixed-size blocks with
   padding to the worst case**, which caps the ratio below the "generous 10.6%" of w1-L04-phys.md:39 and
   is a hard integration constraint, not an option.
2. **A CPU decompression pass would erase the gain.** SSD bytes/cycle at BASE = B(1−f) = 679 MB; ALL read
   bytes (page-cache hits included) = 971 MB. The whole SSD saving from a −10.6% cut is only
   140.2−125.3 = **14.9 ms/cyc** (DERIVED). A CPU decode of 971 MB/cyc at even 10 GB/s adds 97 ms/cyc →
   wall 270 ms → 7.6 tok/s (DERIVED). At a realistic arithmetic-decode 0.1–1 GB/s it is catastrophic.
   The decode is therefore only viable fused into the existing repack kernel (IDEA 1). Host staging is
   already 10.78 ms/cyc @15GB (FACTS.md:45) — it cannot absorb a new decode stage.
3. **The page-cache L2 caches the coded bytes, and Cached Files must not grow.** READ_CACHE=1 routes expert
   reads through an F_RDAHEAD cacheable fd (ExpertStore.cpp:386-395; WeightSource.cpp:118-125); f=0.301 of
   bytes are served free and Cached Files ≈3.7–3.9 GB (FACTS.md:17,87-88). Coding shrinks the on-disk blob,
   so a page-cache HIT now also carries coded bytes that need decode — fine if fused, fatal if a CPU pass.
   The user rule forbids raising Cached Files, so any f gain must come from *more experts per cached GB*,
   not from a bigger cache.
4. **Dead-list gravity.** The mechanism is a subset of killed "byte dedup / lossless compression" and
   "IQ3_S scale dedup" (FACTS.md:117; w1-L04-phys.md:66-77), both KILL with **no changed byte ratio**.
   Integration changes (1)-(3) do not lift the information bound (measured whole-shard ≤10.4%).

---

### IDEA 1 — Fuse the lossless decode into `moe_expert_load`, charge it to the 2.59 ms repack, not to a CPU pass
- lens / stance: L04 / integrator. Pair: L04 × L18 (per-arrival compute) × L25 (fixed GPU-kernel time).
- mechanism: The offline shard builder writes each expert as per-32-wide-group fixed-size coded blocks
  (split scale / 9-bit grid index / sign; pad to worst-case group size so `n*row_bytes` stays valid,
  gguf_repack.metal:237). Extend `gguf_repack_group` (gguf_repack.metal:38-62) to arithmetic/range-decode
  the grid-index stream **inside the existing one-thread-per-(row,32-group) loop**, producing the identical
  native block, then the existing pack-to-planes path runs unchanged. No new buffer, no staging pass.
  This is the only place the decode can be hidden behind work the engine already does.
- exact because: decode is a bit-exact inverse to the same grid indices/signs/scales → identical native
  block → identical repacked planes → identical matvec/logits/sampler. Split/code round-trip already shown
  byte-identical (handover.md:27); same-services-different-format guarantee holds. No q/p change.
- memory delta: 0 MB steady; padding is on-disk only. No extra staging beyond existing 0.220 GB
  (FACTS.md:55). Total ≤10.7 GB unchanged.
- gain arithmetic: The byte cut is what pays (generous −10.6% → B 868.1 MB/cyc → SSD 125.3 ms →
  wall 158.0 ms → **13.0 tok/s**, DERIVED; per-token relation in w1-L04-phys.md:39 gives 13.37). FUSION
  is the enabler, not extra gain: break-even is Δrepack < 14.9 ms/cyc (the SSD saving); today repack is
  2.59 ms/cyc @15GB (FACTS.md:44), so a fused decode has ~14.9 ms of headroom. A CPU pass (>97 ms/cyc)
  makes it net-negative. Paired with L25 kernel work, the target is to keep fused repack ≤ today+~few ms.
- dead-list check: closest kills = byte dedup/zstd (1.5–1.8% zero padding, zstd −19 3.9%) and IQ3_S scale
  dedup (2.56% whole shard, 0% on SSD path) — KILL, w1-L04-phys.md:66-77. Changed condition with numbers:
  a *new integration path* (GPU-fused decode in `moe_expert_load`, gguf_repack.metal:224-240) removes the
  CPU-decompression objection that shadowed earlier compression kills, and the calibrated frame prices the
  saved bytes at R (≈14.9 ms/cyc at BASE, more under overlap). The byte RATIO is unchanged and still
  ≤10.4% measured — so this survives only as a bounded stackable, never a 2x route on its own.
- cheapest offline test: (1) 8 MiB IQ4_NL/Q2_0 samples (handover.md:27) + 256 MB shard (47 spec.md:23):
  enforce fixed-size padded groups, measure ratio + byte-identical round-trip; sabotage flip one grid index
  → decode must differ. (2) Static/dry-run count of the added ALU per 32-group; KILL if estimated repack
  delta >14.9 ms/cyc. (3) Feed ratio to `model/speed_model.py` (FACTS.md:129) at h=0 and h=1,R=6.69.
  No model, no build.
- confidence: **med** that GPU fusion is the only viable integration; **low** that L04 alone reaches 24.4
  (needs a 61% byte cut, w1-L04-phys.md:15). The ratio is unmeasured at shard scale.

### IDEA 2 — Compressed-blob page-cache feedback: fewer bytes/expert raises f, multiplying the byte cut
- lens / stance: L04 / integrator. Pair: L04 × the shipped READ_CACHE page-cache L2 (f in the frame).
- mechanism: Cached Files ≈3.7–3.9 GB is a fixed byte budget holding ≈1.8k experts; distinct experts per
  cycle ≈2064 (FACTS.md:92) — capacity is plausibly the binding constraint on f. A −10.6% blob means the
  same cached-file budget holds ≈1/0.894=1.12× more experts, so a previously-evicted expert can survive to
  the next demand → f rises. No new data structure: the coded blob *is* what the F_RDAHEAD fd caches
  (ExpertStore.cpp:386-395). Decode-on-hit is already paid in the fused repack of IDEA 1, so the fast path
  is not penalised by a CPU stage. Must keep Cached Files ≤ today's (user rule).
- exact because: only which reads are served from cache changes; bytes decode to identical arena bytes
  (IDEA 1 exactness). Residency changes do not touch values, q/p, or the sampler.
- memory delta: 0 MB footprint (same Cached Files byte ceiling, more experts inside it); no growth allowed.
- gain arithmetic: GUESS f 0.301→0.35 (illustrative; capacity-bound assumption unproven). With B=868.1
  MB/cyc from L04: SSD = 868.1×0.65/4.84 = 116.6 ms → wall 149.3 → **13.76 tok/s** (DERIVED), vs 13.0
  at f=0.301. The f bump adds ~+0.75 tok/s on top of L04's ~+0.8 — roughly **doubles** L04's payoff via the
  (1−f) factor. If capacity is NOT the binding constraint (locality is), f stays 0.301 and this pair is void.
- dead-list check: closest relevant null = D30 (hit +5 pt → tok/s flat), but its custom binary lacked
  READ_CACHE so f=0 (FACTS.md:25,135) — it does not refute an f change on THIS stack. No direct kill of
  "recoding raises page-cache hit fraction"; it is simply unmeasured. Dead compression kills of IDEA 1
  apply to the byte cut, not to the f feedback.
- cheapest offline test: replay `69…/t3/oracle/routes.jsonl` (592 cycles×48 layers, `inverse`=slot,
  FACTS.md:101-102) and count distinct experts in a sliding window that would fit in 3.7 GB of coded blobs
  before vs after the −10.6% ratio; estimate f before/after. KILL if f does not move >0.01. Then feed both
  f values to `speed_model.py`. Sabotage: set new-blob size = old → f must return to 0.301. No model.
- confidence: **low** — the capacity-bound premise is a GUESS and Cached Files must not grow; the pair is
  real if f moves, but it is the least-supported link in L04's chain.

## Pair that does NOT multiply — flag for R6
**L04 × the −12.4% unused-prefetch byte cut can SUBTRACT, not multiply.** Unused prefetch (80.78 GB,
12.4% of reads, FACTS.md:13) is precisely the traffic that WARMS the page cache to f=0.301. Removing it
cuts B but can lower f, so the two byte cuts share the same (1−f) factor and are not independent. Frame
arithmetic: cutting B by 12.4% while f fell 0.301→0.25 gives SSD 970.98×0.876×0.75/4.84 = 131.9 ms,
vs 140.2 ms at BASE — only −8.3 ms, not the −17.4 ms naive multiplication predicts (DERIVED). R6 must
model the prefetch cut and f jointly, not add their tok/s. L04 × L09 byte dedup is a plain substitution
(dead, 0.0000% dups, w1-L04-phys.md:66-77): you cannot dedup the same byte twice.

## L04's role in the full stack — the marginal cut at the 24.4 threshold
At h=1, R=6.69, f=0.30 the byte threshold is **392 MB/token** vs BASE 472.6 (FACTS.md:144). So:
- unused-prefetch −12.4% alone → 414 MB/tok: **miss**.
- + L04 generous −10.6% → 370 MB/tok → crosses; tok/s ≈ 2055/(760.7×0.699/6.69)=**25.9** (DERIVED).
- + L04 measured-zstd −3.9% → 398 MB/tok → **24.1**, misses by ~0.3 (DERIVED).

So L04 is not a 2x lever, but it is the *marginal* byte cut that can carry the full (uncalibrated h=1)
stack over 24.4 — and only if h=1 is real, the unused-prefetch cut does not collapse f (above), and the
shard ratio is nearer 10% than 4%. Under h=0 (today's o≈0, FACTS.md:133) even the generous cut gives only
~13 tok/s.

## Integrator bottom line
L04's contribution is gated by a GPU-fusion integration (IDEA 1) and possibly amplified by page-cache f
feedback (IDEA 2); both must be proven offline. No new-hardware, quality or memory rule is bent. Treat L04
as a ≤+1.5 tok/s conditional stackable whose decisive value is at the full-overlap margin (math above),
not as an independent path — and model the prefetch-cut × f interaction jointly in R6.
