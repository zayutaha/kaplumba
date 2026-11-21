# w1-L30-cont — L30 Co-activation layout, stance = contrarian

## Frame attack (the short version)

L30 asks whether physically grouping co-used experts can make "one read fetch several" and
thereby help reach 24.4 tok/s. The answer is **no, and not by a small margin**. Three independent
walls, any one of which is sufficient:

1. **Wrong unit.** 24.4 tok/s needs ≤185 MB/token (÷2.56 from today's 472.6) — `FACTS.md:33`.
   Co-location changes *where* a byte lives on disk, never *how many* expert bytes the model consumes.
   Merging two 2.4 MB reads into one 4.8 MB read transfers the same 4.8 MB. Byte count is untouched,
   so the primary requirement for 2x is untouched.
2. **No bandwidth headroom to buy.** The workload's read pattern is already the benchmarked ceiling:
   rand2m (2 MB *random* reads) hits 6.69 GB/s (`FACTS.md:86`) and shipped logical rate is 5.77 GB/s
   (`FACTS.md:16`). Random 2 MB reads are already as fast as this SSD goes, so turning random into
   sequential/grouped cannot raise throughput. The entire SSD-rate lever, taken to 100 %, is
   **15.3 tok/s** (`FACTS.md:140`), i.e. 63 % of target. This is the FACTS number that makes L30
   impossible: `FACTS.md:86` + `FACTS.md:33`.
3. **The big layout win is already banked and the merge mechanism is already measured dead.**
   Defrag/"fresh contiguous copy" is DONE(SHIPPED): 8.78→10.78 tok/s (+22.8 %), eff. read
   2.29→2.86 GB/s, byte-identical (`work/w0/w0-F8e-c.md:106`, `w0-F8c-a.md:91`). The literal
   "one read fetches several" implementation — `SPLASH_PACKED_MERGE` — was MEASURED at 1,588 MB/s,
   **0.73× SLOWER** than 3,270 MB/s contiguous, with 0/24,576 merge-eligible left since defrag
   (`work/w0/w0-F8c-c.md:66`). Sorted-by-offset batching: no gain (`w0-F8e-c.md:102`). QD>4 for
   ≥2 MB reads: no gain (`w0-F8e-c.md:100`). You cannot re-harvest a win that is shipped, and the
   specific mechanism L30 proposes was timed and lost.

The ancestor idea (08 hot-core-layout, `spec/ideas-25tps/08-hot-core-layout/spec.md:3-12`) proposed
exactly this: "effective read 1.65 GB/s vs 4.4 GB/s ceiling... one larger read fetches several."
That premise is STALE: the 1.65 figure was DERIVED, not measured, and the microbench gate was never
run (`work/w0/w0-F8a-b.md:13`, `w0-F8a-a.md:14`). Since then defrag shipped and the merged path was
measured slower. So L30's "changed condition" exists — but it changed *against* the idea.

## Offline evidence I generated (MEASURED, no model)

Streamed `spec/ideas-25tps/69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl`
(28,416 routes records = 592 cycles × 48 layers) with `python3` reading `tiles`, excluding the
shared-expert sentinel 512:

- Active experts per layer-cycle: mean **20.63** of 512 (p50 18, p90 35) — MEASURED.
- Consecutive-cycle Jaccard of the active set, same layer: mean **0.265**, median **0.242** —
  MEASURED. ~74 % of the co-activated set turns over within one cycle, so any *static* layout
  grouping goes stale before it is reused.
- Expert appearance is diffuse: top-10 experts = **4.1 %** of appearances vs **0.20 %** uniform —
  MEASURED. No stable "hot core" to colocate.
- Steelman — greedily pair all 512 experts into 256 disjoint adjacent pairs per layer using measured
  co-occurrence (a fully co-located layout): expected co-present adjacent pairs = **5.33** per
  layer-cycle, ≈51.7 % of active experts; with 52 % hit that removes **~2.56 of ~9.9 SSD reads
  per layer-cycle (≈25.8 % read-count cut)** — DERIVED from MEASURED trace + `FACTS.md:14`.
  **Bytes transferred are identical**, and request count is not the bottleneck (`w0-F8e-c.md:100`,
  `:102`), so the ≈26 % request cut converts to ≈0 tok/s.

## The angle everyone missed

There is one real signal here, but it is not a *layout* signal. Co-activation has a tiny measured
value as an **eviction/next-use hint**: +0.63/+0.85 hit-points in sim, kept only as a "minor"
(`work/w0/w0-F8a-a.md:100`), and its sim→live transfer already failed once
(`w0-F8b-a.md:31`). That belongs to L01/L21, not L30; and +0.6 pt cannot approach a ÷2.56 byte cut.
The "what if contiguous reads also warm the OS page cache for co-resident experts, raising f?"
variant is blocked twice: it would grow Cached Files, which A3 forbids (`spec.md:18,73`), and the
co-residents that are not needed add physical bytes. So no angle in this lens reaches 24.4.

---

### IDEA L30-S1 — fully co-located adjacent-expert layout + merged reads (the steelman, KILLED)

- lens / stance: L30 (disk layout & read path) / contrarian — best possible form, costed and killed.
- mechanism: Reorder the on-disk expert file per layer so the 256 highest-co-occurrence expert pairs
  are physically adjacent (from the saved `routes.jsonl`); add a loader flag that issues one larger
  `pread` when both members of an adjacent pair are demanded in the same layer-cycle, instead of two.
  Exactness is trivial (byte-identical weights, only reordered).
- exact because: only the physical address of each expert's bytes changes; the same expert bytes are
  read, repacked and combined in the same order. No routing, quantisation or sampling input changes.
- memory delta: 0 MB RAM (byte-identical file); Cached Files risk ↑ from any larger contiguous read,
  which A3 forbids (`spec.md:18,73`). Total unchanged only if page-cache residency is held flat.
- gain arithmetic: Byte/token stays 472.6 (`FACTS.md:14`) — requirement ≤185 (`FACTS.md:33`) unmet.
  Best case R→6.69 GB/s ceiling (`FACTS.md:86`) = **15.3 tok/s** (`FACTS.md:140`), DERIVED, and that
  upper bound assumes the whole SSD-rate lever with layout claiming all of it. Realistic delta ≈0
  or negative: merged path measured 0.73× slower (`w0-F8c-c.md:66`), sorted-by-offset null
  (`w0-F8e-c.md:102`), read-count −25.8 % offline but bytes unchanged (DERIVED above). Even
  stacking with the frame's other levers needs h=1+R6.69+f=0.45 to lower the bar only to 499
  MB/token (`FACTS.md:144-145`) — none of which are layout levers.
- dead-list check: closest is **08 hot-core-layout** (`w0-F8a-b.md:13`, PARTIAL/OPEN, premise 1.65
  GB/s DERIVED, microbench gate unrun). Changed condition since: defrag SHIPPED (+22.8 %,
  `w0-F8e-c.md:106`) and `SPLASH_PACKED_MERGE` MEASURED 0.73× slower with 0/24,576 merge-eligible
  left (`w0-F8c-c.md:66`). Both changes invalidate a re-proposal — in the kill direction.
- cheapest offline test: none worth running for the 2x question — the killer evidence is already on
  disk (merged path timing + rand2m ceiling). If the coordinator wants a formality, a replay
  microbench of 2.4 MB random vs 4.8 MB merged reads on the real expert shard, 5 runs each, must beat
  by ≥20 % to clear 08's gate (`08-hot-core-layout/spec.md:12`); prior timings predict it will not.
- confidence: high that it cannot reach 24.4 (bounded to ≤15.3 tok/s even at 100 % SSD lever);
  the only uncertainty is whether it is exactly 0 or slightly negative.

## Verdict

**Zero ideas from L30 survive as a path to 24.4 tok/s.** The lens's only measured prize (defrag) is
already shipped; its literal mechanism (merged/adjacent reads) was measured slower; its target unit
(bytes/token) is untouched; and the SSD rate it would improve is already at ceiling. Recommend the
coordinator spend no implementation budget here and redirect the co-activation *signal* to L01/L21,
where it is worth at most +0.6 hit-points (sim) and has one recorded sim→live failure.
