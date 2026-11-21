# L03 — lossless compaction of experts IN RAM — stance: integrator (w1-L03-inte)

**Integrator verdict up front.** L03 has two gain channels and both are blocked by the shipped stack:
(1) the *slot* channel — the arena is 2362 fixed per-layout slots (FACTS.md:53) and variable-size slots
already exist and are worth ~0 (`work/w1/w1-L06-inte.md:3-8`), so shrinking a RAM copy yields **zero**
extra slots unless the compacted byte count is re-spendable in a non-pinned pool; (2) the *decode-tax*
channel — the exact inverse is paid on every arena load, and loads are ~2.1× misses
(`work/w1/w1-L03-phys.md:76-80`), so a CPU-side inverse is net-negative. The only pair that changes the
sign of (2) is to hide the inverse in the read window, and the only pair that changes (1) is the unpinned
pool re-spend of L06. Neither pair reaches 24.4: the byte cut that would do it (≥17%) is not measured on
these bytes (zstd 3.9%, `47-cache-99-bound/spec.md:22-23`; IQ3_S is only 14.1% of the shard,
`70-sixteen-at-10gb/ideas/SHORTLIST.md:203`). I offer two **component** ideas, both low confidence.

---

### IDEA 1 — Hide the lossless inverse in the SSD-wait window (L03 × L17/L18 × L04-fusion)

- lens / stance:
  L03 / integrator. Pair: L03's unavoidable inverse-decode tax × the C-lens overlap lever `h`
  (FACTS.md:136-140) × the GPU-fused decode already specified in `work/w1/w1-L04-inte.md:38-68`.

- mechanism:
  A lossless recoding of the arena-resident expert bytes needs an exact inverse on every load.
  Today that inverse would be additive to G (32.73 ms/cycle fixed GPU+host, FACTS.md:131) and is
  charged ~2.1× more often than the misses it saves (`w1-L03-phys.md:76-80`). Change the accounting:
  run the inverse as an arrival-gated GPU pass in the demand-read window (L18) or fuse it into
  `gguf_repack_group` (`gguf_repack.metal:38-62`) as in L04-inte IDEA 1, so it is hidden under reads
  rather than added to the matvec critical path. The *same* transform must be applied on disk (L04) —
  in-RAM-only compaction cannot cut bytes per miss. No new buffer: the fused decode produces the
  identical native block into the existing slot.

- exact because:
  The inverse is bit-exact to the recoding, so dequantized gate/up/down, router weights, verify rows,
  acceptance test and sampler are unchanged; greedy tokens and the sampled distribution are identical.
  Hiding the work changes only *when* the bytes are decoded, not their values or combine order.

- memory delta:
  0 MB footprint (same 4.969 GB arena, same 0.220 GB staging, FACTS.md:53,55). No Cached Files growth,
  no file-backed arena, no mlock. Total stays ≤10.7 GB.

- gain arithmetic:
  Fusion is an enabler, not a gain by itself; the gain is the byte cut `c`. At the calibrated
  overlap/ceiling point the frame gives 20.3 tok/s with no cut and 23.1 tok/s at c=12.4%
  (FACTS.md:140). Because the SSD term dominates G there, tok/s ≈ 20.3/(1−c). Reaching 24.4 needs
  c ≥ 1−20.3/24.4 = **16.8%** whole-shard bytes (DERIVED; matches FACTS.md:144: 392 vs 472.6
  MB/token = −17.0%). Best unverified candidate: IQ3_S scale-demux −7..−21% but IQ3_S is only 14.1%
  of the shard (`EXTREME_LOG.md:42-43`, `SHORTLIST.md:203`) → ≤2.96% whole-shard (DERIVED).
  Generic zstd gives 3.9% (`47/spec.md:22-23`), split scale/code ≤10.42% (`w0-F8e-a.md:37`).
  So the pair is necessary but **not sufficient** on measured bytes. GUESS component: if the inverse
  could be made free AND a 17% cut were verified, ≈24.4 tok/s; with 3% it is ≈20.9 tok/s (DERIVED).

- dead-list check:
  Closest kill is `w1-L03-phys.md:76-80` "decode tax charged on 2.1× more accesses than the misses
  it saves" (survives only as a component) and 47 "byte dedup / lossless compression" KILL
  (`47/spec.md:22-23`). Changed condition, with numbers: the tax is moved into a ~140 ms/cycle
  read window (FACTS.md:131) with only 2.59 ms/cycle of existing repack to absorb it (FACTS.md:44;
  L04-inte:60 gives 14.9 ms break-even). The byte *ratio* is unchanged and still below the gate —
  so this is a stackable enabler, never a 2x route on its own. Also note shipped overlap is ~0%
  (`w0-F8e-a.md:38`), so h=1 is an unproven prerequisite, not a fact.

- cheapest offline test:
  (1) On a read-only repacked-arena sample, count ALU per 32-wide group of the fused inverse and
  KILL if Δrepack > 14.9 ms/cycle (L04-inte:60). (2) Stream one expert shard (offline, no model),
  measure the *whole-shard* lossless ratio of the fused transform; KILL if <17%. (3) Feed the ratio
  to `model/speed_model.py` (FACTS.md:129) at h=0 and h=1/R=6.69; sabotage by setting the ratio to 0
  must return 20.3 tok/s. No model, no build.

- confidence:
  **low** — the pair fixes the tax accounting but every measured lossless ratio on these bytes is
  ≤10.4%, well under the 16.8% gate, and h=1 has never been achieved on this stack.

---

### IDEA 2 — Compact only the re-spendable (unpinned) pools (L03 × L06 structural)

- lens / stance:
  L03 / integrator. Pair: L03's per-expert byte shrink × L06's 1.84 GB *re-spendable* arena region
  (`work/w1/w1-L06-inte.md:17`), gated by `SPLASH_STREAM_ALL_BLOCKS=1` + slot table
  (`work/w1/w1-L06-inte.md:9-12`).

- mechanism:
  The arena has 7 format layouts; two are pinned at 512 slots each, holding ~2.45 GB that no
  capacity change can touch (`w1-L06-inte.md:4-9`). Variable-size slots already exist, so compacting
  an expert in RAM alone adds **no** slots — it only matters in the 1,838,284,800 B (37%) region
  that L06 unpins and re-spends. Apply the lossless recoding to those layouts' repack output, then
  re-derive `SPLASH_EXPERT_SLOTS_BY_LAYOUT` from the *compacted* per-slot byte counts so the freed
  bytes become resident experts in the hot pools. This is the only way L03's RAM bytes turn into
  hit rate without growing the arena.

- exact because:
  Compaction is a lossless field recoding decoded to identical native blocks; changing pool sizes
  changes residency only. Re-evicted experts are re-read from the same bits and repacked by the same
  kernel. No quantisation, no skipped experts, no change to q/p or the sampler.

- memory delta:
  0 MB. Arena stays 4,968,955,904 B / 2362 slots (`w1-L06-inte.md:15`); no staging, KV or Cached
  Files change. Total ≤10.7 GB.

- gain arithmetic:
  If c=10% applies to the 37% re-spendable region, the ~874 affected slots hold ~971 experts
  (+97 slots, +4.1%; DERIVED from `w1-L06-inte.md:17` and FACTS.md:53). Offline LRU curve
  2362→53.0% hit, 3000→59.8% (`w1-L03-phys.md:19-20`, from 69 notes:127-134) → ~53.9% hit.
  Reads/token = 409×(1−0.539)×2.405 = 453 MB/token vs 472.6 (FACTS.md:14,70) → B/cycle 931 MB
  → SSD term 0.931×0.699/4.84 = 134.5 ms → wall 167.2 ms/cycle → **≈12.3 tok/s**, +0.1
  (DERIVED via FACTS.md:131 frame). At c=21% (the unverified demux upper bound) the whole-shard cut
  is only ~3% (`SHORTLIST.md:203`) → ≈+0.3 tok/s. The slot channel cannot reach 24.4: it needs
  ~5765 slots / 59% compaction (`w1-L03-phys.md:19-21`), i.e. ~4× the re-spendable byte saving.
  The gain is also exposed to D30 (hit +5 pt → tok/s flat, FACTS.md:25,135).

- dead-list check:
  Closest kill: L06 "variable-size slots / padding worth ~0" (`w1-L06-inte.md:3-8`, L02-inte books
  L06=0) and 70 IQ3_S scale dedup KILL at 2.56% shard / 0% SSD (`w0-F8c-a.md:81`). Changed condition
  with numbers: the earlier L06 test varied *padding*; here compaction changes the *per-layout byte
  count* of the re-spendable pools, which has never been combined with the unpin flag. But the
  measured c (≤3.9% generic, ≤~3% whole-shard demux) is far below the 59% needed for a material hit
  change, and D30's binary lacked READ_CACHE so its null does not directly price this stack — both
  argue for booking **0**, not a gain.

- cheapest offline test:
  Stream `69…/t3/oracle/routes.jsonl` (FACTS.md:101-102), replay LRU with a byte-budget binary
  search over the 7 layouts, first with today's per-slot bytes then with bytes×0.9; KILL if slot
  count in the non-pinned pools rises <3% or hit <+0.5 pt. Sabotage: set c=0 and verify the two
  curves are identical. No model, no build.

- confidence:
  **low** — realizable c is ~0.03, vs ~0.59 required, so this pair is a structural note, not a
  speed lever.

---

## Blockers the shipped stack puts in L03's way (integrator summary)

```text
today:  experts.bin (GGUF, ~7.9 bits/B)
          -> preadv into 2362 fixed slots        <- compaction here yields 0 slots
          -> moe_expert_load repack (bit-transforms IQ3_S into tile order,
             w0-F8a-c.md:43)                     <- compaction must fuse here or raw bytes are wrong
          -> matvec inverse paid on EVERY load   <- tax on ~2.1x the misses it saves
only pair that pays:  disk cut c  ->  fewer SSD bytes B  ->  h=1 hides G  ->  20.3/(1-c)
                      gate: c >= 16.8% whole shard; measured c <= ~3-10%
```

**Rule note to coordinator (not resolved here):** `spec.md:16` forbids "any change to quantisation or
compression format". A lossless transcode keeps dequantized weights bit-identical but *does* change
the storage format; if the coordinator reads the rule strictly, both ideas are a rule-bend requiring
user approval (R7). It is moot at the measured ratios: neither idea clears 24.4.
