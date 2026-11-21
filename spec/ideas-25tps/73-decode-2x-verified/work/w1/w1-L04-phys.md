# w1-L04-phys — L04 lossless recoding ON SSD, stance = physicist

## Bound first (what L04 can give, from FACTS only)

FACTS §What 2x requires: 24.4 tok/s = 41.0 ms/token; wall/token = 14.76 + 0.142·MB
(FACTS.md:20,24,33); today 472.6 MB/token = 81.85 ms (FACTS.md:14). DERIVED arithmetic:

| whole-shard byte cut | MB/token | tok/s | note |
|---|---|---|---|
| 0% (today) | 472.6 | 12.21 | check: 14.76+0.142·472.6 = 81.9 ms |
| −3.9% (best measured zstd on expert bytes) | 454.2 | 12.62 | +3.3% |
| −10.6% (generous shard-weighted field-wise, below) | 422.7 | 13.37 | +9.5% |
| −21% (best single-format claim, applied to WHOLE shard) | 373.4 | 14.75 | +20.8% |
| −50% (physically impossible: 1.7 bpw on 3-bit weights) | 236.3 | **20.70** | still short of 24.4 |
| −60.9% (needed for 24.4) | 184.7 | 24.39 | requires 1.35 bpw lossless — impossible |

**Hard bound:** even halving *all* read bytes losslessly gives only ~20.7 tok/s. Reaching 24.4
by bytes alone needs a 61% cut; the perfect-SSD-overlap variant of FACTS (≤275 MB/token,
FACTS.md:34) still needs 41.8%. Expert bytes are already grid/entropy-coded at 2.25–4.5 bpw
(GGUF IQ3_S = 3.44 bpw on disk, DEVELOPMENT.md:1845; 9-bit grid indices + 4-bit group scale
bit-packed into 32-bit words, QuantFormat.h:32-34). A lossless code cannot store these weights
in 1.35–1.7 bpw. **L04 cannot be a path to 24.4.** Stacked on oracle replacement (Belady 254
MB/token → 19.7 tok/s, FACTS.md:37-38), a −21% cut still gives only 23.1 tok/s; it would need
−30% to cross 24.4, which no measurement supports.

**Does generic zstd's failure rule out field-wise coding?** No — logically. zstd looks for
byte-level repeats in a mixed scale/code stream; field-wise coding exploits per-field
statistics. On the same 8 MiB samples, splitting scale from code improved zstd's 1.79% → 3.23%
(IQ4_NL) and 8.45% → 10.42% (Q2_0), byte-identical round-trip
(splash-mtp-memory-lifetime/handover.md:27). But the gap zstd leaves is small because the
grid indices are already compact: whole-shard lossless ceiling is bounded by measurements at
~5–15%, and the information bound, not zstd's failure, is what kills the 2x claim.

## Realisable part (generous shard-weighted estimate)

Shard mix DERIVED from F5-c.md:38 (17.14/10.17/10.01/6.71/0.83/1.98 GiB): IQ4_NL 36.6%,
IQ3_XXS 21.7%, IQ2_S 21.4%, IQ3_S 14.3%, other 8%. Applying the *best* measured field-wise
ratio per format (IQ4_NL 10.42% MEASURED, IQ3_S 21% UNVERIFIED demux, others an unmeasured
generous 8%) gives ≈10.6% whole-shard (DERIVED) → 13.37 tok/s. This is the realistic ceiling,
and it is inside the noise of the target gap.

---

### IDEA Field-wise recoding of expert blobs on SSD (grid/sign/scale split + index entropy code)

- lens / stance: L04 / physicist (this is the bound-realising idea, not a path to 24.4).
- mechanism: offline shard builder writes each expert as separated fields — 4-bit group scales,
  9-bit grid indices, sign bits (QuantFormat.h:32-34) — with the grid-index stream arithmetic-coded
  against its measured frequency, instead of the current GGUF-packed bytes. The read path gains
  more experts per byte; the existing staging → GPU repack kernel rebuilds today's exact arena
  image (DEVELOPMENT.md:1845). Hit rate and slot count are unchanged — only bytes/read fall.
  Note: a 2× cut in *SSD* bytes does **not** grow the arena; that is L03, a different lens.
- exact because: the transform is a bit-exact inverse of the GGUF field values: identical grid
  indices, signs and scales → identical repacked arena bytes → identical matvec → identical logits.
  Split scale/code already demonstrated a byte-identical round-trip on real samples
  (handover.md:27). No quantisation or format change reaches the model.
- memory delta: 0 MB steady (on-disk layout only); a bounded decompression scratch lane is
  required in the read path and must be sized ≤ current 0.220 GB staging (FACTS.md:55) — otherwise
  this violates the 10.7 GB cap. Decompression CPU cost must overlap SSD wait or it erases the gain.
- gain arithmetic: MEASURED field-wise ratios 3.23% (IQ4_NL), 10.42% (Q2_0) on 8 MiB samples
  (handover.md:27); IQ3_S scale-demux −7..−21% on 14.1% of shard, byte-check still "running v17"
  (EXTREME_LOG.md:42-43; SHORTLIST.md:203); zstd whole-shard 1.79–3.9% (handover.md:27,
  47-cache-99-bound/spec.md:23). Shard-weighted generous ≈10.6% (DERIVED) → 472.6×0.894 =
  422.7 MB/token → 14.76 + 0.142×422.7 = 74.8 ms → **13.37 tok/s (+9.5%)**. Even the impossible
  −50% gives 20.70 tok/s (DERIVED); need −60.9% for 24.4 (FACTS.md:33).
- dead-list check: closest kill = "47 byte dedup / lossless compression of experts" KILL —
  0.0000% non-zero dups, 1.5–1.8% all-zero padding, zstd −19 3.9%, xz 3.5%, ~7.83 bits/byte
  (47-cache-99-bound/spec.md:22-23; F8b-a.md:18; F8b-c.md:15) — and "70 IQ3_S scale de-duplication"
  KILL — 2.56% whole shard, 4.10% with 16→12 B repack (bit-infeasible, true ceiling ~13.5 B/group),
  and **0% on the SSD read path** because GGUF already stores one scale nibble/group
  (70/ideas/SHORTLIST.md:198-204). Changed condition since the kill: none that lifts scale. Field-wise
  coding is a *subset* of the killed mechanism (split scale/code is already the best measured variant
  and it is still ≤10.42% on a single format). The only partially-open item — IQ3_S demux −7..−21% —
  is unverified (v17 check running), applies to 14.1% of the shard, and its sibling scale-dedup saw
  0% on the SSD path. So this is a bounded re-examination, **not** a revived route to 2x. Also killed:
  blob interning +30–60% requires an entropy ratio <0.75 that was never measured and is contradicted
  by ~7.83 bits/byte (~0.98); "lossless slot compression" PARTIAL (EXTREME_LOG.md:43; F8c-b.md:55-56).
- cheapest offline test: reuse the 8 MiB IQ4_NL/Q2_0 samples (handover.md:27) plus a 256 MB expert
  shard sample (47 spec.md:23); histogram the 9-bit grid indices and fit an arithmetic coder,
  measure achieved bits/byte and byte-identical round-trip; compute the shard-weighted ratio.
  Sabotage: flip one grid index or sign bit → decoded blob must differ (otherwise the test is blind).
  **KILL gate: <15% whole-shard byte cut** (well below the 30% needed even alongside Belady).
- confidence: **low** for contributing to 24.4, **high** for the bound. One line: the format is
  already entropy-coded; every measured lossless ratio is ≤10.4% while 61% is required, and a
  physically impossible 50% still lands at 20.7 tok/s.

## Conclusion for the coordinator
L04 gives at most ~+1 tok/s (+9.5%) on today's stack, and cannot close the 12.19 → 24.4 gap.
No new-hardware, quality or memory rule needs bending here — the binding constraint is
information theory, not a missing implementation. Do not schedule this as a 2x stage.
