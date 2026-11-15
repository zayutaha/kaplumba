# 47 — Can the expert cache reach 99% hits on current memory? (investigation, 2026-11-15)

User goal: >=99% of routed expert uses served from memory, current memory, exact weights, no quality loss, no new hardware.
Result: NOT reachable. The 87-88% Belady (perfect-future) ceiling is a property of the model's routing at this capacity,
and every capacity/stream loophole measured is <=4% each.

## Measurements (all reproducible from evidence/)
Belady vs capacity, trace-b0, per-layer cache, held-out half (sim37.rb):
| slots/layer | ~GB | Belady | LRU+protect |
|---|---|---|---|
| 93 (today ~87-93) | 9 | 87.5 | 76.7 |
| 140 | 14 | 93.8 | 86.5 |
| 186 | 19 | 96.7 | 92.4 |
| 256 | 26 | 98.8 | 97.0 |
| 350 | 36 | 99.7 | 99.3 |
99% needs ~3-4x the expert memory even with perfect future knowledge.

Loopholes tested:
- Stream pollution (agy r46 a/b/c: sim fed 8 padded rows, engine executes verify_rows=3): Belady on executed tiles at 87
  slots = 87.3% vs 86.3% on padded `selected`; at 93 = 88.3%. Rate unchanged (bytes double-counted, rate not).
- Fewer verified rows: Belady 87.7 (1 row) / 87.3 (2) / 87.2 (3) at 87 slots. Routing-intrinsic.
- Byte dedup (evidence/dedup.c, 2.1 GB sampled): duplicates only all-zero padding 1.5-1.8%; 64 KB: 0 dups. agy r46/a: 0.0000% non-zero dups.
- Lossless compression, 256 MB sample: zstd -19 --long=27 saves 3.9%, xz -9e 3.5%. Packed layout shows no block period; ~7.83 bits/byte.
- Non-expert memory (live server /status + footprint, 2026-11-15 22:32): 13.4 GB GPU = 8.36 GB arena + ~3.9 GB target weights used
  every token (attn_qkv 678, ssm_out 574, output 497, hc_* 1200, attn_gate 362, attn_q 250, attn_output 191 MiB...) + 0.5 GB drafter
  + ~0.6 GB buffers. agy r46/c claims ~538 MB harvestable (staging, state staging, codebook int8, GDN double buffer) => +~258 slots
  => Belady ~+1.5 pt. Unverified item by item.
## Best achievable at current memory
Belady ~88-89% (with every harvest). Online today ~80-81% live. Realistic target: close part of the 80->88 gap.
## Side leads (speed, not hit rate)
- Staged verify: anchor-only pass first, verify draft rows only if needed (agy r46/b I1, r46/a). Overlaps prior "2-phase verify"
  dismissal (tried-ledger.md:55) — needs re-check before any spec.

## Addendum: draft-row down-weighting (coordinator C sim, evidence/lrfu.c, per-access incl. within-record repeats, 87 slots)
Belady 90.2% per-access. LRFU best 82.3% (half-life 8-16 cycles, all rows weight 1). Down-weighting draft-row (rows 1-2)
accesses lowers kept-hit at every half-life (W=0: 79.2-81.6%). Draft-row experts are reused; do not deprioritize them. KILL.
Horizon-limited Belady (agy r45/m1, cap4, 87 slots): H=1 80.9, H=8 84.2, H=inf 87.0; real 1-cycle predictor 80.5.
=> online eviction cannot approach the ceiling; capacity (spec 48) is the surest remaining lever.
