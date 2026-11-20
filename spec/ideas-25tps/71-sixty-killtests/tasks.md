# 71 tasks
One agent per idea. Mark [x] with the agent session id when its report is collected.

## T0 — setup
- [x] T0 spec folder + commit (5e7a6df2) + ASSIGNMENTS.md (3b139dba).

## DECODE agents (SIXTY.md decode 1–30)
- [ ] D01 Lossless BF16 exponent coding (DFloat11-style)
- [ ] D02 Drafter shares target embedding/LM head
- [ ] D03 Lower-bit drafter (4/3-bit)
- [ ] D04 Shrink runtime reserve + lane state to high-water mark
- [ ] D05 Use only the lanes that are used
- [ ] D06 Right-size prefill scratch, lend the gap
- [ ] D07 Arena/page-cache exclusive victim cache
- [ ] D08 Admit only experts to the page cache
- [ ] D09 Byte-weighted eviction across quant layouts
- [ ] D10 Cache per projection (down only for half-hot)
- [ ] D11 Resident one-pass proofreader
- [ ] D12 Training-free layer-skip self-draft in GPU idle time
- [ ] D13 Abort rows mid-forward by actual miss cost
- [ ] D14 Overlap-biased proposal q̃
- [ ] D15 Sibling branches under a byte budget
- [ ] D16 N-gram rows only where DFlash agrees
- [ ] D17 Draft next block during last layers' disk waits
- [ ] D18 Check reader-thread cores (E vs P)
- [ ] D19 Re-measure SSD ceiling now
- [ ] D20 Bundle shortlisted VERIFIED small items, A/B once
- [ ] D21 Expert L2 in reclaimable page cache (WAIVER: Cached Files)
- [ ] D22 Memory-pressure-elastic arena (WAIVER: memory)
- [ ] D23 Measure I1 (WAIVER: approved for measuring)
- [ ] D24 Bytes-aware drafter fine-tune (WAIVER: retrain)
- [ ] D25 Drafter routing head (WAIVER: retrain)
- [ ] D26 Reach 4,464 slots by any mix (WAIVER: memory)
- [ ] D27 Persist hot set across restarts (WAIVER: Cached Files)
- [ ] D28 Cost model to rank A vs B
- [ ] D29 Spend reclaimed bytes on miss-heavy layers
- [ ] D30 PLE gather fully off critical path

## PREFILL agents (SIXTY.md prefill 1–30)
- [ ] P01 Layer 47 keeps only K/V for non-final rows
- [ ] P02 Skip QSA indexer queries below 2048
- [ ] P03 Persistent system-prompt/template KV + GDN snapshot
- [ ] P04 Persistent document cache across sessions
- [ ] P05 Save each chat's state every turn
- [ ] P06 Edit/regenerate reuse up to divergence point
- [ ] P07 Drafter context prefill off critical path
- [ ] P08 Fuse MoE combine into down epilogue
- [ ] P09 Start typeahead on first turn at paste
- [ ] P10 Prefill long paste while arriving/edited
- [ ] P11 Pre-read experts at paste time
- [ ] P12 Background-prefill attached file on attach
- [ ] P13 Keep prefix cache through model reload
- [ ] P14 Thermal/clock check
- [ ] P15 Use every CPU matrix unit
- [ ] P16 CPU takes whole layers of dense projections
- [ ] P17 E-cores do reads/repacks
- [ ] P18 HC BF16 GEMMs at dense-tile rate
- [ ] P19 Finish S1 + S3
- [ ] P20 Overlap last chunk tail with decode warm-up
- [ ] P21 Read each expert once per layer for whole prompt
- [ ] P22 Use decode arena's resident experts first
- [ ] P23 Before long paste, evict nothing useful
- [ ] P24 One-level Strassen-Winograd (WAIVER: quality)
- [ ] P25 Reclaimable page cache keeps paste experts (WAIVER: Cached Files)
- [ ] P26 Raise cap +500 MB→+1 GB during prefill (WAIVER: memory)
- [ ] P27 Single group at 16k (WAIVER: memory)
- [ ] P28 Apply #1/#2/#8 below 2048 (WAIVER: <2k rule)
- [ ] P29 Fixed split-K everywhere (WAIVER: one-time shift)
- [ ] P30 Measure gap to floor first (Profiling M1)

## Collection
- [x] T61 SIXTY_LOG.md — all 60 reports collected (near-verbatim; 60 sections, 0 placeholders).
- [x] T62 SIXTY_SHORTLIST.md — ranked survivors + KILL/WAIVER groups; final notes.

## Verdicts (2026-11-20): 43 KILL / 16 SURVIVES-NEEDS-LIVE / 1 WAIVER-REQUIRED
All 60 D##/P## agents above completed and their reports are in ideas/SIXTY_LOG.md.
