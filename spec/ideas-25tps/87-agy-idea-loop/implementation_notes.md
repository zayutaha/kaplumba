# Spec 87 — implementation notes

## 2026-11-23 coordinator pre-checks (offline, no model)
- Goal re-set by user: 18 tok/s (memory goal-18-tps-consistent), autonomous (no consulting).
- Spec 73 kills were judged against the 24.4 target; ideas killed only for "< 24.4" (e.g. I13, ~14-16 ceiling)
  are re-openable against 18 if they carry +1..2 tok/s.
- MEASURED (c1-a csim calibration scan, git HEAD `73-…/work/c1/c1-a/result.json`): LRU page-cache capacity C for
  expert regions → phys MB/cycle: 2.5→739.5, 3.0→701, 3.5→667, 4.0→632, 4.5→602, 5.0→570. DERIVED tok/s on the P0
  ledger (τ 2.4295, R 4.25, idle 25.3): 12.19 / 12.8 / 13.3 / 14.0 / 14.5 / 15.2. Live Cached Files mean 4.78 GB vs
  fitted effective 2.5 GB → ~2.3 GB of the page cache is not serving experts. Unknown what it is.
- MEASURED idle box (no model): File-backed pages 528177 × 16 KiB = 8.65 GB, other apps (Firefox ~2.6 GB RSS,
  omlx-server 1.23 GB RSS). Model GGUFs 0% resident when idle (mincore census tool:
  scratchpad census.py — mmap PROT_READ MAP_SHARED + mincore, validated: 50 MB read → 67 MB resident).
- KILL (MEASURED, coordinator microbench `rdahead.py`, 400 × 700 KiB random preads on GGUF shard 1, 2 reps/arm):
  F_RDAHEAD on vs off with cache on → resident growth 288/279 MB vs 286/286 MB for 287 MB requested; iostat disk
  bytes 275/266 vs 273/273 MB. Kernel read-ahead does NOT spill on random expert-sized reads; not a junk source.
