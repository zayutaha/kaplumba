# spec 97 — page-cache admission: only long-term-hot experts keep an OS page-cache copy

## Goal
Spec 95/96 (33 + ~215 agents, coordinator re-ranking) found the expert win is in the OS page cache, not our arena.
Realistic simulation (real2t.py: a page-cache copy can only be created by the SSD read itself; chat today reads
experts cached ⇒ every arena load also leaves a copy, OS evicts LRU ⇒ the page cache mostly duplicates the arena):
  % decode lookups not read from SSD (arena 40 slots/layer ≈ 4 GB; page-cache share 20/30/40 slots/layer):
  today (keep every copy, OS LRU)          54.6 / 54.7 / 55.4
  ADMISSION ONLY (this spec)               59.3 / 62.8 / 65.8   (decay 0.98, keep copy iff count ≥ 12)
  admission + steerable page-cache evict   60.5 / 63.6 / 66.6   (needs page-drop control; not in scope)
Admission needs only a per-read choice of cached vs F_NOCACHE read. Build it, then measure for real.

## Restrictions
Timing-only (bytes identical ⇒ outputs bitwise identical). No footprint increase (page cache is outside
phys_footprint; we only REDUCE what we put there). Default off: SPLASH_EXPERT_CACHE_ADMIT=<K> (0/unset = today),
SPLASH_EXPERT_CACHE_ADMIT_DECAY=<r> (default 0.98). No Python in engine. Worker does not load the model.

## Requirements
R1 Per (block, expert) long-term decayed use count f: each decode/prefill route of a block: f *= decay (lazy decay
   ok), then +1 for each routed expert of that block (routed = the block's selected experts, as recentRouted uses).
R2 Every SSD read of a routed expert's bytes (demand loads, read-ahead/prefetch pieces, and F_RDADVISE warm hints)
   uses a cached fd when f[block][e] ≥ K, else an F_NOCACHE fd for the same file (open a second descriptor per
   weight file at load; same alignment rules — F_NOCACHE path already requires page-aligned widening, which the
   store already does). F_RDADVISE for experts below K: skip.
R3 Flag off: identical code path and fds as today.
R4 Tests: unit test of the counter + threshold decision; a test that reads through both fds return identical bytes;
   sabotage (invert the decision or always-nocache) must fail a test that checks which fd was chosen.
R5 Clean -Werror build. Optional log every N cycles: fraction of expert reads that were cached.

## Acceptance (coordinator)
Greedy identity 4/4; quick tg A/B (K = 12 vs off; ABAB short runs), report tok/s and page-cache hit share.
