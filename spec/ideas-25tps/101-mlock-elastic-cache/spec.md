# spec 101 — lock the model's memory + elastic expert cache in free RAM

## Goal (user 2026-11-24)
"Keep our current thing mlocked, and if there is any other free memory, use it as file cache somehow; when another
program spawns, it gets less — but our core must not be pushed out." Answers: lock ALL (~10.4 GB steady: weights,
expert arena, KV/state, scratch); extra cache = memory macOS can reclaim instantly (purgeable), NO ceiling; build
both behind switches; lock ships if it doesn't slow chat; elastic cache ships only if live tg is faster.

## Restrictions
Exact output (lock and cache change only where bytes live). phys_footprint of the locked part must not grow; the
elastic tier must be reclaimable by the OS without swapping (purgeable volatile), and its bytes must not count as
our footprint when volatile (MEASURE with /usr/bin/time -l / footprint tool; if they do count, report and stop).
No new hardware; no Python in engine. Defaults off.

## Part A — SPLASH_MLOCK=1
A1 After load (and after any later allocation of long-lived buffers), mlock() every host-addressable long-lived
   region the model uses: Metal Shared-storage buffers' contents (weights, arena slots, KV, drafter, scratch) and any
   host heap/mmap regions holding model data. Private-storage Metal buffers: document whether macOS can page them
   out at all and whether anything can pin them (e.g. they are wired while resident / setPurgeableState NonVolatile).
A2 Respect limits: read vm.user_wire_limit / RLIMIT_MEMLOCK, try to raise the soft rlimit; on failure lock what fits
   largest-first, log locked bytes / total, never fail the load (unless SPLASH_MLOCK=require).
A3 Log one line: "[mlock] locked X GiB of Y GiB (N regions), failures …".
A4 Tests: unit test locking a buffer (mincore/residency or mlock return), limit handling with an artificially low
   rlimit (partial lock, no crash). Sabotage: skip mlock ⇒ test fails.

## Part B — SPLASH_EXPERT_ELASTIC=1 (victim tier in purgeable memory, no ceiling)
B1 Experts evicted from the arena (already repacked) are copied (GPU blit, same command stream) into an elastic tier:
   chunks of Metal buffers (e.g. 64 MiB) marked MTLPurgeableStateVolatile while idle.
B2 On an arena miss, if the expert is in a live elastic chunk: set NonVolatile, check the previous state was not
   Empty (else drop the chunk's index), blit into the arena slot instead of reading the file; set Volatile again after
   the blit completes. Purged chunks ⇒ entries forgotten, treated as misses (correct by construction).
B3 Growth: allocate a new chunk only while system free memory (host_statistics64 free + speculative, NOT vm_stat
   Pages free alone — see AGENTS.md §10.3) stays above a margin (default 1 GiB, SPLASH_EXPERT_ELASTIC_MARGIN);
   eviction within the tier LRU; the OS purges under pressure.
B4 Never block on the tier; a lookup costs O(1).
B5 Tests: purge simulation (force Empty) ⇒ miss path, bytes identical through the tier (blit round-trip test);
   sabotage (skip the Empty check) ⇒ fails. Log every N cycles: tier GiB, hits, purged chunks.

## Acceptance (coordinator)
A: greedy identity 4/4 + quick tg A/B (no slowdown) + footprint unchanged; a pressure test (allocate a few GB in a
separate process during chat) shows tg holds with lock vs collapses without.
B: identity 4/4, quick tg A/B ON vs OFF faster, footprint (steady) unchanged.
