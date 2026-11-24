# spec 99 — page-cache fast lane: serve page-cache-resident expert reads ahead of SSD reads

## Goal
spec 98 (agy, MEASURED on stack-s93 chat config): per decode cycle (~190 ms) arena-miss reads served by the OS page
cache total 480 MB but wait 31.4 ms, while their pure copy time is ~4.2 ms (pread 61 µs per 2.06 MB expert at
11.3 GB/s). The rest is head-of-line blocking: page-cache-resident pieces sit in the same reader queues behind SSD
pieces (~0.9 ms each). Give resident pieces a fast lane so the GPU can start on them while SSD reads continue.
Target DERIVED: −20..−27 ms/cycle (≈ +12..16% tok/s).

## Restrictions
Timing-only: same bytes into the same places ⇒ bitwise-identical output. No footprint increase (a probe mmap of the
weight file is virtual address space only, no resident pages). No new hardware, no Python in engine. Default off:
SPLASH_EXPERT_PC_LANE=1. Worker does not load the model.

## Requirements
R1 Residency probe: for a piece (file, offset, length) decide "resident in page cache" cheaply — mincore() on a
   read-only PROT_READ mmap of each weight file (mapped once at load; never touched otherwise, so it creates no
   resident pages), all pages of the piece resident ⇒ resident. Measure probe cost per piece in a unit test.
R2 Scheduling: when a round's demand pieces (and read-ahead pieces) are queued, resident pieces are taken first —
   either a dedicated "fast" reader thread pool (1–2 threads) draining resident pieces, or priority ordering in the
   existing queue (resident first, then by current order). Completion signalling must stay per-expert as today, so
   the consumer can start on experts whose pieces all landed (if today's code waits for the whole round, document it
   and add per-expert readiness only if it is already supported; do NOT redesign the GPU pipeline).
R3 Flag off ⇒ identical code path.
R4 Tests: probe correctness (a file region read with cached pread is reported resident; a freshly F_NOCACHE-written
   or never-read region is not — use a temp file and purge-free methods); ordering test: with a mixed queue, resident
   pieces complete before SSD-class pieces (simulate SSD latency with a slow reader stub if the queue is testable).
   Sabotage: disable the priority ⇒ ordering test fails.
R5 Log every N cycles: resident pieces count/bytes, mean wait of resident vs non-resident pieces (flag-gated).
R6 Clean -Werror build.

## Acceptance (coordinator)
Greedy identity 4/4; quick A/B ON vs OFF (ABAB) on the deployed config.
