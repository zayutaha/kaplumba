verdict: KILL

killing fact (if KILL): The ordering family has almost nothing to order and no bandwidth left to win. P0 MEASURED at 10.7 GB: SSD physically busy **87.3% of wall** at **4.25 GB/s while busy**, mean concurrency **6.6 of 8** readers; all idle is **25.3 ms/cycle = 10.7 ms at the seam (draft/sample/accept, not a read queue) + ≤0.9 ms/block elsewhere (~14.6 ms total)** — FACTS.md:160-162. Demand batch is only ~8.3 MB/layer against 8 readers and a 64 MiB reserve, i.e. "there is no queue to reorder" (w1-L19-phys.md:26; w1-L19-cont.md:29). Size/sort ordering is already a recorded dead end — "sorting is an explicit dead end, null or worse," real-confidence reorder **−1.01 ms (worse)**, oracle only 1.72 ms/cycle (w1-L19-phys.md:32). Code: SsdReadRequests.hpp:31 sets every demand deadline to `time_point::max()` (30 s ≫ ms remaining), so ScheduledPriorityOrder (SsdReaders.hpp:258-262) is pure FIFO and EDF's "real deadline" only reorders inside a barrier-joined batch (zero benefit).

recomputed gain (physics angle): DERIVED, steps shown (frame FACTS.md:131-133; script output reproduced via frame.py:9-16):
- BASE: B = 472.6 × 2.055 = 971.3 MB/cycle; physical B(1−f) = 971.3 × 0.699 = 678.9 MB/cycle; io = 678.9/4.84 = 140.3 ms; wall_model = 32.73+140.3 = 173.0 ms → 11.88 tok/s; measured wall = 1000×2.055/12.19 = 168.6 ms/cycle (FACTS.md:12-16,131-133).
- LPT: claimed Δt ≤3.4 ms is a GUESS (0.86 ms guess ×4 reader scaling; w1-L19-lite.md:10). 168.6−3.4 = 165.2 ms → **12.44 tok/s (+0.25)**; model-base 12.12. With ~8.4 pieces/layer vs 8 readers the realistic Δt≈0 (w1-L19-cont.md:29).
- EDF: Δt ≤2 ms GUESS (no 10.7 per-bucket ledger) → 166.6 ms → **12.34 tok/s (+0.14)**; inert because demand deadlines are all max() → FIFO, and the batch is barrier-joined.
- Latch: 14.7 ms/cycle ceiling comes from a 15 GB trace (15.36 tok/s, 4464 slots; w1-L40-inte.md:88-92). 100% realisation → 153.9 ms → **13.35 tok/s (+1.16)**; 30% → 12.52. Realisable share GUESS (no 10.7 late-read trace, NOT FOUND). Hidden cost: suppressing early issue removes speculative read-ahead that feeds f=0.301 and arena residency; at 2362 slots (1.89× pressure vs 4464) skipping it can raise demand misses and physical bytes.
- Hard ceiling for the WHOLE family: even filling all 25.3 ms idle → 143.3 ms → 14.34 tok/s; at R ceiling 6.69 with h=0 → 15.31, h=1 → 20.25 tok/s (FACTS.md:139-141). 24.4 needs R = 678.9/((1000/24.4)×2.055−32.73) = **13.18 GB/s = 1.97× the measured 6.69 ceiling**. Best case +1.2 tok/s; no ordering variant approaches 24.4.

what would prove it offline: N/A — killed on physics + dead-list + no-queue; no 10.7 GB late-read trace exists to revive the latch claim (NOT FOUND).

notes:
- LPT/EDF are already shipped as demand-first + FIFO; EDF's real-deadline path is structurally present but inert (SsdReadRequests.hpp:31).
- Head-of-line cost is in-flight device wait, not queue order; "sorting" null-or-worse (w1-L19-phys.md:30-33).
- All three gains are GUESS-derived; the largest (latch) needs 100% realisation of a 15 GB figure at a different arena.
- Interacts badly with shipped EARLY_AHEAD/REUSE_DOWN and the page-cache f: removing read-ahead can lower hit rate and raise physical bytes.
- Dead list: reader count (README.md:28; FACTS.md:117,121), demand-priority already shipped (FACTS.md:10); no changed condition (same config).
- Confirms idea's own P0 note ("WEAKENS: idle is ≤0.9 ms per block elsewhere; 10.7 ms is at the seam") — the tail it targets is the smallest part of idle.
