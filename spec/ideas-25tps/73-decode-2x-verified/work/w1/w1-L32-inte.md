# L32 (integrator) — SSD parallelism model & multiplying combinations

## The premise needs correcting first
The lens title's "~4.4 GB/s when ceiling is ~6.7" is a **stale, pre-flag number**. The 4.4 GB/s is the 4950M/shared sweep point *before* the page-cache flags (`w0-F7-b.md:22`, `w0-F1-b.md:30`). The shipped 12.19 tok/s config moves **650.76 GB / 112.7 s = 5.77 GB/s logical**, which is **86% of the 6.69 GB/s ceiling** (DERIVED; `FACTS.md:16,86`; `w0-F1-b.md:21`). So the real gap to the ceiling is ~16%, and R alone cannot deliver 2x: the frame model gives **SSD at 6.69 → 15.3 tok/s** (`FACTS.md:136-140`). Four things cap the average below the instantaneous ceiling:
1. **Logical ≠ physical bytes**: f = 0.301 of "reads" are page-cache-served (`FACTS.md:129`), counted in read_bytes but never issued to the SSD. `F_NOCACHE` does not bypass resident pages (`w0-F7-b.md:35-36`).
2. **One drive, two pools**: demand (8 readers) and read-ahead (6 readers) share it. AHEAD_READERS 4→2 lifted demand 2.96→3.30 GB/s but bytes +20% and tok/s 14.90→14.30 — more demand parallelism *displaced* useful prefetch (`w0-F7-b.md:25`, `w0-F7-c.md:25`).
3. **No GPU/SSD overlap today**: o ≈ 0, the 33 ms fixed work runs *after* reads, so SSD and GPU idle in alternation (`FACTS.md:131-133`).
4. **Queue is already near-saturated**: disk 92% busy, only 5.5 ms idle/cycle @15GB (`w0-F8b-a.md:36`), and reader-count knobs are all dead (`FACTS.md:114`; `w0-F8a-c.md:54`).

## What the shipped stack does that blocks this lens
- `SPLASH_EXPERT_READ_CACHE=1` + unbounded selective cache make logical GB/s an unreliable metric AND the fix for f (more page cache) is forbidden: Cached Files must not grow (`FACTS.md:88,132`; spec §32).
- demand-first + `DEFER_AHEAD_WAIT` + `PREFETCH_LIMIT=10` + `EARLY_AHEAD` already tune the shared queue to saturation (`w0-F7-b.md:24-27`); every reader-count sweep is KILL (`w0-F8e-c.md:114`, `w0-F8c-c.md:42`), so "add parallelism" has no headroom left.
- **L23 is structurally blocked**: staging→arena is a GPU repack kernel, not a host copy (`w0-F7-b.md:17`; `E/ops/MoE.cpp:704-710`); dropping the 0.220 GB staging buffer (`FACTS.md:54`) requires reading straight into a Metal buffer, i.e. wiring pages — forbidden mlock/file-backed buffer (`FACTS.md:31`; WORKER-RULES §5). So the tempting L23×L02 multiplication (free staging → arena slots) cannot be had under the rules.

## The multiplication that matters (frame arithmetic, all from `FACTS.md:136-145`, DERIVED by coordinator)
| lever | tok/s | Δ from BASE 12.19 |
|---|---|---|
| hide all fixed work (h=1) | 14.7 | +2.5 |
| SSD at 6.69 (R) | 15.3 | +3.1 |
| **h=1 AND R=6.69** | **20.3** | **+8.1** (sum of parts would be 17.8 → **+2.5 superadditive**) |
| h=1 + R=6.69 −12.4% unused prefetch | 23.1 | +10.9 (still short of 24.4) |

Conclusion: L32's R lever only pays when paired with the overlap lever h; even the triple falls 1.3 tok/s short, so a third family (f up without Cached Files growth, or deeper byte cuts) is still required.

---

### IDEA SATURATED-SSD OVERLAP (h × R) — pair L32 with L18/L20/L22
- lens / stance: L32 × C (L17/L20/L22), integrator.
- mechanism: Keep the SSD at its full 6.69 GB/s AND start the 33 ms of fixed GPU/host work (G = 32.73 ms/cycle, `FACTS.md:131`) inside the read window instead of after it: per-arrival expert compute with fixed combine order (L18) and cross-layer start of layer l+1 reads / dense kernels before layer l experts finish (L20); audit command-buffer and GPU-side event sync points (L22). Today o ≈ 0 (`FACTS.md:133`), so this is a scheduling/command-buffer change, not new hardware. Read union and combine order stay fixed.
- exact because: same expert bytes are read, same matvec arithmetic, same fixed combine order, same sampler — only *when* work executes changes; no expert skipping, no approximation, no quantisation change.
- memory delta: 0 MB (same buffers, scheduling only). Total stays ≤10.7 GB.
- gain arithmetic: frame model `FACTS.md:136-140`: h=1 alone 14.7, R=6.69 alone 15.3, **both 20.3 tok/s** — the +2.5 superadditive term is the pair's product, not a sum. Add −12.4% unused prefetch (`FACTS.md:13`) → 23.1 (`FACTS.md:142`). LABEL: DERIVED from coordinator frame; h itself is "NOT calibrated" (`FACTS.md:136`), so realisable h is unproven.
- dead-list check: closest = "retire per-block demand-read barrier" KILL (`w0-F8b-a.md:36`: disk 92% busy, 5.5 ms idle) and "reader-count change" KILL (`w0-F8a-c.md:54`). Changed condition: those filled *SSD idle gaps with more reads* @15GB; this overlaps the *fixed GPU work with reads* — a different resource pair — and is motivated by the measured o ≈ 0 at 10.7 GB (`FACTS.md:133`), which those tests never addressed. Not a re-proposal.
- cheapest offline test: replay `SPLASH_EXPERT_SLOT_TRACE` read_start/finish events (`FACTS.md:149`; `ExpertStore.cpp:100`) over saved cycle logs to measure SSD busy% at 10.7 GB (NOT MEASURED today, `FACTS.md:148`) and derive what fraction of G falls inside read windows; feed h into `model/frame.py`; sabotage by forcing serial ordering and confirm the predicted gain vanishes (AGENTS §3).
- confidence: med — gain arithmetic is coordinator-derived, but h's realisability is uncalibrated; needs the slot-trace census before it can be trusted.

### IDEA FULLER REQUESTS (L32 × L30) — co-activation layout removes per-request overhead at saturated QD
- lens / stance: L32 × E (L30), integrator.
- mechanism: Reads are ≤4 MiB demand pieces, ≤1 MiB read-ahead one-expert-per-group (`w0-F7-b.md:9-10`). Because expert reads are the **union over verified rows** (`FACTS.md:79`), co-used experts are fetched together already; lay them out so each read covers several union members, cutting request count while bytes stay constant. Today's read size is *not* the handicap (704 KB QD4 4.49, 2000 KB QD4 4.73 GB/s — `w0-F7-c.md:31`), but layout/free-space demonstrably moves the ceiling on this box (defrag +22.8%, `w0-F8e-c.md:203`; fragmented file 4.25 vs packed 6.69, `w0-F7-b.md:20-21,30`).
- exact because: only the on-disk placement of expert bytes changes; the same bytes are read, repacked and combined in the same order; no change to quantisation, routing, verify set or sampler.
- memory delta: 0 MB steady (same arena, same on-disk total bytes; layout is a file-repack-time decision).
- gain arithmetic: request-count reduction → effective R 4.84 toward 6.69 → frame R-only lever 15.3 tok/s, or 20.3 when paired with h=1 (`FACTS.md:139-140`). The request-count reduction itself is **GUESS** until an offline routes sim quantifies it; do not book the gain before that.
- dead-list check: closest = R08 hot-core-layout KILL/PARTIAL (`w0-F8a-a.md:14`: gate ≥20% microbench never run; `README.md:12`), and 67's "no layout tricks that assume more SSD throughput" (`67-decode-2x/spec.md:11`). Changed conditions: (a) spec 73 **explicitly permits** SSD layout change with offline proof (`spec.md:21`), superseding 67's ban; (b) the old kill was "gate never run", not a negative result; (c) `routes.jsonl` now exists to prove co-activation offline (`FACTS.md:101`).
- cheapest offline test: on `69…/t3/oracle/routes.jsonl`, for each cycle×layer take the union of expert slots over active verify rows, count distinct on-disk 4 MiB extents touched under current layout vs a co-activation remap; the extent-count delta is the request reduction. Sabotage by shuffling expert ids and confirm the reduction disappears. No model load.
- confidence: low-med — layout has moved this box's ceiling before, but co-activation benefit on today's already-defragged packed file is unmeasured and the read-size sweep says request size is not currently limiting.

### Blocked pair (reported, not proposed): L23 × L02
Freeing the 0.220 GB staging buffer into the arena (≈110 extra slots at 2.006 MiB/slot, DERIVED from `FACTS.md:53-54`) would multiply "more slots → fewer bytes" with "smaller fixed work", but direct-to-Metal reads require wiring the buffer pages, which violates the no-mlock / no-file-backed-Metal-buffer rule (`FACTS.md:31`, WORKER-RULES §5). Kill unless the user bends that rule; do not spend an implementation stage on it.
