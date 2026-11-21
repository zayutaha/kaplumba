# w1-L19-phys — Queue discipline, physicist stance

Read-only. No model loaded, no build, no files changed except this report. All numbers from `FACTS.md`, cited engine source, or cited W0 reports; labels MEASURED / DERIVED / GUESS as required.

## Verdict: ZERO idea records

L19 has no realizable gain at 10.7 GB. Every sub-mechanism named in the lens (demand priority, longest-first, reader counts, split reads) is either already shipped or independently killed, and the structural reason is stronger than any single kill: **the head-of-line delay this queue could fix is in-flight device wait, not queue order.** Below is the bound derivation first, then the realisable-part analysis.

## 1. Hard bound from the calibrated frame

Queue discipline can only move the effective SSD rate `R` (4.84 → at most the 6.69 GB/s ceiling) and in-window idle. It cannot change bytes/token `B`, cache fraction `f`, `τ`, or fixed `G`.

- BASE inputs: `τ` 2.055, 472.6 MB/token, 971 MB/cycle, `f` 0.301, `G` 32.73 ms, `R` 4.84 GB/s, cycle 168.2 ms, 12.19 tok/s (FACTS.md:12-16, 131-133). Physical SSD bytes/cycle = 971 × (1−0.301) = **678.7 MB/cycle** (DERIVED).
- At the measured ceiling R=6.69 GB/s (FACTS.md:86): cycle = 32.73 + 678.7/6.69 = 134.2 ms → **15.31 tok/s, +3.1 (+25%)** (DERIVED; matches the coordinator's 15.3 at FACTS.md:140).
- At unchanged bytes, 24.4 tok/s needs R = 678.7 / ((1000/24.4)×2.055 − 32.73) = **13.18 GB/s = 1.97× the measured ceiling** (DERIVED). Even hiding all fixed work *and* running at ceiling is only 20.3 tok/s (FACTS.md:141). **L19 alone, and the whole rate+overlap family, cannot reach 24.4.**

## 2. Tighter bound from measured device occupancy

The 4.84-vs-6.69 gap is not chiefly an idle-device problem:

- @15 GB the read window is busy 74.95/80.49 ms = **91.7%**, `qdepth_max` 4, `queued_max` 80, mean queue wait 0.68 ms (MEASURED, `spec/ideas-25tps/60-decode-speed-freebuff/evidence/t2/t2_summary.json:15-24`; also `work/w0/w0-F7-c.md:24`). No equivalent trace exists at 10.7 GB (`w0-F7-c.md:31`).
- Conditional on that busy fraction transferring: 678.7 MB at 6.69 GB/s = 101.5 ms of work; at 91.7% busy the window is 110.6 ms, so **in-window idle ≈ 9.2 ms/cycle** (DERIVED, conditional on the 15 GB proxy). Filling *all* of it: 168.2 → 159.0 ms/cycle → **12.19 → 12.92 tok/s (+0.7)**. This is the ceiling for queue discipline as such; the remaining ~24–34 ms/cycle between the ~135 ms window+G and the 168.2 ms actual cycle is inter-layer dependency/idle time, which belongs to L17/L20, not L19.

## 3. Why the realisable part is ~0

Structural: demand reads are only ~3.46 per layer × ~2.405 MB ≈ **8.3 MB/layer** (DERIVED from FACTS.md:13-15, 65, 70: 270,591 reads/670 cycles × 41.1% demand / 48 layers). The scheduled demand reserve is 64 MiB (`runtime/engine/RuntimeResources.mm:738-744`), ~8× that. So a demand batch is admitted in one shot — **there is no queue to reorder.** Reader count is fixed by the launcher at 8 demand + 6 ahead (`~/.kaplumba/bin/splash-chat:31`; `ExpertStore.cpp:2989`).

Sub-mechanism by sub-mechanism:

- **Demand priority** — already fully shipped: `Priority::{Demand,Speculative}`, demand-first then deadline/FIFO, speculative barred from the reserve, queued tasks past deadline dropped (`SsdReaders.hpp:63,214-216,258-263`; `SsdReaders.cpp:203-205,598-611`); demand submitted on all readers, ahead on 6 (`ExpertStore.cpp:2124,2990-2995`); `SPLASH_EXPERT_DEFER_AHEAD_WAIT=1` starts demand first and cancels queued speculative reads whose expert demand routes (`w0-F7-c.md:18`). Killed as a proposed *gain*: demand p50 967 µs on vs 1436 µs off, head-of-line is the in-flight wait not queue order (`w0-F8a-a.md:16`); in-flight wait 12.7 s of ~100 s decode (12%), bandwidth-bound, "no legal candidate" (`w0-F8a-b.md:15`).
- **Reader counts** — 16/12 were noise at the shipped 10.7 GB config (`w0-F8c-b.md:28`); 32→64 plateaued (`w0-F8e-c.md:77`); AHEAD_READERS=8 gave −4.6% (`w0-F8a-a.md:36`); moving readers demand-ward (AHEAD 4→2) bought +11% demand bytes but **lost** tok/s (`w0-F7-c.md:25`). Dead list: `ideas-25tps/README.md:28`.
- **Longest-first / size-ordering** — "sorting" is an explicit dead end, null or worse (`spec/splash-ssd-read-ceiling/implementation_notes.md:31`). Consumed-first reorder: oracle only 1.72 ms/cycle, real-confidence ordering **−1.01 ms (worse)** (`w0-F8a-a.md:96`). Submit-before-wait: −0.5% ABAB (`w0-F8a-a.md:101`). Late-prediction reorder: no lever ≥5 ms/cycle (`w0-F8a-a.md:94`).
- **Split reads for parallelism** — QD beyond 4 for ≥2 MB reads adds nothing, latency only grows (`splash-ssd-read-ceiling/implementation_notes.md:15`); `qdepth_max` already 4 at 15 GB (`t2_summary.json:21`). Read size is not the handicap: 704 KB QD4 4.49, 2000 KB QD4 4.73 GB/s (`w0-F7-c.md:26`). Splitting ~600 KB pieces (`w0-F7-c.md:8`) only multiplies command overhead.

## 4. Idea records

None. Reasons: (a) the arithmetic ceiling of the whole lens is +0.7 to +3.1 tok/s, far below the +12.2 needed and below 24.4 even when combined with perfect overlap; (b) all four named sub-mechanisms are shipped or killed with live measurements, several at the exact 10.7 GB config; (c) the per-layer demand batch (~8.3 MB) is ~8× smaller than the 64 MiB reserve, so ordering has nothing to act on. Re-proposing any of these would violate WORKER-RULES §7 without a changed condition — and none exists (same config, flags already on; `w0-F8a-b.md:69`).

## 5. Cheapest offline test that could change the verdict

Not a gain idea: a gate. Re-parse the saved @15 GB trace (`t2_summary.json:15-24`) to reproduce busy 91.7% / qdepth_max 4, then have the coordinator run one `SPLASH_EXPERT_SLOT_TRACE`-on 10.7 GB decode (`ExpertStore.cpp:1880-1887`; FACTS.md:148-149) to get busy % and in-flight depth at the real config. **Only if** in-window idle is >10% *and* is ordering-related rather than dependency-related should L19 be reopened — but even filling it entirely is bounded at ~+0.7 tok/s (§2), and L32-arch IDEA 3 already claims this census, so do not duplicate it here.
