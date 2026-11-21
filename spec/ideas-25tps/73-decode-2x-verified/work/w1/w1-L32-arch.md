# w1-L32-arch — SSD parallelism model, archaeologist stance

All engine paths below are under `/Users/zayaantaha/.kaplumba/dev/wt-59-t4i`, spec paths under the repo root. No model loaded, no build, no files written except this report.

## Archaeology findings (the "why 4.4–5.8 when ceiling 6.7" answer, from source)

- **The 32-reader engine default is overridden to 8 by the 15 GB-era launcher.** `SsdReaders.hpp:52-58` sets `kSsdReaders=32` and explicitly documents 460 KiB pieces at 8.1 GB/s/4 threads and 12.5 GB/s/16 threads; `~/.kaplumba/bin/splash-chat:31` forces `SPLASH_SSD_READERS=8`, `SPLASH_AHEAD_READERS=6` (engine ahead default 8, `ExpertStore.cpp:294,2989`). But this is **not an untried lever**: 16/12 was noise at the shipped 10.7 GB config (`work/w0/w0-F8c-b.md:28`, 69 notes:336), 32→64 plateaued at 3.35 GB/s (`work/w0/w0-F8e-c.md:77`), 4/8/16 were inside noise (`w0-F8e-c.md:112`), depth sweep contaminated (`w0-F8e-c.md:168`), AHEAD=8 was −4.6% (`w0-F8e-c.md:114`), and AHEAD 4→2 bought +11% demand bytes but *lost* tok/s (`w0-F7-c.md:25`).
- **The scheduled-read subsystem is fully built and shipped, not half-built.** 128 MiB shared budget with 64 MiB demand reserve is compiled into the binary (`runtime/engine/RuntimeResources.mm:738-744`); demand/speculative priority, deadlines, cancellation and caller-assist are live (`SsdReaders.hpp:212-224,258-270`; `SsdReaders.cpp:583-658`); all ExpertStore demand and ahead reads use it (`ExpertStore.cpp:2124-2125,2990-2996`); a 30 s demand watchdog and **100 ms speculative lifetime** are fixed constants (`SsdReadRequests.hpp:17-18`).
- **Other parallelism knobs exist but are off or killed:** piece-size knobs default 0/off (`PackedMerge.hpp:11-44`; `ExpertStore.cpp:1762-1770`), PACKED_MERGE was slower at 10.7 GB (11.95/11.52 vs 12.09–12.54, `w0-F4-c.md:18`), `READ_AHEAD=bounded:N` is a width cap (`ExpertStore.cpp:2953-2955`) tested null, and QoS/RDAHEAD/fd-per-thread/alignment/aio/QD>4/sorting/mmap were all null (`w0-F8e-c.md:102-104`, `w0-F7-c.md:34`).
- **The device is not idle inside the read window.** @15 GB it was busy 74.95/80.49 ms = 91.7% with `gbs_busy` 2.956 and qdepth_max 4; only 0.3% idle within demand waits (`w0-F7-c.md:24,29-30`). No equivalent busy/gbs trace exists at 10.7 GB (`w0-F7-a.md:37`, `w0-F7-c.md:31`). Logical 5.77 GB/s at BASE (`FACTS.md:16`) is ~84% of the 6.69 synthetic ceiling, and 12.4% of reads are unused prefetch (`FACTS.md:13`).

---

### IDEA 1 — Treat L32 as a stack enabler; do not spend a stage on reader-count or read-size
- lens / stance: L32 / archaeologist
- mechanism: No code change. Freeze the shipped SSD-parallelism config (8 demand + 6 ahead readers, 128/64 MiB scheduled budget, 16 KiB-aligned preads, PACKED_MERGE off). Revisit R only after other lenses cut MB/token below ~300. The engine's "32 readers" default (`SsdReaders.hpp:58`) is a legacy 15 GB-era value, not an available gain; the shipped override is already at the workload's measured plateau.
- exact because: it changes nothing — no routing, reads, quantisation, verify or sampling code is touched.
- memory delta: 0 MB.
- gain arithmetic: DERIVED from `FACTS.md:15, 128-145`. B_phys/cycle = 472.6 MB/token × 2.055 token/cycle × (1−0.301) = 678.9 MB. At the best measured ceiling R=6.69 (`FACTS.md:86`): cycle = 32.73 + 678.9/6.69 = 134.2 ms → 15.3 tok/s (+3.1, +25%). With h=1 it is 20.25 tok/s (`FACTS.md:141`); even both levers together miss 24.4. At unchanged bytes, R needed for 24.4 is 678.9 / (1000/24.4×2.055 − 32.73) = **13.18 GB/s = 1.97× the measured ceiling**. L32 alone is arithmetically incapable of 2x. Conversely, at 250 MB/token the same R=6.69 already gives 23.8 tok/s (with h=1, 38.3) — so SSD rate is decisive only *after* bytes fall.
- dead-list check: reader count — `w0-F8c-b.md:28` (16/12 noise @10.7 GB), `w0-F8e-c.md:77,112,114,168`; demand priority `w0-F8a-a.md:16`; merge `w0-F4-c.md:18`; QoS/RDAHEAD/etc `w0-F8e-c.md:102-104`, `w0-F7-c.md:34`; SSD ceiling D19 `w0-F8d-a.md:23`. Changed condition since the 69 T7 reader test: none (same 10.7 GB config, flags already on).
- cheapest offline test: the arithmetic above (python3 on FACTS numbers only); optionally re-aggregate 69 t7 result.json arms to confirm no reader-count arm exceeded the 12.09–12.54 baseline (`w0-F8c-b.md:28`).
- confidence: high — bound is arithmetic; the kills are several independent live measurements.

### IDEA 2 — Speculative read lifetime (100 ms) is shorter than one 10.7 GB cycle (168 ms)
- lens / stance: L32 / archaeologist
- mechanism: `kSpeculativeReadLifetime = 100 ms` (`SsdReadRequests.hpp:18`) is a hard-coded constant; a queued speculative task past its deadline is expired and **never read** (`SsdReaders.cpp:583-597`), while demand keeps a 30 s watchdog. At 10.7 GB a cycle is 168.2 ms (`FACTS.md:15`), so ahead reads queued behind a demand burst can expire before the layer that needs them. Make the lifetime env-tunable and sweep ~170 ms / ~340 ms (1–2 cycles); demand watchdog unchanged.
- exact because: read *scheduling* only. An expired read's experts are re-read on the exact demand path (`ExpertStore.cpp:2124-2125`); no change to routes, quantisation, expert math, verify rows or sampler.
- memory delta: 0 MB steady (no new buffers). Risk is the opposite: more speculative bytes admitted, i.e. more of the already-wasted 12.4% unused prefetch (`FACTS.md:13`).
- gain arithmetic: GUESS ≈0. Hard bound from D30: +5 pp hit and −10% decode reads produced 0 tok/s (`FACTS.md:26`, `w0-F4-a.md:13`, `72-sixteen-live-tests/tasks.md:30-33`). To gain +1 tok/s at fixed τ needs ~10% fewer physical bytes/cycle (~47 MB/token at τ 2.055), larger than D30's whole prefetch effect. If the offline census shows <5% of speculative bytes expiring, expected gain is 0.
- dead-list check: prefetch/prediction family 05, 09, 11, 14, 36, 38, 39, 46, 72 D30 (`FACTS.md:114`); D30 used a custom binary without READ_CACHE (`FACTS.md:26`) — the only changed condition available — but its null was "host stage not bottleneck, bytes flat", not deadline expiry, so it does not revive the family.
- cheapest offline test: parse the saved @15 GB `slot-events.jsonl.gz` (`work/w0/w0-F9-a.md:30`) for `read_ahead_start`→`read_finish`→use timestamps; count speculative bytes still queued at a 100 ms deadline behind a demand read and estimate the expired fraction. KILL if <5%. No 10.7 GB trace exists (`w0-F7-c.md:31`), so any live check belongs to the implementation phase.
- confidence: low — real half-built constant and a real cycle-length mismatch, but every nearby prefetch idea is dead and no evidence that expiry binds at 10.7 GB.

### IDEA 3 — Close the 10.7 GB SSD ledger with the already-shipped slot trace before any SSD change
- lens / stance: L32 / archaeologist
- mechanism: `SPLASH_EXPERT_SLOT_TRACE` already emits `read_start`/`read_finish` with block, expert, bytes and speculative flag (`ExpertStore.cpp:1880-1887`; `FACTS.md:148-149`). No engine edit: one guarded 10.7 GB decode with the trace on gives busy %, in-flight depth and physical/logical bytes — exactly the missing facts behind the 4.84-vs-6.69 gap.
- exact because: instrumentation only; no scheduling or numerics change.
- memory delta: 0 MB steady (trace goes to disk; bound with `SPLASH_EXPERT_SLOT_TRACE_LIMIT_BYTES`).
- gain arithmetic: direct 0 tok/s; it gates the remaining L32 levers. If busy is ~91.7% and idle inside waits ~0.3% as @15 GB (`w0-F7-c.md:24,29-30`), L32 is definitively closed and R cannot move. If read-window idle is >10%, recoverable time × 6.69 GB/s bounds the byte gain (DERIVED); at 679 MB/cycle physical, filling 10% of a 134 ms window would save ~68 MB/cycle ≈ 33 MB/token ≈ +1 tok/s. Still short of 24.4 without other lenses (`FACTS.md:136-147`).
- dead-list check: D19 re-measure SSD ceiling (KILL, `w0-F8d-a.md:23`) measured peak device rate, not decode busy%; "no per-bucket ledger exists at 10.7 GB" (`FACTS.md:48`), so this is not a re-proposal.
- cheapest offline test: re-parse the saved @15 GB `t2_summary.json` (`w0-F7-c.md:24`) with the intended parser and reproduce busy 91.7%, qdepth_max 4; then the coordinator runs one trace-on decode in the implementation phase.
- confidence: high as a measurement (zero as a gain); it is the cheapest way to stop arguing about the 4.84 number.
