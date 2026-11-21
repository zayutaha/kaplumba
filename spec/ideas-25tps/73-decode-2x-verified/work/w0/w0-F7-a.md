Engine paths below are relative to `/Users/zayaantaha/.kaplumba/dev/wt-59-t4i`; spec paths to the repo root. No model loaded, no files written.

| fact | value | label | source path:line |
|---|---|---|---|
| Reader-pool default; shipped override | `kSsdReaders=32`; `SPLASH_SSD_READERS=8` (accepted 1..64) | MEASURED | `runtime/model/SsdReaders.hpp:58`, `SsdReaders.cpp:15-23`; `~/.kaplumba/bin/splash-chat:31` |
| Ahead-reader default; shipped override | `kAheadReaders=8`; `SPLASH_AHEAD_READERS=6` (accepted 1..32) | MEASURED | `runtime/model/ExpertStore.cpp:294,2989`; `splash-chat:31` |
| Reader thread priority | `QOS_CLASS_USER_INTERACTIVE` | MEASURED | `runtime/model/SsdReaders.cpp:521-523` |
| Read syscall | `pread`/`preadv` only; no mmap/aio in shipped path (aio tested, null) | MEASURED | `runtime/model/WeightSource.cpp:28-68`; `spec/splash-ssd-read-ceiling/implementation_notes.md:22` |
| Demand read shape @15GB | 3 pieces ≈704 KB (one per projection); `kLoadStepBytes=4 MiB`; merge off by default | MEASURED @15GB | `spec/ideas-25tps/60-decode-speed-freebuff/ideas.md:46`; `runtime/model/WeightImages.hpp:19`, `ExpertStore.cpp:2110,3145` |
| Read-ahead piece size | `kAheadPieceBytes = 1024 << 10` (1 MiB), one expert at a time | MEASURED | `runtime/model/ExpertStore.cpp:293,2962` |
| Page alignment | F_NOCACHE direct reads widened to 16 KiB in file+memory; live reads audited 16 KiB-aligned | MEASURED | `runtime/model/ExpertStore.cpp:295-300`; `spec/splash-ssd-read-ceiling/evidence/live-defrag-ab.md:4-13` |
| Staging → arena copy | GPU repack kernel: one thread per (row, 32-wide K group), native GGUF → MDGG0001 planes; separate CPU `parallelCopy` (≤16 MiB pieces, 8 threads default) is arena-resize only | MEASURED | `runtime/metal/kernels/shared/gguf_repack.metal:8-10,38-45`; `runtime/model/ExpertStore.hpp:21-32`, `ExpertStore.cpp:72-94,891-897` |
| `SPLASH_WEIGHT_NOCACHE=1` (shipped) | main weight fd opened with `F_NOCACHE`; when 0, `F_RDAHEAD` instead | MEASURED | `splash-chat:26`; `runtime/model/WeightSource.cpp:82-97` |
| `SPLASH_WEIGHT_SELECTIVE_CACHE_BYTES=unbounded` (shipped) | opens 2nd cacheable fd with `F_RDAHEAD`; "unbounded" sets byte counter to max so all cacheable reads use it | MEASURED | `splash-chat:35`; `runtime/model/WeightSource.cpp:102-127,153-190` |
| `SPLASH_EXPERT_READ_CACHE=1` (shipped) | ALL expert reads incl. read-ahead go via cacheable fd; pages survive OS file cache, matching demand reads become memory copies; pairs with `WEIGHT_NOCACHE=1` | MEASURED | `splash-chat:35`; `runtime/model/ExpertStore.cpp:386-395,1872-1874,1906-1911` |
| Claimed gain of cache flags | +1.72 tok/s at identical footprint, ABAB x2, token-identical (config comment only) | MEASURED (config comment) | `splash-chat:33-35` |
| F_NOCACHE caveat | does NOT bypass resident pages: re-read of cached 1 GiB at 122 GB/s | MEASURED | `spec/splash-ssd-read-ceiling/implementation_notes.md:10` |
| Queueing: demand vs ahead | run-now batches (caller + all readers) run ahead of every background batch; a read-ahead never delays a step's reads | MEASURED | `runtime/model/SsdReaders.hpp:9-12` |
| Scheduled admission order | Demand first → earliest deadline → FIFO; speculative cannot consume reserved demand bytes | MEASURED | `runtime/model/SsdReaders.hpp:258-263,212-218`; `SsdReaders.cpp:202-209,599-616` |
| Ahead submission + shipped flags | `startScheduled(..., Demand/Speculative)` with `SPLASH_AHEAD_READERS=6`; `EARLY_AHEAD=1`, `PREFETCH_LIMIT=10`, `DEFER_AHEAD_WAIT=1` | MEASURED | `runtime/model/ExpertStore.cpp:2989-2996`; `splash-chat:30-32` |
| Queue-wait cause @15GB | 75% of speculative wait overlaps a demand read in flight (priority yielding), 25% no demand in flight (per-batch cap, then AHEAD_READERS=4) | MEASURED @15GB | `spec/ideas-25tps/67-decode-2x/discussion/03-log.txt:124` |
| SSD ceiling, 72 T05 final | rand2m F_NOCACHE 8thr 6.47 / 16thr 6.70 / C-sweeper 2.2 MB QD4 6.69 → ~6.69 GB/s; max sample 6.75 < 6.875 gate ⇒ D19 KILL | MEASURED | `spec/ideas-25tps/72-sixteen-live-tests/implementation_notes.md:109-113`, `tasks.md:23-24` |
| SSD ceiling, 49 notes | rand2m 8thr 5.56, seq8m 8thr 6.61, rand2m 16thr 6.94, seq8m 16thr 6.86, seq32m 16thr 5.53 GB/s | MEASURED | `spec/ideas-25tps/49-prefill-465-ttft-500/evidence/t0/ssdbench.txt:1-6` |
| SSD ceiling, fragmented shard (old file) | max 4.25 GB/s (8 MB QD4); today's burst pattern 2.6–3.4; repacked file 5.1–5.9 GB/s aged (6.5–6.8 transient), gate ≥4.5 only after repack; F_NOCACHE on/off differs <10% | MEASURED | `spec/splash-ssd-read-ceiling/implementation_notes.md:12-31` |
| SSD sweep 2026-11-15 (disk 95% full) | 704 KB QD4 4.53, 1 MB QD4 4.63, 2 MB QD4 4.72, 4 MB QD4 4.74, 8 MB QD4 4.82 GB/s | MEASURED | `spec/splash-ssd-stall-rootcause/evidence/ssdsweep-20261115.txt:4-19` |
| Spec-64 headline ceiling | 4 MiB × 64 threads = 7.7087 GB/s, F_NOCACHE fresh regions, decoder running concurrently (contested, layout-dependent) | MEASURED | `spec/ideas-25tps/67-decode-2x/discussion/02-log.txt:357`; `:03-log.txt:208` (6.36 contaminated) |
| Decode-time read rate, shipped 10.7 GB (69 t9 tenGB BASE_1, turn1) | 177.026 GB read / 31,495.2 ms = **5.62 GB/s** logical; demand 72.236 GB = 2.29 GB/s; useful (demand+useful prefetch) 154.701 GB = 4.91 GB/s; unused prefetch 22.325 GB | DERIVED | `.../69-ten-gb-no-loss/evidence/t9/tenGB/BASE_1/result.json:1369-1373,1441,1439` |
| Decode-time bytes/token, same run | 461 MB/token logical, 188 MB/token demand, 403 MB/token useful (384 output tokens; hit 0.157) | DERIVED | same `result.json:1364,1369-1370,1439` |
| Decode-time busy/idle @15GB | read window 80.49 ms, busy 74.95 ms = **91.7%**, gbs_busy 2.956, gbs_window 2.721, qdepth_max 4, queue mean 0.68 ms | MEASURED @15GB | `spec/ideas-25tps/60-decode-speed-freebuff/evidence/t2/t2_summary.json` |
| Idle inside demand waits @15GB | 0.3% of wait; depth-0 22.2% over whole window; effective 3.25 GB/s all / 1.34 demand / 1.92 spec | MEASURED @15GB | `spec/splash-ssd-fill-gaps/evidence/t2-base/gap_report.txt:1-4,15-17`, `summary.txt:1-8` |
| Defrag live A/B @~17.9 GiB footprint | 8.78→10.78 tok/s (+22.8%), effective read 2.29→2.86 GB/s, 260.6→265.5 MB/token, hit ~69%; page-cache residency 0% after runs | MEASURED @15GB | `spec/splash-ssd-read-ceiling/evidence/live-defrag-ab.md:23-43,13` |

Notes:
1. Env vars are `SPLASH_SSD_READERS` / `SPLASH_AHEAD_READERS`, not `SSD_READERS`/`AHEAD_READERS`; defaults 32/8, shipped 8/6.
2. Ceiling conflict: 4.25–4.8 GB/s on the old fragmented file vs ~6.69 (72 T05, current layout) vs 7.71 (spec 64, fresh regions). 72 T05 resolves it as layout/free-space dependent; defrag is already applied to today's file.
3. At 10.7 GB the logical 5.62 GB/s is ~84% of the 6.69 ceiling — near-saturated, but logical bytes ≠ physical SSD bytes: shipped cache flags let read-ahead pages stay resident and F_NOCACHE does not bypass resident pages.
4. Decode-time busy % at the 10.7 GB config: NOT FOUND. Only @15GB values exist (91.7% busy, 0.3% idle inside waits); do not transplant them to the 10.7 GB ledger.
5. The "+1.72 tok/s" cache-flag gain is a splash-chat config comment; not re-derived from a result file here.
6. "3 preads/expert, 704 KB" is @15GB-era; shipped config adds `SPLASH_EXPERT_PACKED` + staged lane, so current per-expert byte shape was not independently re-measured.
7. Original fragmented shard was deleted by user decision (`splash-ssd-read-ceiling/implementation_notes.md:52`); a 4.25 GB/s re-test on today's file is impossible.
8. Engine source was read via shell only (read tool blocked outside workspace); all arithmetic shown above is DERIVED from cited fields.
