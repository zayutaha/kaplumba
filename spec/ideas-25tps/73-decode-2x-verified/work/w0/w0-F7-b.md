**F7 — SSD and read path.** Path shorthand used below: `E=` `~/.kaplumba/dev/wt-59-t4i/runtime/`, `SC=` `~/.kaplumba/bin/splash-chat`, `T9=` `spec/ideas-25tps/69-ten-gb-no-loss/evidence/t9/tenGB/BASE_1/`, `I69=` `spec/ideas-25tps/69-ten-gb-no-loss/implementation_notes.md`.

| fact | value | label | source path:line |
|---|---|---|---|
| Shipped demand reader threads | `SPLASH_SSD_READERS=8` (confirmed live: "Shared SSD read pool: 8 readers") | MEASURED | `SC:31`; `T9/server.log:8` |
| Shipped read-ahead threads | `SPLASH_AHEAD_READERS=6` | MEASURED | `SC:31` |
| Engine default demand readers | `kSsdReaders=32`, env override 1..64 | MEASURED | `E/model/SsdReaders.hpp:58`; `E/model/SsdReaders.cpp:16-22` |
| Engine default ahead readers | `kAheadReaders=8`, env max 32 | MEASURED | `E/model/ExpertStore.cpp:294,2989` |
| Demand read size | grouped runs ≤ `kLoadStepBytes` = 4 MiB; split pieces default one (env cap 64 MiB) | MEASURED | `E/model/WeightImages.hpp:19`; `E/model/ExpertStore.cpp:2110,1766-1772` |
| Read-ahead piece size | ≤ `kAheadPieceBytes` = 1 MiB, one expert per group | MEASURED | `E/model/ExpertStore.cpp:293,2962` |
| Page alignment | `kPageBytes` = 16 KiB; audit: demand+ahead 16 KiB-aligned, only `readRepackRows` fallback unaligned | MEASURED | `E/model/ExpertStore.cpp:301`; `spec/splash-ssd-read-ceiling/tasks.md:15` |
| F_NOCACHE on weights | `SPLASH_WEIGHT_NOCACHE=1`; `WeightSource` sets F_NOCACHE on primary fd by default, F_RDAHEAD only when disabled | MEASURED | `SC:26`; `E/model/WeightSource.cpp:82-97` |
| F_NOCACHE on slot file / expert reads | `fcntl(F_NOCACHE)` on slot backing fd; expert reads choose cacheable vs nocache fd per read | MEASURED | `E/model/SlotFile.cpp:534`; `E/model/ExpertStore.cpp:1872-1911` |
| `SPLASH_EXPERT_READ_CACHE=1` | ships ON; routes *every* expert read (read-ahead included) through cacheable F_RDAHEAD descriptor so pages survive in OS file cache | MEASURED | `SC:35`; `E/model/ExpertStore.cpp:386-394,1874` |
| `SPLASH_WEIGHT_SELECTIVE_CACHE_BYTES=unbounded` | ships ON; every cacheable read stays on cacheable fd; kernel eviction decides what stays (no byte counter cap) | MEASURED | `SC:35`; `E/model/WeightSource.cpp:102-127,153-166` |
| Page-cache flag A/B (same 4950M/shared footprint) | +1.72 tok/s (A 9.14 → B 10.855); Cached Files 1.82/2.34 GB → 3.72/3.85 GB; footprint identical | MEASURED | `I69:107-115` |
| Staging → arena copy | GPU kernel `moe_expert_load`, not a CPU copy (`graph.add("moe_expert_load",{staging,arena,slots,sources})`) | MEASURED | `E/ops/MoE.cpp:704-710` |
| SSD ceiling, latest (72 T05, 39 GiB free, disk-kill) | rand2m F_NOCACHE 8thr median 6.47, 16thr 6.70, C-sweeper QD4 6.69 → across-method ~6.69 GB/s; all 17 samples ≤6.75 < 6.875 gate | MEASURED | `spec/ideas-25tps/72-sixteen-live-tests/implementation_notes.md:109-113`; `tasks.md:23-24` |
| SSD ceiling, @15GB (49 notes) | rand2m 8thr 5.56 / 16thr 6.94 GB/s; seq8m 8thr 6.61 / 16thr 6.86 GB/s | MEASURED @15GB | `spec/ideas-25tps/49-prefill-465-ttft-500/implementation_notes.md:61`; `evidence/t0/ssdbench.txt:1-6` |
| Older ceiling (disk 95% full) | raw ~4.8 GB/s max, 6 GB/s unreachable (one 6.36 reading was page-cache contaminated); 4 MiB reads 4.70 (1 reader) / 7.71 (64 thr) | MEASURED @15GB | `spec/splash-ssd-fill-gaps/spec.md:12-13`; `spec/ideas-25tps/67-decode-2x/discussion/00-fable-decode-answer.md:16` |
| Read-ceiling spec (fragmented vs repacked shard) | as-stored max 4.25, today's 3-read pattern 3.2-3.4; repacked fresh 5.1-5.9 (raw 6.6-6.8 transient), ≥2 MB reads | MEASURED | `spec/splash-ssd-read-ceiling/spec.md:43-49`; `implementation_notes.md:13-31` |
| Decode-time avg SSD rate at shipped arena size (4950M, shared, pre-page-cache-flags sweep) | 452 MB read/token, 196 expert reads/token, **4.4 GB/s**, 108 ms decode wall/token; gpu/wall 99.8% | MEASURED/DERIVED | `I69:37-47` |
| Decode-time busy % and effective GB/s | @15GB: 4.7 of 8 readers busy, effective 3.66 GB/s (2.27 with spec off); device idle 0.3% inside demand waits, 4.26 GB/s there (=ceiling), 92% busy over window | MEASURED @15GB | `spec/splash-ssd-stall-rootcause/evidence/report.md:16-27`; `spec/splash-ssd-fill-gaps/implementation_notes.md:17-26` |
| Demand-vs-ahead priority | one pool; a "now" batch (demand) runs ahead of every background batch; read-ahead only while no now-batch runs; `startScheduled` orders demand-first → earliest deadline → FIFO; speculative can't use demand reserve bytes | MEASURED | `E/model/SsdReaders.hpp:9-18,212-218`; `SsdReaders.cpp` `Priority` at `E/model/SsdReaders.hpp:63` |
| `SPLASH_EXPERT_DEFER_AHEAD_WAIT=1` | ships ON: start demand reads first, wait for in-flight ahead pieces afterwards (before GPU use); unstarted speculative pieces cancelled on routing | MEASURED | `SC:32`; `E/model/ExpertStore.cpp:1994-1997,2012-2031` |
| `SPLASH_EXPERT_EARLY_AHEAD=1` | ships ON: start next block's predicted reads while this block's demand reads run (two blocks in flight) | MEASURED | `SC:30`; `E/model/ExpertStore.cpp:1076-1082,3452-3463` |
| `SPLASH_EXPERT_PREFETCH_LIMIT` | ships 10 (default 6, max 16) | MEASURED | `SC:30`; `E/model/ExpertStore.cpp:2146` |

Notes:
1. Ceiling conflict: older notes say ~4.8 GB/s and "6 GB/s unreachable" (disk 95% full); newer 72 T05 (39 GiB free) gets ~6.7 GB/s. 72 T05 explicitly says the 4.8 line was not reproduced and resolves it as layout/free-space dependent — use ~6.7 for this box today, but note it is below the 6.875 gate.
2. Spec 73 forbids growing Cached Files as a hidden cache, yet the shipped config has both page-cache flags ON and the A/B grew Cached Files ~1.9 GB for +1.72 tok/s. "Today's" Cached Files already include this; coordinator must decide whether the restriction means "no further growth" — real conflict.
3. No single decode-time GB/s/busy% figure for the exact final 12.19 config (flags on) was found (NOT FOUND). The 4.4 GB/s is from the 4950M sweep point *before* the flags; the 3.66/4.26/92% numbers are @15GB.
4. `T9/result.json` decode read counters (aggregate snapshot, not per-token): `decode.read_bytes` 2,544,271,360; demand 1,161,232,384; prefetch 1,383,038,976; ahead useful 1,061,830,656 / unused 321,208,320 (`:633-655`); read-pipeline source 34,968,420,352 (`:704`).
5. Binary actually launched is `~/.kaplumba/bin/stack/splash` (wt-stack build, `SC:18,73`), while WORKER-RULES names wt-59-t4i as the shipped tree; the two flags are compiled into the wt-59-t4i build (`I69:285-286`), which is why the source citations use that tree.
6. F_NOCACHE does not bypass already-resident pages (sanity re-read of cached region gave 122 GB/s) — `spec/splash-ssd-read-ceiling/implementation_notes.md:10`; page-cache defeat needs 16 KiB alignment + mincore.
