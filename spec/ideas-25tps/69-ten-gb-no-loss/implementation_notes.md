# Implementation notes — 69
- 2026-11-20 spec written. Baseline facts: spec 60 t5b (steady 14.36 GB, arena 8359 MiB/4187 slots, 15.64 tok/s);
  handover.md stage 8 (9200 MiB cap, 15.78 GiB peak). 10 GB user run not located (Q1).

## T2 arena sweep — measured (evidence/t2/sweep, harness bench/run69.py, table bench/table69.py)

Command (one model process at a time, via gpujob):
```
python3 spec/ideas-25tps/bench_common/gpujob.py 69-sweep --timeout 7200 -- python3 -u \
  spec/ideas-25tps/69-ten-gb-no-loss/bench/run69.py <out> 2 --scen tg4 \
  iso8300:SPLASH_EXPERT_ISOLATE_BLOCKS=1 shared4950:EXPM=4950M;SPLASH_EXPERT_ISOLATE_BLOCKS=0 ...
```
Production ENGINE_ENV is imported from `~/.kaplumba/bin/splash-chat`; the 2,730-slot
`SPLASH_EXPERT_SLOTS_BY_LAYER` table is popped unless `KEEP_SLOTS=1` (otherwise `--expert-memory` is a no-op).

| arm | expm | tgs med | rd/tok | hit% | MB/tok | idle GB | peak GB |
|---|---|---|---|---|---|---|---|
| iso8300 | 9200M (arena 8940 MiB, 4464 slots) | 15.3 / 15.6 | 103 | 75 | 255 | 14.83 | 15.57 |
| shared9200 | 9200M | 14.2 / 14.9 | 115 | 71 | 273 | 15.01 | 17.00 |
| shared8100 | 8100M | 12.6 / 12.9 | 140 | 64 | 323 | 13.86 | 15.36 |
| shared7000 | 7000M | 10.8 / 11.2 | 159 | 59 | 365 | 12.70 | 13.74 |
| shared6000 | 6000M | 9.6 / 10.2 | 183 | 52 | 415 | 11.63 | 12.30 |
| shared4950 | 4950M (arena 4738 MiB) | 9.5 / 9.9 | 195 | 51 | 452 | 10.43 | 11.48 |

Arena floors: isolated **7901 MiB**, shared **4711 MiB**. 3900M is refused in both modes, so the spec's
3 GiB arena point does not exist in this build (arena = expm − 260 MiB fixed).

### R8 answered: shared mode is NOT defective
Same arena, two modes: 14.2–14.9 (shared) vs 15.3–15.6 (isolated) → isolation is worth ~0.5 tok/s, not 5.
The 9.5 tok/s at 4950 is a capacity/miss effect, and the curve is smooth in arena size. Therefore the
A3 premise ("shared-mode defect") is wrong; R9's "isolate below 7.9 GiB" is unnecessary. **Use shared
mode for the 10 GB point** — it has no 7.9 GiB floor, and it costs only 0.5 tok/s.

### Root cause of the speed loss (the lever)
Decode wall and expert bytes/token are the same curve. Per token, from /status deltas:

| | iso8300 | shared4950 |
|---|---|---|
| expert reads/token | 103 | 196 |
| read bytes/token | 255 MB | 452 MB |
| SSD read rate at measured tg/s | 3.9 GB/s | 4.4 GB/s |
| `decode.host_steps.work_ms`/token | 45 ms | 81 ms |
| decode wall/token | 68 ms | 108 ms |
| routed experts/token | 412 | 412 (unchanged) |
| gpu_ms / wall_ms | 99.8% | 99.8% |

Both ends move ~4 GB/s of expert reads, so **the box is at the SSD ceiling and throughput ≈ 1/bytes-per-token**.
`model_timing.decode.total_gpu_ms/wall_ms = 99.8 %` at every arena size, and `host_steps.work_ms` equals the
wall, so C1's "GPU-busy vs wall" question is answered: the GPU ticket spans the load wait; the counter is not
an independent busy measure. Extra reads cost ~0.43 ms each of wall — consistent with bandwidth, not latency.

Consequence: at a fixed RAM budget, the only way to hold 15 tok/s is to cut **bytes read per token**
(raise hit%) or make each byte cheaper (page cache instead of F_NOCACHE). Both are budget levers, not
capacity levers. Non-arena footprint is 5.45 GB at every arena size measured.

## T1 ledger at 4950M (status_idle, evidence/t3/pcache/pc4950_1/result.json)
```
phys_footprint idle        10.43 GB (9.71 GiB)   peak 11.48 GB
memory_actual.current      10.079 GB
memory_actual.peak         10.626 GB
streamed_experts.arena      4.969 GB  2362 slots, 2.006 MiB/slot
streamed_experts.staging    0.220 GB
=> non-arena (footprint - arena - staging)  5.24 GB
```
Plan-side (memory_plan.budget, bytes): target_weights 9.065 GB, draft_weights 0.523, lane_state 0.276,
state_staging 0.119, shared_prefill 0.789, shared_decode 0.090, streamed_table 0.025, pipeline_reserve 0.268,
runtime_overhead_reserve 0.537, kv_capacity 11.287 (capacity only; actual KV is context-sized).
Non-arena at 4950 is therefore ≈ dense weights (~4.4 GB) + draft (0.5) + lane/state staging (0.4) + misc.
The 3 GiB arena point in the spec does not exist: arena floor is 4711 MiB (shared) / 7901 MiB (isolated).

## T3 page cache as L2 — NEGATIVE (evidence/t3/pcache)
`SPLASH_EXPERT_READ_CACHE=1 SPLASH_WEIGHT_SELECTIVE_CACHE_BYTES=unbounded` (WeightSource.cpp:84-127,
ExpertStore.cpp:386-391): every expert read, read-ahead included, goes through an F_RDAHEAD descriptor instead
of F_NOCACHE, so pages can survive in the OS file cache.

| arm | tgs med (2 reps) | vs sweep baseline |
|---|---|---|
| pc4950 | 9.43 / 9.26 | 9.48 / 9.70 → no gain |
| pc6000 | 10.02 / 9.79 | 9.79 / 9.56 → no gain |
| pc7000 | 10.76 / 10.92 | 10.83 / 10.96 → no gain |

System file-backed grew only ~0.2-0.5 GB, because the decode working set is ~250-450 MB *per token*; the cache
is thrashed long before a reuse interval, and macOS will not hold a multi-GB set for us. Do not pursue page-cache
tricks at this footprint. Note: the failed first attempt (`less than its smallest store, 7901 MiB`) was a shell
quoting bug — arm strings contain `;` and must be quoted, or bash splits them and the isolate override is lost.
