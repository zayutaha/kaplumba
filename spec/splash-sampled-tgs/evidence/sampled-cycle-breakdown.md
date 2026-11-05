# Sampled decode cycle breakdown (bogus0 runs, read-only)

Runs in /Users/zayaantaha/.kaplumba/scratch/bogus0/. Numbers are after-minus-before deltas, decode only (1024 tokens each). Field semantics come from /private/tmp/splash-t8a-coldscore (runtime/engine/Status.cpp, runtime/model/ExpertStoreStats.hpp, runtime/metal/MetalBackend.hpp/.mm).

## Per-cycle budget (ms unless noted)

| | c1_1 fixed1 | c2_2 fixed2 | c3m_2 fixed3+draft | sA_2 all-8 | s2_2 fixed2 repeat |
|---|---|---|---|---|---|
| cycles (scheduler.decode_batches) | 1023 | 613 | 487 | 443 | 613 |
| tok/cycle | 1.00 | 1.67 | 2.10 | 2.31 | 1.67 |
| wall/cycle (decode_wall_ms) | 90.2 | 124.9 | 153.2 | 271.2 | 125.0 |
| host-wait window (total_host_wait_ms) | 49.9 | 79.0 | 103.7 | 196.4 | 80.3 |
|   reader work (host_steps.work_ms) | 43.9 | 72.9 | 97.6 | 190.0 | 74.1 |
|   pickup + resume (host_steps.pickup/resume_ms) | 4.6 | 4.6 | 4.5 | 4.3 | 4.5 |
| outside host window (wall minus host_wait) | 40.3 | 45.9 | 49.5 | 74.8 | 44.7 |
|   GPU compute (total_gpu_ms minus total_host_spin_gpu_ms) | 7.0 | 6.8 | 6.5 | 7.4 | 6.6 |
|   unattributed (caveat 1) | 33.3 | 39.1 | 43.0 | 67.4 | 38.1 |
| bytes read per token (MB) | 296 | 281 | 289 | 482 | 281 |
| achieved GB/s (read_bytes / decode wall) | 3.28 | 3.76 | 3.97 | 4.11 | 3.75 |
| % of 4.6 GB/s | 71 | 82 | 86 | 89 | 81 |
| tok/s (decode_tokens_per_second) | 11.10 | 13.37 | 13.72 | 8.52 | 13.36 |
| SSD-only ceiling at 4.6 GB/s (tok/s) | 15.6 | 16.4 | 15.9 | 9.5 | 16.4 |

Identity: tok/s = achieved GB/s / bytes-per-token. Decode speed is set by bytes read per token and how busy the SSD stays.

## Expert reads (decode, c1 / c2 / c3m / sA)

- routed per token: 480 / 463 / 500 / 934. Misses (read) per token: 86.8 / 94.1 / 103.1 / 189.1.
- Ahead issued per cycle (read_ahead): 91 / 125 / 146 / 206. Ahead landed and used per cycle (prefetched): 37 / 59 / 72 / 106.
- Ahead landed/issued: 41% / 47% / 50% / 51%. Misses not prefetched (on demand): 57% / 63% / 67% / 76%.
- Misses predicted but late (correct_but_late_predictions): 26% / 28% / 28% / 24% of misses.
- Ahead bytes unused (prefetch_unused_bytes / prefetch_read_bytes): 60% / 54% / 51% / 49%.
- c2 bytes per cycle: demand 198 MB, ahead 272 MB (useful 125 MB, unused 146 MB). Total decode read 287.6 GB. iostat decode window is 288.7 GB, within 0.4%, so read_bytes is device traffic and the page cache is not hiding reads.

## SSD (iostat disk0, 1 s samples)

Decode window = last round(decode_wall) seconds of each iostat.txt, assumed to end at run end. The MB/s column is read+write, MiB-based.
- c2_2: median 3582 MiB/s (3.76 GB/s), p10 3288, max 4233. All 77 decode seconds are above 1000 MiB/s.
- sA_2: median 4114 MiB/s (4.31 GB/s, 94% of 4.6). c1 3156, c3m 3789, s2 3591 MiB/s.

## Timing fields used (deltas)

- metrics.decode_wall_ms; metrics.decode_cycle_ms (adds about 0.7 ms/cycle of host bookkeeping).
- model_timing.decode.total_gpu_ms: GPU timeline of decode command buffers, about equal to wall.
- model_timing.decode.total_host_spin_gpu_ms: GPU time in host_step_wait busy-spin buffers. The source says this is not useful compute (MetalBackend.hpp:296).
- model_timing.decode.total_host_wait_ms: GPU work blocked on host expert-load steps (MetalBackend.mm report()).
- streamed_experts.decode.host_steps.{pickup,work,resume}_ms.total: per host step (48 per cycle). work is the host read round trip, i.e. the SSD wait. Demand reader elapsed_ns (44.1 s) is close to work total (44.7 s).
- streamed_experts.decode.reader_timing.{elapsed_ns,queued_task_ns,service_task_ns}: demand reader pool.
- streamed_experts.decode.read_ahead_timing.speculative.*: ahead reader pool. Its elapsed_ns (78.5 s) overlaps compute.
- streamed_experts.decode.{routed,resident_hits,read,prefetched,read_ahead,correct_but_late_predictions,compute_ready_hits,source_ready_hits}: read = routed minus resident; prefetched = misses an ahead read landed for; read_ahead = issued ahead.
- streamed_experts.decode.{read_bytes,demand_read_bytes,prefetch_read_bytes,prefetch_useful_bytes,prefetch_unused_bytes}: demand plus prefetch equals read_bytes exactly.
- expert_cache_status.read_pipeline.deadline_misses and streamed_table.prefetch_dropped_rows: 592 in c2, 0 in c1/c3m/s2, 207 in sA.
- Unusable (zero or invalid): exposed_gap_ns, physical_read_bytes, causal_read_bytes, in_flight_bytes.

## Conclusions for fixed2 (c2_2)

1. Exposed SSD wait is 58% (reader elapsed 72.0 of 124.9 ms) to 63% (host window 79.0 ms) of the cycle. Compute is about 6.8 ms.
2. Perfect-overlap ceiling: 281 MB/token at 4.6 GB/s gives a 102 ms/cycle SSD floor, so 16.4 tok/s (+23%). Overlap alone cannot exceed that.
3. The SSD is not saturated: 82% of 4.6 GB/s, and iostat agrees. It is busy every decode second. sA_2 reaches 94%.
4. Wasted ahead bytes are 146 MB/cycle (31% of bytes). Halving them gives about 19.4 tok/s as a bound. Demand misses are the other 198 MB/cycle.
5. Predictions are right but late: 28% of misses were predicted late, and 47% of ahead experts were used.

## Caveats

1. The budget does not close. gpu minus spin gives 6.8 ms of compute, but wall minus host_wait is 45.9 ms. The 39 ms gap is spin time beyond the host-window timestamps (about 0.8 ms per host step). No field attributes it.
2. The 4.6 GB/s peak is taken from the brief and was not re-measured.
3. iostat alignment is inferred from run length, and iostat includes writes (small, per the 0.4% match).
4. c2_2 and s2_2 agree to 0.1% in tok/s. This is a repeat, not a spread measurement.
