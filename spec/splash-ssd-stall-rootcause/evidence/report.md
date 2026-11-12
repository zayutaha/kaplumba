# SSD stall root cause: report (splash-ssd-stall-rootcause)

## Summary in plain words
The chat model waits for expert weights from the SSD about half the time it is generating. The disk can deliver about 4.4 GB/s on this file, but the engine only gets 3.6 GB/s on average while speculative reads are on, and 2.3 GB/s when they are off. The disk is not the only limit: the engine leaves gaps between bursts of reads. Adding reader threads does nothing. Speculative reads help a little (+5.4%) by filling those gaps, and they waste 54% of their bytes.

## Timeline of one decode cycle (stack config, 1024 tokens)
    cycle 123 ms  (1.75 tokens per cycle)
    [GPU+CPU work 57 ms][ wait for layer experts 66 ms ]
    per layer (48 per cycle):
      [issue ~5.6 reads, 4.0 MB][ wait ~1.4 ms ][compute]
    disk ceiling 4.4 GB/s  ->  4.0 MB needs ~0.9 ms of disk time, the rest is queueing and gaps

## Numbers (sampled prose, 1024 tokens, seed 42, one run each, stack config unless noted)
| run | tok/s | wall/cycle | demand wait per cycle | per layer | effective GB/s | spec unused |
|---|---|---|---|---|---|---|
| readers 8 (baseline c_1) | 14.16 | 123 ms | 66.5 ms (54%) | 1.39 ms | 3.66 | 54% |
| readers 4 | 14.14 | 128 ms | 66.8 ms (52%) | 1.39 ms | 3.61 | 55% |
| readers 16 | 13.68 | 130 ms | 68.5 ms (53%) | 1.43 ms | 3.52 | 54% |
| speculative off | 13.39 | 134 ms | 77.2 ms (58%) | 1.61 ms | 2.27 | n/a |

Raw disk ceiling on the current packed file (ssdbench, F_NOCACHE, 10 s each, lockf-serialized): 512 KB reads, 4.30-4.37 GB/s at QD 4/8/16/32. 1 MB reads, 4.56-4.59 GB/s at QD 4/8/16/32. Flat in QD, so the device saturates at QD 4.

Single-run noise: the spread from earlier sessions is about 0.5 tok/s, so tok/s differences between the first three rows are not significant. Reader count changed the per-read service time (0.67 / 1.09 / 1.54 ms for 4 / 8 / 16 readers) but not the wait per layer.

## Questions
- Q1 timeline: above. Demand waits are 54% of cycle time.
- Q2 bandwidth gap: effective 3.66 GB/s vs 4.4-4.6 GB/s ceiling (80%). With speculation off, 2.27 GB/s (50%). Reads in flight average 4.7 of 8 readers. Per-read latency p50/p99 not measured (no per-read timestamps; trace flag not built).
- Q3 lateness: 23,630 of 88,906 demand loads (27%) were correct predictions that arrived late. Miss share not separated further in this pass.
- Q4 waste: 82 GB of 153 GB speculative bytes unused (54%). Queue wait for speculative reads is 1.45 ms vs 0.84 ms for demand, so speculative reads are queued at least as much as demand reads. Head-of-line blocking is not proven here because demand and speculative tasks have separate counters only in aggregate.
- Q5 interference: reader count does not matter (table). Thermal, page cache and unified-memory contention not measured in this pass.
- Q6 reconcile: defrag 2x raw did not help because the engine is not limited by raw disk speed alone. The gap is idle time between layer bursts. Cutting bytes by 27% gave +4% because speculative bytes were also filling those gaps.

## Hypothesis test
- H1 "serial per-layer latency chain": PARTLY REJECTED. Wait per layer is 1.39 ms at 4, 8 and 16 readers, while per-read service time changes 2.3x. So it is not per-read latency alone. The aggregate rate sets the wait.
- H2 "aggregate rate with idle gaps": SUPPORTED. Speculation on: 3.6 GB/s. Off: 2.3 GB/s. Disk ceiling 4.4 GB/s.
- H3 "reader count is the lever": REJECTED. No gain at 4 or 16 readers.

## Ranked fixes (estimated gain, not yet measured)
1. Keep the disk busy between layer bursts: submit the next layer's likely reads earlier so the queue never drains. Target 3.6 -> 4.2 GB/s. Estimate +8-10% tok/s (cycle 123 -> ~112 ms). Largest lever; untested.
2. Cut demand bytes per token (109 MB demand per token). Each 10% cut is about -6 ms per cycle, about +5% tok/s. Routes through better residency or cache policy; prior ledger items were mostly killed.
3. Waste: halve the 54% speculative waste. Estimated 0 to +3%, because waste currently fills gaps. Risky; speculation off already costs 5.4%.
4. Reader count tuning: no gain. Killed.
5. Speculation off: -5.4%. Keep it on.

## Ledger entries (for scratch/research/agy/tried-ledger.md, to be appended)
- 2026-11-12 SSD reader count 4 and 16 (stack config, one run each): no gain (14.14 / 13.68 vs 14.16). KILLED.
- 2026-11-12 Speculative reads off (SPLASH_EXPERT_READ_AHEAD=off): -5.4% (13.39 vs 14.16). Speculation is net positive; KEEP.
- 2026-11-12 Raw disk ceiling on current packed experts.bin: 4.3-4.6 GB/s, flat in QD 4-32. The older 2.6-2.9 GB/s table (r20) was fragmented-era. The 6.3-6.55 GB/s figure in spec.md is not reproduced here.
- 2026-11-12 Serial per-layer latency chain as sole cause: REJECTED (aggregate rate and gaps dominate).

## Open items
- Per-read timestamp trace (SPLASH_SSD_TRACE, T2) was not built. Needed for per-read p50/p99 and exact gap measurement.
- Only one run per config. Spread not measured.
- Fix 1 needs an engine change, which is outside this research spec.
