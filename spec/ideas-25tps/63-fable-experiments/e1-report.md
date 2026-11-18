# E1: cold-slot paste5k byte and critical-path ledger

## Result

All values use decimal GB. Run 1 was **not a verified cold-cache run**: `/usr/sbin/purge` returned `Unable to purge disk buffers: Operation not permitted`. Run 2 followed run 1 immediately and is the page-cache-warm attempt. The process-level physical-read counter was almost unchanged, so this host did not show measurable warm-cache relief.

| Run | Cache state | Prompt tokens | Prefill to first token | `ri_diskio_bytesread` delta | Effective physical-read throughput | Expert slot loads | Slot payload (derived) | Expert GPU wait |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | purge denied; not verified cold | 4,788 | 12,258.3 ms | 46.353 GB | 3.781 GB/s | 20,798 | 43.052 GB | 687.6 ms (5.61%) |
| 2 | immediately back-to-back warm attempt | 4,788 | 12,271.8 ms | 46.320 GB | 3.775 GB/s | 20,798 | 43.052 GB | 697.8 ms (5.69%) |
| Median | | | 12,265.0 ms | 46.337 GB | 3.778 GB/s | 20,798 | 43.052 GB | 692.7 ms (5.65%) |

`ri_diskio_bytesread` was sampled with `proc_pid_rusage(..., RUSAGE_INFO_V4, ...)` at request start and first token. The effective throughput divides this physical delta by that elapsed prefill window; it is not an isolated SSD benchmark. The per-layer file-read ledger sums to 45.537 GB and 45.504 GB for runs 1 and 2. The slot payload is derived from 20,798 loaded slots × 2.07 MB/expert (spec estimate). Exact page-cache-hit bytes are not exposed by these counters. The read-request/physical-read discrepancy is not a defensible cache-hit total because file alignment, speculative reads, and other process reads are not separately attributable.

The request-window ledger has 512 layer load events, 66,080 expert read events in run 1 and 66,034 in run 2, across 48 layers. Per-layer slot payload and read bytes, load issue/complete timestamps, GPU boundaries, and wait/compute intervals are in the CSVs. Most layers account for about 0.77–0.98 GB of slot payload; layer 47 is the tail (25 slots, 0.052 GB). Load-boundary GPU compute intervals sum to 10.935 s and 10.938 s; valid ExpertStore host-step GPU gaps sum to 687.6 ms and 697.8 ms. Compute plus attributed load wait is 94.8% of request-to-first-token time in each run; the remaining ~636 ms is not assigned by this ledger. Ten host-step timings per run had invalid GPU timestamps; 500 intervals have paired GPU start/end boundaries.

Pool traces show 48 shrink events during each measured request (one per pool, with before/after slot counts in `run*-pool-events.csv`); no grow occurred before first token. Across each full server lifecycle, 96 shrink and 96 grow events include startup warmup and post-request restoration. The request-window per-layer byte/time sums are close to the totals: expert read requests are within 1.8% of process physical reads, derived slot payload within 7.2%, and measured compute plus expert-load wait within 5.2% of prefill elapsed. Per-layer physical disk bytes cannot be summed because `ri_diskio_bytesread` is process-wide and not layer-attributed.

The broader `SPLASH_LOAD_TRACE` `prefill_chunk_expert_wait` field sums to 5.42 s (run 1) and 5.42 s (run 2). It is `CommandTiming.hostSeconds` across command host steps, not an ExpertStore-only attribution; the layer-resolved ExpertStore host-step ledger is the 688/698 ms figure above.

## Verdict

**Compute-bound in the measured prefill path:** the layer-resolved GPU compute intervals total about 10.94 s, versus about 0.69 s of explicitly attributed GPU wait for expert loads. However, the physical byte gate independently fails for 800 tok/s: 46.337 GB exceeds Fable’s 41 GB limit. At 7 GB/s those bytes require 6.62 s, while 4,788 tokens at 800 tok/s allow 5.985 s even with zero compute or other work. Thus E1 rejects 800 tok/s on SSD bytes alone, despite compute dominating this observed 12.27 s prefill.

## Identity and commands

Flag-off paste5k MD5 matches the spec 58 identity: `47452f3071195907d4b76af5ab70ec7e` (yes). Both instrumented runs produced the same MD5. The build succeeded.

```sh
python3 /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py wt-63a --timeout 3600 -- make -j8 BUILD=build-wt-63a build-wt-63a/splash build-wt-63a/splash.metallib > /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/63-fable-experiments/evidence/e1/build-gpujob.log 2>&1
python3 /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py wt-63a --timeout 3600 -- env SPLASH_E1_LEDGER=0 /Users/zayaantaha/.kaplumba/splash-runtime/.venv/bin/python /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/63-fable-experiments/evidence/e1/harness.py off off > /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/63-fable-experiments/evidence/e1/off-gpujob.log 2>&1
python3 /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py wt-63a --timeout 3600 -- /usr/sbin/purge > /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/63-fable-experiments/evidence/e1/purge.log 2>&1
python3 /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py wt-63a --timeout 3600 -- env SPLASH_E1_LEDGER=1 /Users/zayaantaha/.kaplumba/splash-runtime/.venv/bin/python /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/63-fable-experiments/evidence/e1/harness.py trace run1 > /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/63-fable-experiments/evidence/e1/run1-gpujob.log 2>&1
python3 /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py wt-63a --timeout 3600 -- env SPLASH_E1_LEDGER=1 /Users/zayaantaha/.kaplumba/splash-runtime/.venv/bin/python /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/63-fable-experiments/evidence/e1/harness.py trace run2 > /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/63-fable-experiments/evidence/e1/run2-gpujob.log 2>&1
```

The purge command failed with `Unable to purge disk buffers: Operation not permitted`; the full output is preserved in `evidence/e1/purge.log`. Build, GPU job, per-layer and raw server logs, result JSON, ledger JSON/CSV, and the adapted harness are under `evidence/e1/`.
