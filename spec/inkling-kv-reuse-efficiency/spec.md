# Goal
Reduce actual unified RAM occupied by Inkling's KV cache at equal conversation length and answer quality. Measure both while generating and after a turn finishes.

## Basis for investment
An idle live snapshot showed 2,302,672,896 allocated KV bytes (2.14 GiB), zero active pages, 627 cached pages and 39 free slots. The engine reported 132,120,576 bytes reclaimable. That is a concrete first target. Cached pages can still be valuable. The entire 2.14 GiB is not waste. Window trimming already operates: 288 cached pages were full and 339 slim. Full and slim storage costs are 6 MiB and 1 MiB per 32 tokens respectively. Every legitimately convertible full page therefore saves 5 MiB of payload before extent rounding.

## Requirements
1. At ready, during prefill, during decode, at end of turn and after idle, report KV allocated bytes, live payload, full/slim cached payload, free slots, fragmentation, backing shared by branches and transient peak during compaction. Separate KV from expert memory, resume state, scratch, OS compression and disk. Measure at 8,192, 32,768 and near 65,536 total tokens including generation.
2. First return empty or provably redundant storage. Investigate exactly which leases and resume points require full local-attention pages after a turn. Retain each byte needed for any supported exact continuation. Preserve global-attention history. Count actual backing returned, including temporary source/destination overlap.
3. Preserve BF16 values, context length, model settings, greedy output IDs and sampled distribution. No quantization, shortened windows, extra disk spill, blanket cache flush or shifting memory costs to weights, disk or another process.
4. Record absolute MiB and percentage savings separately for peak and retained memory. Report bytes per token for a single growing chat and additional bytes for a shared-prefix branch. Report latency as a regression guard only.

## Acceptance and decision
First prototype only a mechanism whose observed reclaimable backing reaches 108 MiB (one full extent) on a representative workload. Require five interleaved baseline/candidate pairs. At the same phase, candidate must return at least 108 MiB of KV backing and reduce median engine physical footprint beyond baseline spread; disclose active, idle and peak separately. Reject a peak increase or repeatable slowdown beyond baseline spread, extra disk I/O, or changed output. If only idle memory improves, label the result idle-only. If measurement shows required exact payload dominates, publish the lower bound and stop.

## Open questions for measurement
How much reclaimable backing survives normal idle maintenance? How many full pages are required by distinct resume windows versus stale leases? The snapshot cannot answer either.
