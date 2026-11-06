# SPLASH_DEMAND_PIECE_BYTES A/B (cand17, shipping config, 1024 tok, seed 42)

Config: SPLASH_DRAFT_MATCH_SAMPLER=1 SPLASH_VERIFY_SEQUENTIAL_SAMPLED=1 SPLASH_KEEP_LANE=1 SPLASH_IDLE_REPLAY=1
Binary: ~/.kaplumba/bin/cand17/splash-engine. Harness: ~/.kaplumba/scratch/bogus0/samp_run.sh (driver scripts in ~/.kaplumba/scratch/demand-pieces-ab/).
Arms: A = unset (0, no split); B = 524288 B; C = 262144 B.

## 1. Exactness (SPLASH_VERIFY_ROWS=fixed2, seed 42)
- A (ex-A, rerun 18:07): output hash 96b1babdabe7
- B (ex-B, 17:47): output hash 96b1babdabe7
- Identical. (First ex-A attempt, 17:47, is void: port 18811 was held by another tester's engine, so its request and status calls went to that server. Not used.)

## 2. Speed (tok/s, decode, interleaved; contaminated/failed runs excluded)
| arm | runs (tok/s) | median | min | max |
|---|---|---|---|---|
| A unset | 14.3 (1r), 14.3 (2r), 14.3 (3) | 14.3 | 14.3 | 14.3 |
| B 524288 | 14.1 (1r), 14.3 (2), 14.5 (3) | 14.3 | 14.1 | 14.5 |
| C 262144 | 14.0 (1), 13.7 (2), 14.2 (3) | 14.0 | 13.7 | 14.2 |

Excluded:
- sp-A-1 (8.9 tok/s): contaminated, swap delta 23317 MB from an unrelated Python job (coordinator confirmed).
- sp-B-1 (original): contaminated (started 17:52:29 inside the swap episode) and the run failed (no status files). Replaced by sp-B-1r.
- sp-A-2 (original): engine died mid-run ("native protocol reached EOF"), no status files. Replaced by sp-A-2r.
- Swap stayed at 2.1-2.7 GB for all clean runs (under the 6 GB limit). Free physical memory was 14 GB at each run start except sp-A-2 (7.6 GB after the prior run).

## 3. Decode read timing (ms per demand batch)
Computed as the delta of streamed_experts.decode.reader_timing elapsed_ns / batches between status-before and status-after. Cumulative (after-only) values agree to within 0.002 ms.

| arm | run | batches | ms/batch |
|---|---|---|---|
| A | 1r | 25824 | 1.649 |
| A | 2r | 26640 | 1.563 |
| A | 3 | 26304 | 1.599 |
| B | 1r | 27168 | 1.563 |
| B | 2 | 26256 | 1.621 |
| B | 3 | 26496 | 1.537 |
| C | 1 | 26976 | 1.602 |
| C | 2 | 26592 | 1.664 |
| C | 3 | 26736 | 1.583 |

Medians: A 1.599, B 1.563, C 1.602 ms/batch. Spread within each arm is about 0.1 ms, so there is no consistent read-latency change.

## Verdict
- Exact: output is identical with and without the split (fixed2, seed 42).
- Speed: no gain. B's median equals A (14.3). C's median is 14.0, about 2% lower, with a min of 13.7. Read timing per batch is flat within noise.
- Recommendation: keep the default (0, no split). Do not ship either piece size.
