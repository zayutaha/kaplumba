# Expert cache cap screen — 2026-11-28

One Splash model process at a time. Each screen used 256 generated tokens,
temperature 1, top-p 1, top-k 50, Thinking on/high, and the same model/build,
17 GiB process limit, 17,408 context, BF16 KV, verify-rows auto, concurrency 1,
and disabled chat-state disk cache. Only `--expert-memory` changed. Measurements
are one-seed screens, not a substitute for the full acceptance matrix.

## Results

| Expert cache | Prose 55-token prompt | Code 59-token prompt | Cold 7,892-token prompt | Cached 7,920-token follow-up | Ready `/status` footprint current / peak |
|---:|---:|---:|---:|---:|---:|
| 8 GiB baseline | 58.9 tok/s | 54.8 tok/s | ~49 tok/s (different cold-prompt run) | 57.8 tok/s at 8,167 tokens | 13.72 / 15.26 GB after the full baseline suite |
| 7 GiB | 45.2 tok/s | 47.9 tok/s | 44.9 tok/s | 49.2 tok/s; reused 7,872 tokens | 11.86 / 12.20 GB before screen |
| 6 GiB | 39.2 tok/s | 36.4 tok/s | 37.9 tok/s | 44.6 tok/s; reused 7,872 tokens | 10.76 / 11.09 GB before screen |

The 8 GiB baseline used the same short prose/code prompts and seed 1. Its 8K
follow-up had 8,167 prompt tokens, while the candidate follow-ups had 7,920, so
the 8K decode comparison is directional rather than exact. The candidate cold
prefill size is 7,892 tokens. All three tested settings retain exact weights
and BF16 KV (`quantization: none`); target model, layout, and build hashes were
unchanged.

The Splash startup logs reported 2,236 resident expert slots out of 3,072 at
7 GiB (6,696 MiB slot floor; 7,166 MiB store) and 1,900/3,072 at 6 GiB
(5,657 MiB slot floor; 6,127 MiB store). Cache reuse was visible in prompt
progress as 7,872 cached tokens on the follow-ups. Per-run expert hit-rate
counters were not exposed in the captured status/log output.

## Decision

Both lower caps lost decode speed by a large margin while saving about 1.1 GB
(7 GiB) or 2.2 GB (6 GiB) of ready-process footprint versus the newly restored
8 GiB startup snapshot. The 6 GiB setting was slower than 7 GiB on all four
samples. Stop the sweep here: smaller caps would further reduce resident slots
and are disqualified by the no-regression target. There is no acceptable
lower-memory candidate from this experiment.

This does not meet the active 100 tok/s decode or 1,000 tok/s prefill goals.
Per-process startup snapshots are reported separately from the earlier fully
loaded benchmark footprint and should not be mistaken for a matched peak-RSS
acceptance measurement.
