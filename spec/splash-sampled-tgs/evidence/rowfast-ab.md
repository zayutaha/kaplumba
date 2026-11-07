# SPLASH_EXPERT_LOAD_ROWFAST=1 A/B (ship env, cand-gpu4 binary)

## Exactness (fixed2, _SEED=42, 1024 tokens)
- Flag off: content sha256[:12] = 96b1babdabe7 (ex-off-1)
- Flag on (ROWFAST=1): content sha256[:12] = 96b1babdabe7 (ex-rf-1)
- Identical: YES. Raw out.sse bytes differ (non-content fields); the content hash is the comparison.
- Earlier sp-* outputs were not a valid comparison (sp-off-1 vs sp-off-2 hashes differ), so they were not reused.

## Speed (interleaved, decode tok/s from the done line)
| order | off (rfab-off-N) | on (rfab-on-N) |
|---|---|---|
| 1 | 14.25 | 14.29 |
| 2 | 14.29 | 13.95 |
| 3 | 14.05 | 14.22 |

- off: median 14.25, min 14.05, max 14.29
- on:  median 14.22, min 13.95, max 14.29
- Difference (on - off medians): -0.03 tok/s, inside the spread. No measurable gain.

## Notes
- Sampled-run hashes vary between off runs (fa6fa532, 59dcd1f0, 962cea21), so speed-run hashes are not an exactness signal; only fixed2+seed runs pin output.
- "Address already in use": 0 in all runs. No engine left running after any run.
- Memory gate was dropped per coordinator correction; swap delta per run was within -80..+118 MB.
