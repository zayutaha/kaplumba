# T113 — Dual-sign post-attention transform A/B

Benchmark details reported from this M4 Pro run set:

- Model: `~/.kaplumba/models/Gxma-repacked`
- Prompt: `Tell me a detailed story about an adventurous astronomer.`
- Generation: 64 new tokens, temperature 0, `--metrics`
- Invocation: `scripts/gpuq try -- ./target/release/kaplumba ...`
- Order: baseline, candidate, baseline, candidate, baseline, candidate

| Sample | Route | decode tok/s |
|---:|---|---:|
| 1 | baseline | 15.580 |
| 2 | candidate | 15.638 |
| 3 | baseline | 15.484 |
| 4 | candidate | 15.801 |
| 5 | baseline | 15.703 |
| 6 | candidate | 15.801 |

Baseline median: 15.580 tok/s. Candidate median: 15.801 tok/s. Median gain:
+0.221 tok/s (+1.42%). The candidate generated bit-identical 64-token output
against baseline in all runs. Reported locked bytes: 12,046,221,312; no swap
inflation or memory leak was reported.

The candidate is now default-on. Set `KAPLUMBA_NO_POST_ATTN_DUAL_TRANSFORM`
to use the baseline path. This result is a sustained improvement, but remains
below the 18.0 tok/s objective. Raw command output was supplied by the user in
the active session; complete metrics JSON was not attached to the repository.
