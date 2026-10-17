# T115 — Q/K/V norm-transform fusion benchmark

Measured on the M4 Pro via `scripts/gpuq try --`, 64 generated tokens, greedy
decode, model `~/.kaplumba/models/Gxma-repacked`, prompt:

> Tell me a detailed story about an adventurous astronomer.

| Run | Route | Sustained tok/s |
|---:|---|---:|
| 1 | Baseline | 15.825 |
| 2 | Candidate | 15.890 |
| 3 | Baseline | 15.781 |
| 4 | Candidate | 15.870 |
| 5 | Baseline | 15.798 |
| 6 | Candidate | 15.931 |

Baseline median: **15.798 tok/s**. Candidate median: **15.890 tok/s**. Median
gain: **+0.092 tok/s (+0.58%)**. Candidate peak in these runs: **15.931 tok/s**.
All generated text was reported bit-identical across all 64 tokens. No memory
leaks or swap growth were reported. Measurements and parity are user-supplied;
raw CLI output was not attached to this workspace.

The combined T112+T114 fusion result improves the T113 baseline median from
15.580 to 15.890 tok/s (**+0.310 tok/s**). This positive gain does not reach the
18.0 tok/s objective. T115 promotes the candidate to default and adds
`KAPLUMBA_NO_QKV_MULTI_TRANSFORM` as an opt-out for A/B comparison.
