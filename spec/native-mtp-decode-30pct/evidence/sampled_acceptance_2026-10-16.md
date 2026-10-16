# Sampled MTP acceptance follow-up — 2026-10-16

Target: `~/.kaplumba/models/Gxma-repacked`; assistant:
`~/.omlx/models/mlx-community/gemma-4-31B-it-qat-assistant-4bit`.
Prompt: `Write a short story about a lost robot who finds its way home. Begin:`
Target sampler: temperature 1.0, top-k 64, top-p 0.95, seed 42. Every command
used the release `native_mtp_compare` diagnostic through `scripts/gpuq try --`.
No 8k run was made because the short-context gate remains below 95%.

| Target proposals K | Assistant temperature | Assistant top-p | Generated | Proposed | Accepted | Rate | Plain tok/s | MTP tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 1.0 | .95 | 40 | 62 | 17 | 27.42% | 12.48 | 6.92 |
| 3 | .1 | .95 | 40 | 63 | 17 | 26.98% | 12.52 | 7.21 |
| 1 | 1.0 | .95 | 40 | 23 | 15 | 65.22% | 12.33 | 6.59 |
| 1 | .1 | .95 | 40 | 22 | 17 | 77.27% | 12.38 | 8.08 |
| 1 | 0.0 | .95 | 40 | 22 | 17 | 77.27% | 12.46 | 8.19 |
| 1 | 0.0 | .95 | 256 | 168 | 87 | 51.79% | 14.39 | 7.61 |
| 1 | 1.0 | 1.0 | 40 | 23 | 15 | 65.22% | 12.45 | 6.79 |

The short 40-token results have high variance and are not a stable estimate. The
256-token K=1 run is the strongest sample so far: 87/168 = 51.79%, still far
below 95%. K=1 avoids the unverified-tail penalty, so increasing K cannot repair
the observed proposal mismatch. Assistant temperatures 0.0, 0.1, and 1.0 and
assistant top-p 0.95/1.0 did not approach 95%. The MTP diagnostic was slower
than plain decode in every reported run.

The initial common-random-number experiment produced 16/65 = 24.62% at K=3 and
matched the plain seeded output exactly. That is not the right sampled
speculation rule. It was replaced by p/q acceptance and normalized p-q residual
correction. Sampled output IDs are therefore expected to differ for a fixed
seed; the implemented rule preserves the target distribution instead.

Frozen one-step MLX assistant oracle, rerun after the mask correction:

```text
early:   GPU hidden/projection/logits max abs 0.0234375/0.026367188/0.03125
wrapped: GPU hidden/projection/logits max abs 0.03125/0.03125/0.03125
result:  1 passed, 0 failed
```

The p/q residual unit tests pass. Reversing the residual sign makes
`residual_distribution_has_exact_target_residual_mass` fail with two residual
tokens where one is expected; restoring the sign returns it to passing. This
proves the residual branch is exercised. It does not establish a 95% model
acceptance rate or end-to-end statistical parity. The installed assistant's
single-step outputs match the pinned MLX oracle within tolerance, while the
longer sampled acceptance remains well below the requested threshold. Evidence
does not identify a remaining one-step implementation defect that can explain
the gap.

Exact commands:

```bash
scripts/gpuq status
scripts/gpuq try -- /tmp/kaplumba-native-mtp-target/release/examples/native_mtp_compare \
  --temperature 1.0 --draft-temperature 0.0 --max-new-tokens 256 \
  --proposals 1 --seed 42 \
  --prompt 'Write a short story about a lost robot who finds its way home. Begin:'

scripts/gpuq status
scripts/gpuq try -- /tmp/kaplumba-native-mtp-target/release/deps/native_mtp_assistant-47800a60a55156bf \
  --ignored --nocapture
```
