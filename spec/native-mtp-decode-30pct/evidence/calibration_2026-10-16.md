# Target calibration follow-up — 2026-10-16

## Data export and integrity

The Rust exporter loaded the fixed `Gxma-repacked` target and installed
`gemma-4-31B-it-qat-assistant-4bit` through `scripts/gpuq try`. It generated
KCAL2 paired records at target temperature 1.0, top-k 64, top-p 0.95, using
target-sampled continuations. The prompt file contains 66 prompts: IDs 0–31
train, IDs 32–65 held out. It wrote 6,268 rows: 3,004 train and 3,264 held out.
Each record includes prompt/position, pending and target-sampled token IDs, the
assistant 1024-wide final-normalized feature, and assistant logits over the
union of target/assistant raw top-256 tokens with exact target top-k/top-p
probabilities. No full-vocabulary logits or corpus-next labels are stored.

The KCAL2 reader validated all 6,268 real rows, including contiguous
per-prompt positions, target-generated token chain, target sample membership
in the paired distribution, candidate uniqueness, finite values and
normalization. Four deliberate corruptions (truncated record, broken token
chain, unsupported sampled token, invalid magic) were rejected. A separate
128-row real export passed before the full data run.

Prompt SHA-256: `0ab11cd3d79063452a242d5bb38093f049d7dab5a31bfe7c772f4cfcba303e7c`

Dataset SHA-256: `25ec8bfc4f4909085b3a84dda84fb9e9763164d3a381d9d4b2ea0d7143a2f1b0`

Dataset path: `/tmp/mtp-calibration-large-kcal2.bin`; scratch trainer:
`/tmp/train_native_mtp_calibration.py`; MLX 0.32.0. Calibration artifacts
remain outside the repository in `~/.kaplumba/drafters/`; neither base
checkpoint was modified.

## Held-out calibration results

The score is same-seed categorical agreement, using each row's target and
assistant distributions after the required temperature/top-k/top-p filter.
Each model is selected on the 3,264 held-out rows; training loss is not used as
the success metric.

| Adapter | Held-out score | Initial score | Result |
|---|---:|---:|---|
| rank 16 linear + token bias, 2,000 steps | 65.12% | 64.48% | small improvement |
| rank 64 linear + token bias, 3,000 steps | 65.81% | 64.48% | best tested |
| rank 256 linear + token bias, 3,000 steps | 64.78% | 64.48% | no material gain |
| rank 512 linear + token bias, 2,500 steps | 64.48% | 64.48% | no gain |
| rank 64 GELU + token bias, 3,000 steps | 65.30% | 64.48% | below best linear |

An in-sample diagnostic for rank 256 reached 83.47% on training rows at step
2,500 while held-out agreement was 64.51%; its best held-out checkpoint reached
64.90%. The gap shows that increasing this adapter's capacity overfits rather
than approaching the 95% requirement.

An unadapted distribution-overlap diagnostic averaged 66.66% maximal-coupling
overlap and 64.48% same-seed agreement. The best trained adapter reached
65.81% same-seed agreement. This does not meet the 95% gate and is not an
end-to-end MTP acceptance result. The adapter has not been wired into decode.
No 8k run was made.

## Commands

```bash
scripts/gpuq status
scripts/gpuq try -- /tmp/kaplumba-native-mtp-target/release/examples/native_mtp_calibration_export \
  --prompts /tmp/mtp-calibration-prompts-large.txt \
  --output /tmp/mtp-calibration-large-kcal2.bin \
  --train-prompts 32 --tokens-per-prompt 96 --seed 12017

~/.local/share/uv/tools/mlx-vlm/bin/python /tmp/train_native_mtp_calibration.py \
  /tmp/mtp-calibration-large-kcal2.bin \
  ~/.kaplumba/drafters/gxma-calibration-large-r64.safetensors \
  --rank 64 --steps 3000 --batch-size 32 --learning-rate 0.001
```

## KCAL4 proposal-time features and acceptance objective

KCAL4 adds the scaled pending-token embedding, previous target hidden,
assistant post-projection hidden, and assistant final-normalized hidden. The
export contains 8,305 rows (3,953 training, 4,352 held out) across 64 prompts;
the original 66-line prompt file has two prompts that emitted no usable row.
The KCAL4 file is `/tmp/mtp-calibration-large-kcal4.bin` (SHA-256
`624ad1af434adc24c340f528273497d29c1d3cae6224413c447bba95d37e755d`). Its
reader validates target-generated token chains, finite features, support and
probability normalization. The exact sampler uniform was replayed against the
stored target distribution on 32 rows.

The acceptance metric must match the runtime path. For shared-uniform token
comparison, held-out agreement is 63.99% before calibration and 65.01% with the
rank-128 GELU adapter. For p/q rejection sampling, the expected accepted
fraction is distribution overlap `sum_i min(p_i,q_i)`: 66.12% before
calibration and 67.19% with that adapter. These are separate diagnostics; the
latter is not the measured exact-stream accepted/proposed rate. The best
sample-conditioned rank-64 experiment reached 64.61% same-uniform matches,
below the unconditioned rank-128 result.

The assistant's top-64 candidate support contains 97.12% of target probability
mass on held-out rows, so support alone does not rule out 95%. However,
rank-128 calibration raised training overlap from 67.23% to 72.23% while held
overlap reached only 67.19%; rank-256 reached 85.02% training overlap but only
67.06% held overlap. This points to prompt/history overfitting. No adapter has
been integrated, the fixed-seed end-to-end acceptance result remains
87/168 = 51.79%, and no 8k run was made.

The next experiment should expand target-generated training histories with
additional sampler seeds while keeping the current held-out prompt/seed split
untouched. A merger can relabel training prompt IDs and retain held-out rows
only from the original export; it passed a round-trip parser check. Model
exports remain gated on `scripts/gpuq status` reporting at least 14 GiB unused.
