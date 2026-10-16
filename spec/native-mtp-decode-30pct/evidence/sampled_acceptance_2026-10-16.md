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

## Proposal-policy sweep and checkpoint-pair audit

An opt-in policy sweep evaluated assistant temperatures 0.0, 0.2, 0.5, 0.8,
1.0, and 1.5; top-k 16, 32, 64, and 128; and top-p .95 and 1.0. Its best
estimated overlap was 0.6725 on 37 issued proposals. A second sweep over
temperature alone peaked at 0.5429 on 82 proposals. These are diagnostic
estimates on the reached proposal rows, not independent acceptance samples.
The best longer actual run used K=1, draft temperature .5/top-k 64/top-p 1.0:
93/162 = 57.41% over 256 outputs; plain was 14.33 tok/s and MTP 7.92 tok/s.
No policy tested approaches 95%; the MTP arm remains slower.

The checkpoint-pair audit found a likely root cause. The installed assistant
README identifies it as split from
`google/gemma-4-31B-it-qat-q4_0-unquantized-assistant` and recommends a
compatible Gemma 4 31B target. Google's model guidance identifies the QAT
assistant as the drafter for the corresponding quantized QAT target. The live
target is `Gxma-repacked`, a separately repacked 3-bpw EXL3 checkpoint; its
configuration has no upstream model identifier, and the original Gxma source
checkpoint is no longer present locally. Therefore exact target lineage is
unverified, and a QAT/non-QAT or weight-revision mismatch is the leading
explanation, not a proven fact.

This is consistent with the historical same-pair measurement in
`spec/mtp-40tps/tasks.md`: at target temperature 1/top-k 64, the assistant
averaged 0.600 accepted proposals per round and its first draft landed in the
target top-5 only 63% of the time. That earlier harness predates the current
distribution-exact sampler, so it corroborates poor proposal quality but is not
the current rate measurement.

The sampler audit found no target-policy mismatch: both distributions apply
temperature, top-k ordering, and nucleus truncation, while the target remains
at temperature 1/top-k 64/top-p .95. The p/q acceptance ratio and normalized
`max(p-q,0)` correction are algebraically target-distribution exact. The
remaining blocker is proposal quality. No matching QAT target is currently in
`~/.kaplumba/models`, and the active spec forbids downloading or switching
target checkpoints, so the highest-value falsification test requires a user-
approved scope change.

## Exact-seed acceptance rerun — 2026-10-16

T21's p/q path did not meet the user's fixed-seed output requirement. Replaced
it in the diagnostic path with per-round target-RNG cloning for proposals and
ordinary target sampling for every reached row. Target verification now uses
sequential one-row forwards because the previous batched row did not preserve
sampled decisions. On a 256-token, short-context run at target temperature
1/top-k 64/top-p .95, K=1, draft temperature 1/top-k 64/top-p .95:

```text
plain: generated=256, 14.334 tok/s
MTP:   generated=256, proposed=171, accepted=84, 49.12%, 12.474 tok/s
token stream exact: true
```

With draft temperature 0, the same prompt/seed/config produced:

```text
plain: generated=256, 14.199 tok/s
MTP:   generated=256, proposed=168, accepted=87, 51.79%, 12.656 tok/s
token stream exact: true
```

Both runs had no EOS truncation. A 48-token row diagnostic found row-zero
batched logits differed from sequential logits at many positions (maximum
absolute difference 0.107422); at position 55 the same target RNG draw chose
different tokens (506 sequential, 1061 batched). The first output divergence
in the earlier 256-token batched run was index 40. This is why acceptance
measured from batched rows was invalid for the exact-seed objective. Sequential
verification restores output identity but costs more than plain decode in this
diagnostic.

The common-uniform policy sweep's maximum expected same-seed agreement was
0.5267 at draft temperature 0.0, compared with 0.5077 at draft temperature 1.0
for the target's reached rows. The actual 0.5179 run at draft temperature 0.0
is consistent with that estimate and far below 95%. No 8k run was made. A local
cache scan found no matching QAT target; only the QAT assistant weights are
installed. Commands for the two exact-seed runs:

```bash
scripts/gpuq status
scripts/gpuq try -- env KAPLUMBA_NO_PIPELINE=1 \
  /tmp/kaplumba-native-mtp-target/release/examples/native_mtp_compare \
  --temperature 1.0 --draft-temperature 0.0 --draft-top-k 64 \
  --draft-top-p 0.95 --max-new-tokens 256 --proposals 1 --seed 42 \
  --prompt 'Write a short story about a lost robot who finds its way home. Begin:'
```
