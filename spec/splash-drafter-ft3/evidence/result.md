# splash-drafter-ft3 result

**Verdict: NO-GO.** Held-out (validation) tau(R=4) rose only +0.8% (2.685 -> 2.707 at step 12000; best-by-loss step 11500 gave 2.677, -0.3%). The gate is +15%.

## Run
- LoRA r=32, alpha 64, targets q/k/v/o/gate/up/down/fc. lr 3e-5 peak, cosine to 1e-5, warmup 50, AdamW wd 0.01, grad clip 1.0, batch 1.
- Objective: 0.5*CE + 0.5*0.49*softCE(top-32 target), decode records only.
- 12,000 steps (no early stop: val loss did not rise 3 evals in a row while train fell). Wall time about 47 min. Eval every 500 steps on 200 validation samples (10% of requests, split in evidence/split.json).
- Log: evidence/run1_train.log. History: evidence/run1_history.json.

## Loss curves (validation, 200 samples)
| step | val total | val CE | val tau(R=4) |
|---|---|---|---|
| 0 | 2.966 | 3.613 | 2.685 |
| 2000 | 2.550 | 3.255 | 2.680 |
| 6000 | 2.537 | 3.291 | 2.674 |
| 12000 | 2.509 | 3.250 | 2.707 |

Val CE fell about 10% and val KL fell about 24%, but tau barely moved. Train loss is noisy (single samples), so the train curve is not informative.

## Checkpoints (~/.kaplumba/scratch/draft-ft/ft3/run1/)
- step0 = original drafter (LoRA B=0): adapter_step0.safetensors; original file ~/.kaplumba/models/incoai/Qwen3.8-Flash-Next-DFlash2.orig/model.safetensors
- best (min val loss, step 11500): adapter_best.safetensors, merged dflash2_ft3_best.safetensors
- last (step 12000): adapter_last.safetensors, merged dflash2_ft3_last.safetensors
- Every 500 steps: adapter_stepN.safetensors

## Not done
- Online ABAB on the 60 held-out prompts (R5) was skipped. Offline gain is +0.8% against a +15% gate, so no online result could flip the verdict, and the engine runs were not worth their cost.
- Offline eval is the 200-sample validation history, not a separate final pass.
- No change to splash-chat's drafter.

## Next step (attempt #4)
Do not repeat this recipe with more steps. Gains plateau by ~2000 steps while the val loss stays flat. Attempt #4 needs more prompts (the remaining ~330) and a decision on whether drafter-only fine-tuning can beat the ceiling noted in splash-drafter-postmortem (positions 2-3 cannot see their own drafted tokens). Resume from step 0 or best as the postmortem suggests.
