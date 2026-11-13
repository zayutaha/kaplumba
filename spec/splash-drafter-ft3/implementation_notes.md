# notes
# implementation notes

## T1 backup
- Copied whole dir with `cp -Rp` to `~/.kaplumba/models/incoai/Qwen3.8-Flash-Next-DFlash2.orig`. sha256 of model.safetensors `d6723f2a359eaf33ec0c95f22ae8edda896774020c552296a85e1913b4d3186f` identical in both; config.json `2409575986f9...b1b9` identical.

## T2 split + loader
- Harness: `~/.kaplumba/scratch/draft-ft/ft3/ft3_train.py` (copy in `evidence/ft3_train.py`). Reuses `scratch/draft-ft/trainer` modules (DFlash2Model, LoRA, loss, candidate selector).
- Split: request-level, seed 0, 10% val requests (`evidence/split.json`). Train requests stream; val streamed (not cached: samples hold up to 2048x12800 fp32 context, ~100 MB each).
- Objective: `0.5*CE + 0.5*T^2*softCE(top-32 target dist)`, T=0.7 on draft logits, decode-only filter (`sum(target_topk_probs)>0.5` per position; prefill records have zero top-k probs).
- Overfit sanity (`evidence/t2_overfit.log`): one sample, lr 1e-4, 60 steps: 0.301 -> 0.089. At lr 1e-3 the loss spiked to 7.6 at step 10 (too high), so training lr is 3e-5.
- Smoke (`evidence/t2_smoke.log`): step time about 0.1 s; val eval of 5 samples about 1 s.
- Every run wrapped in `/usr/bin/lockf -k /private/tmp/claude-501/kaplumba-disk.lock` (shared heavy-job lock).

## T3 run1 (12000 steps, ~47 min, 0.1 s/step)
- Eval every 500 steps on 200 val samples. Step 0 val tau 2.685, step 12000 2.707 (+0.8%). Best-by-loss step 11500.
- No early stop: the val loss oscillated (2.51 to 2.62) without three consecutive rises while train fell.
- Checkpoints in `~/.kaplumba/scratch/draft-ft/ft3/run1/`. Logs in `evidence/run1_train.log`.
- Online ABAB skipped: the offline gain is far below the gate.
