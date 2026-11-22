#!/usr/bin/env python3
"""R3 training loop for the DFlash2 draft.

Only the DRAFTER is loaded (no target model).  Data: a SPDF/SPDR dump under
~/.kaplumba/data/draft-ft80/.  Outputs (checkpoints, split, logs) go there too.

  python3 -I train.py --mode lora --steps 6000 --out ~/.kaplumba/data/draft-ft80/ft80-lora
  python3 -I train.py --mode full --steps 2000 --out ~/.kaplumba/data/draft-ft80/ft80-full

Objective (spec 80 R3): (1-LAMBDA)*CE + LAMBDA*T^2*softKL(p || q_engine),
where q_engine is the engine's filtered q over the 16 candidates, computed from
the draft's selector edge and the dump's stored unary logits.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx.utils
import numpy as np

from config import DFlash2Config, DUMP_DIR, SAFETENSORS, TARGET_GGUF
from dataset import DraftDataset
from loss import total_loss
from model import DFlash2Model
from lora import apply_lora_to_model, freeze_for_training, merge_and_unload
from eval import evaluate

mx.set_cache_limit(512 * 1024 * 1024)
LAMBDA = 0.5


def log(msg, f):
    line = "[%s] %s" % (time.strftime("%H:%M:%S"), msg)
    print(line, flush=True)
    f.write(line + "\n")
    f.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default=os.path.expanduser("~/.kaplumba/data/draft-ft80/dump"))
    ap.add_argument("--init", default=SAFETENSORS)
    ap.add_argument("--gguf", default=TARGET_GGUF)
    ap.add_argument("--mode", choices=["lora", "full"], default="lora")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--val-cycles", type=int, default=100)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--out", default=os.path.expanduser("~/.kaplumba/data/draft-ft80/ft80-lora"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    lf = open(os.path.join(a.out, "train.log"), "a")
    log("args %s" % vars(a), lf)

    cfg = DFlash2Config.from_dir()
    model = DFlash2Model(cfg)
    model.load_safetensors(a.init)
    lora_modules = []
    if a.mode == "lora":
        lora_modules = apply_lora_to_model(model)
        freeze_for_training(model, lora_modules, train_codebooks=True)
        log("LoRA r=%d on %d linears; codebooks trainable" % (32, len(lora_modules)), lf)
    else:
        log("full fine-tune (all draft weights trainable)", lf)

    ds = DraftDataset(a.dump, a.gguf, cfg)
    split = ds.make_split(seed=0, val_frac=0.1,
                          out=os.path.join(a.out, "split.json"))
    log("split: %d train / %d val requests" % (len(split["train"]), len(split["val"])), lf)
    train_reqs = set(split["train"])
    meta = ds.sample_meta(train_reqs, positions=(0, 1, 2))
    log("train samples: %d (positions 1-3; features built lazily)" % len(meta), lf)
    rng = np.random.default_rng(0)

    def ev():
        r = evaluate(model, ds, set(split["val"]), n=a.val_cycles)
        return r

    e0 = ev()
    log("step 0 eval: a1 %.4f tau %.4f (ref a1 %.4f)" %
        (e0["alpha_hat"]["a1"][0], e0["tau_r4_hat"][0], e0["alpha_ref"]["a1"][0]), lf)
    hist = [dict(step=0, **e0)]

    opt = optim.AdamW(learning_rate=a.lr, weight_decay=0.01)
    best = e0["alpha_hat"]["a1"][0]
    best_step = 0
    t0 = time.time()
    win = []
    for step in range(1, a.steps + 1):
        if step <= a.warmup:
            lr = a.lr * step / max(a.warmup, 1)
        else:
            p = (step - a.warmup) / max(a.steps - a.warmup, 1)
            lr = a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + np.cos(np.pi * p))
        opt.learning_rate = lr
        accum = 0.0
        for _ in range(a.accum):
            ci, t = meta[int(rng.integers(len(meta)))]
            s = ds.build(ci, t)
            loss_and_grad = nn.value_and_grad(model.inner, lambda m: total_loss(m, s.mx_batch(), LAMBDA)[0])
            loss, grads = loss_and_grad(model.inner)
            g, _ = optim.clip_grad_norm(grads, 1.0)
            opt.update(model.inner, g)
            mx.eval(model.inner.parameters(), opt.state)
            accum += loss.item()
        win.append(accum / a.accum)
        if step % 25 == 0:
            log("step %d loss %.4f lr %.2e elapsed %.0fs" %
                (step, float(np.mean(win[-25:])), lr, time.time() - t0), lf)
        # MLX's buffer cache retains forward transients; clear every step to
        # keep peak footprint bounded (measured: >20 GB without this).
        mx.clear_cache()
        if step % a.eval_every == 0 or step == a.steps:
            e = ev()
            a1 = e["alpha_hat"]["a1"][0]
            hist.append(dict(step=step, train_loss=float(np.mean(win[-a.eval_every:])), **e))
            log("EVAL step %d a1 %.4f tau %.4f (ref a1 %.4f)" %
                (step, a1, e["tau_r4_hat"][0], e["alpha_ref"]["a1"][0]), lf)
            json.dump(hist, open(os.path.join(a.out, "history.json"), "w"), indent=1)
            trainable = dict(mlx.utils.tree_flatten(model.trainable_parameters()))
            tag = "step%d" % step
            if a1 > best:
                best, best_step = a1, step
                mx.save_safetensors(os.path.join(a.out, "%s_best.safetensors" % a.mode), trainable)
            mx.save_safetensors(os.path.join(a.out, "%s_%s.safetensors" % (a.mode, tag)), trainable)
    log("done: best_step=%d best_a1=%.4f" % (best_step, best), lf)
    # Export a full merged checkpoint with the original shapes and dtypes.
    if a.mode == "lora":
        merge_and_unload(model, lora_modules)
    model.save_safetensors(os.path.join(a.out, "dflash2_ft80_%s.safetensors" % a.mode))
    log("exported dflash2_ft80_%s.safetensors" % a.mode, lf)
    lf.close()


if __name__ == "__main__":
    main()
