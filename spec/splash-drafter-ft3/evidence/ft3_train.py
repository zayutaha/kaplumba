"""splash-drafter-ft3 training harness (LoRA r=32, KL(T^2)+CE, prefill excluded).

Reuses the trainer modules in scratch/draft-ft/trainer. Differences from the pilot T5 loop:
- request-level 90/10 train/val split (seeded), saved to split.json
- objective: (1-LAMBDA)*CE + LAMBDA*T^2*softCE(top-32 target dist), T=0.7 (decode records only)
- eval every EVAL_EVERY steps on a streamed val subset; early stop when val total loss rises
  for 3 consecutive evals while the train window loss fell
- checkpoints: best (min val loss), last, and step0 (= original drafter file, see T1)
"""
import os, sys, json, time, math, random, argparse
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx.utils

mx.set_cache_limit(512 * 1024 * 1024)
TRAINER = os.path.expanduser("~/.kaplumba/scratch/draft-ft/trainer")
sys.path.insert(0, TRAINER)

from config import DFlash2Config
from dataset import SPDFReader, DraftBatcher
from lora import apply_lora_to_model, merge_and_unload_lora
from loss import block_cross_entropy_loss, topk_distillation_kl_loss, compute_expected_accepted_tokens
from model import DFlash2Model

DUMP = os.path.expanduser("~/.kaplumba/scratch/draft-ft/data200k/dump")
ORIG = os.path.expanduser("~/.kaplumba/models/incoai/Qwen3.8-Flash-Next-DFlash2.orig/model.safetensors")
LM_HEAD = os.path.expanduser("~/.kaplumba/scratch/draft-ft/target_cache/lm_head_fp16.npy")
EMBED = os.path.expanduser("~/.kaplumba/scratch/draft-ft/target_cache/embed_tokens_fp16.npy")
OUT = os.path.expanduser("~/.kaplumba/scratch/draft-ft/ft3")
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "fc")
T = 0.7
LAMBDA = 0.5


def log(msg, f):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    f.write(line + "\n"); f.flush()


def make_split(seed=0, val_frac=0.10):
    path = os.path.join(OUT, "split.json")
    if os.path.exists(path):
        return json.load(open(path))
    reqs = sorted({r.request_id for r in SPDFReader(DUMP).read_records()})
    rng = random.Random(seed); rng.shuffle(reqs)
    nval = max(1, int(round(len(reqs) * val_frac)))
    split = {"seed": seed, "n_requests": len(reqs), "val": sorted(reqs[:nval]), "train": sorted(reqs[nval:])}
    json.dump(split, open(path, "w"), indent=1)
    return split


def decode_ok(s):
    return s.target_topk_probs is not None and np.all(np.sum(s.target_topk_probs, axis=-1) > 0.5)


def stream(batcher, reqs, loop):
    rs = set(reqs)
    while True:
        for s in batcher.generate_samples(request_ids=rs):
            if s.request_id in rs and decode_ok(s):
                yield s
        if not loop:
            return


def sample_losses(model, s, lm_head, embed):
    ctx = model.build_context_kv(mx.array(s.context_features), start_position=s.context_start_position)
    logits, sel_hidden = model.forward(
        anchor_token=s.anchor_token, anchor_position=s.anchor_position, context_rings=ctx,
        context_start_position=s.context_start_position, lm_head=lm_head, embed_tokens=embed)
    ce = block_cross_entropy_loss(logits, mx.array(s.target_tokens)[None, :])
    kl = topk_distillation_kl_loss(logits, mx.array(s.target_topk_tokens)[None], mx.array(s.target_topk_probs)[None], temperature=T)
    total = (1.0 - LAMBDA) * ce + LAMBDA * (T * T) * kl
    return total, ce, kl, logits, sel_hidden


def evaluate(model, val_gen, n, lm_head, embed):
    tot, ce, kl, tau, k = [], [], [], [], 0
    for s in val_gen:
        t, c, kk, logits, sel_hidden = sample_losses(model, s, lm_head, embed)
        sel = model.candidate_selector.select(logits[0], sel_hidden[0], s.anchor_token, temperature=T, top_p=0.8, top_k=20)
        mx.eval(t, c, kk)
        tot.append(t.item()); ce.append(c.item()); kl.append(kk.item())
        tau.append(compute_expected_accepted_tokens(draft_q_probs=sel["q_probs"], target_topk_tokens=s.target_topk_tokens,
                                                    target_topk_probs=s.target_topk_probs,
                                                    draft_candidate_tokens=sel["candidate_ids"], verify_rows_cap=4))
        k += 1
        if k >= n:
            break
    return {"val_total": float(np.mean(tot)), "val_ce": float(np.mean(ce)), "val_kl": float(np.mean(kl)),
            "val_tau_r4": float(np.mean(tau)), "val_n": k}


def load_model(weights, lora):
    m = DFlash2Model(DFlash2Config())
    m.load_safetensors(weights, simulate_af4g64=False)
    if lora:
        m = apply_lora_to_model(m, r=32, alpha=64.0, target_projections=TARGETS)
    return m


def export_merged(adapter_path, out_path):
    m = load_model(ORIG, lora=True)
    m.load_weights(adapter_path, strict=False)
    merge_and_unload_lora(m).save_safetensors(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-steps", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--val-n", type=int, default=100)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--overfit", type=int, default=0, help="sanity: fit one sample for N steps, lr --overfit-lr, no save")
    ap.add_argument("--overfit-lr", type=float, default=1e-4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "train.log"), "a")
    log(f"args {vars(a)}", logf)

    split = make_split()
    log(f"split: {len(split['train'])} train / {len(split['val'])} val requests", logf)
    lm_head = mx.array(np.load(LM_HEAD)); embed = mx.array(np.load(EMBED))
    batcher = DraftBatcher(SPDFReader(DUMP))

    if a.overfit:
        model = load_model(ORIG, lora=True)
        s = next(stream(batcher, split["train"], loop=False))
        opt = optim.AdamW(learning_rate=a.overfit_lr, weight_decay=0.0)
        lg = nn.value_and_grad(model, lambda m: sample_losses(m, s, lm_head, embed)[0])
        for i in range(a.overfit):
            loss, g = lg(model); opt.update(model, g); mx.eval(model.parameters(), opt.state)
            if i % 10 == 0 or i == a.overfit - 1:
                log(f"overfit step {i} loss {loss.item():.4f}", logf)
        return

    # step 0 = original drafter (identical to ORIG; LoRA B=0 at init)
    model = load_model(ORIG, lora=True)
    val_gen = stream(batcher, split["val"], loop=False)
    ev0 = evaluate(model, val_gen, a.val_n, lm_head, embed)
    log(f"step 0 eval {ev0}", logf)
    hist = [dict(step=0, **ev0)]
    ad0 = dict(mlx.utils.tree_flatten(model.trainable_parameters()))
    mx.save_safetensors(os.path.join(a.out, "adapter_best.safetensors"), ad0)  # step 0 = original (B=0)
    mx.save_safetensors(os.path.join(a.out, "adapter_step0.safetensors"), ad0)
    best = ev0["val_total"]; best_step = 0; rising = 0; prev_val = ev0["val_total"]
    opt = optim.AdamW(learning_rate=a.lr, weight_decay=0.01)
    train_gen = stream(batcher, split["train"], loop=True)
    win, prev_train_win = [], None
    t0 = time.time()
    for step in range(1, a.max_steps + 1):
        if step <= a.warmup:
            lr = a.lr * step / a.warmup
        else:
            p = (step - a.warmup) / max(a.max_steps - a.warmup, 1)
            lr = a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * p))
        opt.learning_rate = lr
        s = next(train_gen)
        lg = nn.value_and_grad(model, lambda m: sample_losses(m, s, lm_head, embed)[0])
        loss, g = lg(model)
        g, _ = optim.clip_grad_norm(g, 1.0)
        opt.update(model, g)
        mx.eval(model.parameters(), opt.state)
        win.append(loss.item())
        if step % 25 == 0:
            log(f"step {step} train_loss {np.mean(win[-25:]):.4f} lr {lr:.2e} elapsed {time.time()-t0:.0f}s", logf)
        if step % 50 == 0:
            mx.clear_cache()
        if step % a.eval_every == 0 or step == a.max_steps:
            tr = float(np.mean(win[-a.eval_every:]))
            ev = evaluate(model, stream(batcher, split["val"], loop=False), a.val_n, lm_head, embed)
            hist.append(dict(step=step, train_window=tr, **ev))
            log(f"EVAL step {step} train_window {tr:.4f} {ev}", logf)
            adapter = os.path.join(a.out, f"adapter_step{step}.safetensors")
            mx.save_safetensors(adapter, dict(mlx.utils.tree_flatten(model.trainable_parameters())))
            if ev["val_total"] < best:
                best, best_step = ev["val_total"], step
                mx.save_safetensors(os.path.join(a.out, "adapter_best.safetensors"), dict(mlx.utils.tree_flatten(model.trainable_parameters())))
            if ev["val_total"] > prev_val and (prev_train_win is None or tr < prev_train_win):
                rising += 1
            else:
                rising = 0
            prev_val, prev_train_win = ev["val_total"], tr
            json.dump(hist, open(os.path.join(a.out, "history.json"), "w"), indent=1)
            if rising >= 3:
                log(f"EARLY STOP at step {step}: val rising 3 evals while train fell", logf)
                break
    last = hist[-1]["step"]
    mx.save_safetensors(os.path.join(a.out, "adapter_last.safetensors"), dict(mlx.utils.tree_flatten(model.trainable_parameters())))
    log(f"done. best_step={best_step} best_val_total={best:.4f} last_step={last}", logf)
    export_merged(os.path.join(a.out, "adapter_best.safetensors"), os.path.join(a.out, "dflash2_ft3_best.safetensors"))
    export_merged(os.path.join(a.out, "adapter_last.safetensors"), os.path.join(a.out, "dflash2_ft3_last.safetensors"))
    log("exported best and last merged safetensors", logf)


if __name__ == "__main__":
    main()
