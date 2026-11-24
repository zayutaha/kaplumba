#!/usr/bin/env python3
"""spec 103: sparse neuron edit of the DFlash2 drafter through the REAL unary path (h . target output.weight).
usage: edit.py --layers 4 --n 256 [--steps 600] [--lr 1e-3] [--random] [--limit-train N] [--tag T]
Research tooling only (never engine code). Loads one drafter copy; reads output.weight rows from the target GGUF."""
import argparse, json, os, sys, time
import numpy as np
R102 = os.path.expanduser("~/.kaplumba/dev/r102/bench")
TR80 = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/80-drafter-retrain-pilot/trainer"
sys.path.insert(0, R102); sys.path.insert(0, TR80)
import mlx.core as mx, mlx.nn as nn, mlx.optimizers as optim, mlx.utils
from common import load_dump, alpha, sampler, GgufOutputHead, DATA, SAFE, TARGET_GGUF, POS_USE, ledger_toks
from config import DFlash2Config
from dump import SPDFDump, SPDRDump
from gguf_embed import GgufEmbedding
from model import DFlash2Model
from validate import build_inputs
from loss import engine_q_mx
mx.set_cache_limit(512 * 1024 * 1024)

ap = argparse.ArgumentParser()
ap.add_argument("--layers", default="4"); ap.add_argument("--n", type=int, default=256)
ap.add_argument("--steps", type=int, default=600); ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--random", action="store_true"); ap.add_argument("--limit-train", type=int, default=0)
ap.add_argument("--attr-cycles", type=int, default=150); ap.add_argument("--tag", default="run")
ap.add_argument("--eval-every", type=int, default=200); ap.add_argument("--limit-test", type=int, default=0); ap.add_argument("--accum", type=int, default=1); ap.add_argument("--down-only", action="store_true"); ap.add_argument("--window", type=int, default=0); ap.add_argument("--selector", action="store_true")
a = ap.parse_args(); layers = [int(x) for x in a.layers.split(",")]
OUT = os.path.expanduser("~/.kaplumba/dev/r103"); os.makedirs(OUT, exist_ok=True)
log = open(f"{OUT}/{a.tag}.log", "a")
def P(*s):
    m = " ".join(str(x) for x in s); print(m, flush=True); log.write(m + "\n"); log.flush()
P("args", vars(a))
t0 = time.time()
pos_data, ctx = load_dump()
cfg = DFlash2Config.from_dir(); model = DFlash2Model(cfg); model.load_safetensors(SAFE)
spdf, dr = SPDFDump(DATA), SPDRDump(DATA); embed = GgufEmbedding(TARGET_GGUF); head = GgufOutputHead(TARGET_GGUF)
cands_all = set()
for j in POS_USE: cands_all.update(pos_data[j]["cand"].ravel().tolist())
head.prefetch_tokens(cands_all)
lo = {}
for r, p in spdf._index: lo[r] = min(lo.get(r, 10 ** 9), p)
pos_map = {j: {int(pos_data[j]["idx"][n]): n for n in range(len(pos_data[j]["idx"]))} for j in POS_USE}
cycles = []                                   # (ci, req, apos, [(t, p_vec)], cands[7,16], q_ref)
for ci in range(dr.n):
    if ci not in pos_map[1]: continue
    ts = [(j - 1, pos_data[j]["p"][pos_map[j][ci]]) for j in POS_USE if ci in pos_map[j]]
    cycles.append((ci, int(dr.req[ci]), int(dr.anchor[ci]), ts, dr.candidates[ci], dr.q[ci]))
train = [c for c in cycles if c[1] in ctx["tr_req"]]; test = [c for c in cycles if c[1] in ctx["te_req"]]
if a.limit_train: train = train[: a.limit_train]
if a.limit_test: test = test[: a.limit_test]
P(f"cycles train {len(train)} test {len(test)}  load {time.time()-t0:.0f}s")
Wc = {}
def wcand(c):
    k = c[0]
    if k not in Wc: head.prefetch_tokens(set(int(x) for x in c[4].ravel())); Wc[k] =mx.array(np.array([[head.cache[int(x)] for x in row] for row in c[4]], dtype=np.float32))  # [7,16,2560]
    return Wc[k]
inp = {}
def inputs(c):
    if c[0] not in inp:
        f, b, at = build_inputs(spdf, lo[c[1]], c[1], c[2], cfg, embed, shift=1, window=a.window); inp[c[0]] = (f, b, at)
    return inp[c[0]]
def preds(c):
    at = inputs(c)[2]; out = [at]
    for t in range(1, 7): out.append(int(c[4][t - 1][int(np.argmax(c[5][t - 1]))]))
    return out
def scores_of(c):
    f, b, _ = inputs(c)
    final = model.inner(noise_embedding=b, target_hidden=f, cache=None)          # [1,8,H]
    h = final[0, 1:].astype(mx.float32)                                          # [7,H]
    sel = model.inner.candidate_selector.hidden_projection(final[:, 1:, :])[0]  # [7,256]
    W = wcand(c); ts = [t for t, _ in c[3]]
    un = mx.stack([W[t] @ h[t] for t in ts])                                     # [T,16]
    pr = preds(c); ed = model.edge_scores_mx(sel[mx.array(ts)], np.array([pr[t] for t in ts]), np.array([c[4][t] for t in ts]))
    return un + ed, ts
def loss_fn(_params, c):
    s, ts = scores_of(c)
    p = mx.array(np.stack([pv for _, pv in c[3]]).astype(np.float32))
    q = engine_q_mx(s, None)
    al = mx.sum(mx.minimum(q, p), axis=-1).mean()
    pn = p / mx.maximum(mx.sum(p, -1, keepdims=True), 1e-9)
    kl = mx.sum(pn * (mx.log(mx.maximum(pn, 1e-9)) - mx.log(mx.maximum(q, 1e-9))), -1).mean()
    return (1 - al) + 0.1 * kl
def evaluate(cs):
    by = {j: [[], []] for j in POS_USE}
    for c in cs:
        s, ts = scores_of(c); s = np.asarray(s)
        q = sampler(s)
        for i, t in enumerate(ts): by[t + 1][0].append(q[i]); by[t + 1][1].append(c[3][i][1])
        mx.clear_cache()
    al = {j: float(alpha(np.array(v[0]), np.array(v[1])).mean()) for j, v in by.items() if v[0]}
    return al, ledger_toks([al[j] for j in POS_USE])["toks"]
# --- choose neurons -------------------------------------------------------------------------------------------
keys = [f"layers.{L}.mlp.down_proj.weight" for L in layers]
model.inner.freeze()
def set_trainable():
    model.inner.freeze()
    if a.selector: model.inner.candidate_selector.hidden_projection.unfreeze(); return
    for L in layers:
        mlp = model.inner.layers[L].mlp
        mlp.down_proj.unfreeze(); mlp.up_proj.unfreeze(); mlp.gate_proj.unfreeze()
set_trainable()
vg = nn.value_and_grad(model.inner, lambda m, c: loss_fn(None, c))
masks = {}
rng = np.random.default_rng(1)
SELK = "candidate_selector.hidden_projection.weight"
if a.selector:
    imp = None
    for c in train[: a.attr_cycles]:
        _, g = vg(model.inner, c); gd = np.abs(np.asarray(dict(mlx.utils.tree_flatten(g))[SELK].astype(mx.float32))).sum(1)
        imp = gd if imp is None else imp + gd; mx.clear_cache()
    rows = rng.choice(len(imp), a.n, replace=False) if a.random else np.argsort(-imp)[: a.n]
    m = np.zeros(len(imp), np.float32); m[rows] = 1
elif a.random:
    for L in layers: masks[L] = rng.choice(cfg.intermediate_size, a.n, replace=False)
else:
    imp = {L: np.zeros(cfg.intermediate_size) for L in layers}
    for c in train[: a.attr_cycles]:
        _, g = vg(model.inner, c); fg = dict(mlx.utils.tree_flatten(g))
        for L in layers:
            gd = np.asarray(fg[f"layers.{L}.mlp.down_proj.weight"].astype(mx.float32))
            imp[L] += np.linalg.norm(gd, axis=0)
        mx.clear_cache()
    for L in layers: masks[L] = np.argsort(-imp[L])[: a.n]
if a.selector: P("selector rows", a.n, "of", len(imp))
else: P("neurons per layer", a.n, "layers", layers, "edited params", sum(a.n * 3 * cfg.hidden_size for _ in layers), f"t={time.time()-t0:.0f}s")
mk = {SELK: mx.array(m[:, None])} if a.selector else {}
for L in ([] if a.selector else layers):
    m = np.zeros(cfg.intermediate_size, np.float32); m[masks[L]] = 1
    mk[f"layers.{L}.mlp.down_proj.weight"] = mx.array(m[None, :]); mk[f"layers.{L}.mlp.up_proj.weight"] = mx.array(m[:, None] * (0 if a.down_only else 1)); mk[f"layers.{L}.mlp.gate_proj.weight"] = mx.array(m[:, None] * (0 if a.down_only else 1))
# --- baseline ---------------------------------------------------------------------------------------------------
b_al, b_tok = evaluate(test); P("BASE train300 ledger", round(evaluate(train[:300])[1], 2)); P("BASE held-out", {k: round(v, 4) for k, v in b_al.items()}, "ledger", round(b_tok, 2))
# --- edit loop (only masked neuron weights move; float32 master copy) -----------------------------------------------
if a.selector:
    hp = model.inner.candidate_selector.hidden_projection; hp.weight = hp.weight.astype(mx.float32)
for L in ([] if a.selector else layers):
    mlp = model.inner.layers[L].mlp
    for nm in ("down_proj", "up_proj", "gate_proj"): getattr(mlp, nm).weight = getattr(mlp, nm).weight.astype(mx.float32)
set_trainable()
opt = optim.Adam(learning_rate=a.lr); best = (b_tok, 0)
for step in range(1, a.steps + 1):
    gs = None; loss = mx.array(0.0)
    for _ in range(a.accum):
        c = train[int(rng.integers(len(train)))]
        l1, g1 = vg(model.inner, c); loss = loss + l1 / a.accum
        gs = g1 if gs is None else mlx.utils.tree_map(lambda x, y: x + y, gs, g1)
    g = mlx.utils.tree_map(lambda x: x / a.accum, gs)
    g = mlx.utils.tree_unflatten([(k, v * mk[k] if k in mk else v) for k, v in mlx.utils.tree_flatten(g)])
    opt.update(model.inner, g)
    mx.eval(model.inner.parameters(), opt.state); mx.clear_cache()
    if step % a.eval_every == 0 or step == a.steps:
        al, tk = evaluate(test); tr_al, tr_tk = evaluate(train[:300])
        P(f"  train300 ledger {tr_tk:.2f} a1 {tr_al[1]:.4f}")
        P(f"step {step} loss {loss.item():.4f} held-out", {k: round(v, 4) for k, v in al.items()}, "ledger", round(tk, 2), f"(base {b_tok:.2f}) t={time.time()-t0:.0f}s")
        if tk > best[0]: best = (tk, step)
P("BEST", best, "base", round(b_tok, 2))
