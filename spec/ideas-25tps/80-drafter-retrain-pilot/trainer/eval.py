"""Held-out acceptance metric (spec 78 bench/audit.py method).

alpha_t = mean_cycles sum_x min(q_t(x), p_t(x));  tau(R=4) = 1 + a1 + a1*a2 + a1*a2*a3.
Reports mean and bootstrap SE (2000 resamples, seed 0) per position and tau.
"""
import argparse
import json
import os
import sys

import mlx.core as mx
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DFlash2Config, DUMP_DIR, SAFETENSORS, TARGET_GGUF
from dataset import DraftDataset
from model import DFlash2Model
from validate import build_inputs, reproduce

RNG = np.random.default_rng(0)


def boot(vals, B=2000):
    vals = np.asarray(vals, dtype=np.float64)
    idx = RNG.integers(0, len(vals), size=(B, len(vals)))
    m = vals.mean()
    return [round(float(m), 5), round(float(vals[idx].mean(axis=1).std(ddof=1)), 5)]


def evaluate(model, ds, req_ids, n=None, chain="infer", shift=1):
    A, A_ref = [], []
    cnt = 0
    # group by cycle so each draft block is forwarded once
    seen = set()
    for ci in range(ds.dr.n):
        req, apos = int(ds.dr.req[ci]), int(ds.dr.anchor[ci])
        if req_ids is not None and req not in req_ids:
            continue
        key = (req, apos)
        if key in seen:
            continue
        seen.add(key)
        cands, logits, q_ref = ds.dr.candidates[ci], ds.dr.logits[ci], ds.dr.q[ci]
        feat, block, at = build_inputs(ds.spdf, ds.lo[req], req, apos, ds.cfg, ds.embed, shift)
        final, sel = model.forward(feat, block)
        h = np.asarray(sel[0].astype(mx.float32))
        q_hat, _ = reproduce(model, h, cands, logits, at, q_ref, chain)
        mp = []
        for t in range(7):
            k = (req, apos + 1 + t)
            if k in ds.spdf._index:
                r = ds.spdf.record(req, apos + 1 + t)
                mp.append({int(x): float(p) for x, p in zip(r.target_ids, r.target_probs)})
            else:
                mp.append({})
        a = np.array([sum(min(float(q_hat[t, j]), mp[t].get(int(cands[t, j]), 0.0))
                          for j in range(16)) for t in range(7)])
        ar = np.array([sum(min(float(q_ref[t, j]), mp[t].get(int(cands[t, j]), 0.0))
                           for j in range(16)) for t in range(7)])
        A.append(a); A_ref.append(ar)
        mx.clear_cache()
        cnt += 1
        if n and cnt >= n:
            break
    A, A_ref = np.array(A), np.array(A_ref)

    def tau(arr):
        t = np.ones(len(arr)); prod = np.ones(len(arr))
        for j in range(3):
            prod = prod * arr[:, j]
            t = t + prod
        return t

    res = {"n_cycles": cnt, "alpha_hat": {}, "alpha_ref": {}}
    for t in range(7):
        res["alpha_hat"]["a%d" % (t + 1)] = boot(A[:, t])
        res["alpha_ref"]["a%d" % (t + 1)] = boot(A_ref[:, t])
    res["tau_r4_hat"] = boot(tau(A))
    res["tau_r4_ref"] = boot(tau(A_ref))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default=DUMP_DIR)
    ap.add_argument("--weights", default=SAFETENSORS)
    ap.add_argument("--gguf", default=TARGET_GGUF)
    ap.add_argument("--split", default=None, help="split.json from train.py")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = DFlash2Config.from_dir()
    model = DFlash2Model(cfg)
    model.load_safetensors(a.weights)
    ds = DraftDataset(a.dump, a.gguf, cfg)
    split = json.load(open(a.split)) if a.split and os.path.exists(a.split) else None
    reqs = set(split["val"]) if split else None
    res = evaluate(model, ds, reqs, n=a.limit or None)
    print(json.dumps(res, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
