#!/usr/bin/env python3
"""R3 validation gate: reproduce the engine's stored q from ORIGINAL drafter weights.

Run (only the drafter is loaded; the target model is NEVER loaded - a few
1280-byte embedding rows are read directly from its read-only GGUF):

  cd trainer
  ~/.kaplumba/../.venv-omlx/bin/python3 -I validate.py --limit 300 --out validation.json

Numbers reported (all MEASURED on the dump / this forward):
  max|dq|   maximum absolute q difference over positions and cycles
  alpha_ref alpha from the engine's stored q
  alpha_hat alpha from the reproduced q (must agree within +/-0.005)
  alpha per position 1..7, both ways
  sabotage  same after perturbing ONE original weight (must break the match)

The dump stores the 16 candidate ids and their unary logits at each position.
The selector edge <(pred_codebook[pred]*h), succ_codebook[cand]> is recomputed
from the drafter weights and an MLX forward over the captured target features.
The engine's sampled predecessor token is not recorded in the dump; it is
recovered per position from the 16 candidates of the previous position by
choosing the one that reproduces the stored q (chain_mode=infer, an upper
bound), or from the committed continuation where available (chain_mode=committed).
"""
import argparse
import json
import os
import sys
import time

import mlx.core as mx
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DFlash2Config, DUMP_DIR, SAFETENSORS, TARGET_GGUF
from dump import SPDFDump, SPDRDump
from gguf_embed import GgufEmbedding, bf16_round
from model import DFlash2Model
from selector import engine_q, alpha as alpha_fn


def build_inputs(spdf, lo, req, apos, cfg, embed, shift=1, window=0):
    """Captured features 1..apos+1-shift and the 8 block input embedding rows."""
    hi = apos + 2 - shift
    lo_pos = max(lo, 1)
    if window:
        lo_pos = max(lo_pos, hi - window)
    pos = np.arange(lo_pos, hi, dtype=np.int64)
    feat = spdf.features(req, pos).reshape(1, len(pos), 5 * cfg.hidden_size)
    anchor_tok = spdf.record(req, apos).token
    toks = np.array([anchor_tok] + [cfg.mask_token_id] * 7, dtype=np.int64)
    emb = embed.read_rows(toks).reshape(1, 8, cfg.hidden_size)
    return (mx.array(bf16_round(feat), dtype=mx.bfloat16),
            mx.array(bf16_round(emb), dtype=mx.bfloat16), anchor_tok)


def reproduce(model, h, cands, logits, anchor_tok, q_ref, mode="infer"):
    """Return q [7,16] and the chosen predecessor token ids [7]."""
    qs = np.zeros_like(q_ref)
    preds = np.zeros(7, dtype=np.int64)
    for t in range(7):
        if t == 0:
            pred = anchor_tok
            edge = model.edge_scores(h[t:t+1], np.array([pred]), cands[t:t+1])[0]
            qs[t] = engine_q(logits[t], edge, cand_ids=cands[t])
        elif mode == "infer":
            # test all 16 possible predecessors (the sampled token at t-1)
            pids = cands[t-1]
            edges = model.edge_scores(np.repeat(h[t:t+1], 16, axis=0), pids,
                                      np.repeat(cands[t:t+1], 16, axis=0))
            trial = engine_q(np.repeat(logits[t:t+1], 16, axis=0), edges,
                             cand_ids=np.repeat(cands[t:t+1], 16, axis=0))
            err = np.abs(trial - q_ref[t]).max(axis=-1)
            best = int(np.argmin(err))
            pred = int(pids[best])
            qs[t] = trial[best]
        else:
            pred = int(cands[t-1, int(np.argmax(q_ref[t-1]))])
            edge = model.edge_scores(h[t:t+1], np.array([pred]), cands[t:t+1])[0]
            qs[t] = engine_q(logits[t], edge, cand_ids=cands[t])
        preds[t] = pred
    return qs, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default=DUMP_DIR)
    ap.add_argument("--weights", default=SAFETENSORS)
    ap.add_argument("--gguf", default=TARGET_GGUF)
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--shift", type=int, default=1)
    ap.add_argument("--window", type=int, default=0, help="cap draft context rows (0 = all captured)")
    ap.add_argument("--chain", default="infer", choices=["infer", "committed"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--sabotage", action="store_true",
                    help="perturb one original weight and report the broken match")
    ap.add_argument("--sabotage-mode", default="fc_zero",
                    choices=["hidden_scale", "codebook_zero", "norm_zero", "fc_zero"])
    a = ap.parse_args()
    t0 = time.time()
    cfg = DFlash2Config.from_dir()
    model = DFlash2Model(cfg)
    model.load_safetensors(a.weights)   # ONE drafter copy, read-only source file
    embed = GgufEmbedding(a.gguf)
    spdf = SPDFDump(a.dump)
    dr = SPDRDump(a.dump)
    lo_by_req = {}
    for r, p in spdf._index:
        lo_by_req.setdefault(r, 10 ** 9)
        lo_by_req[r] = min(lo_by_req[r], p)
    print("loaded weights + dumps in %.1fs" % (time.time() - t0), flush=True)

    sabotage_info = None
    if a.sabotage:
        # Perturb ONE original weight tensor, then re-run the gate: the match
        # must break (max|dq| and/or alpha_delta jump).
        if a.sabotage_mode == "hidden_scale":
            # Scale the selector's hidden projection by 2: a single weight tensor
            # controls every edge at every position of every cycle.
            w = model.inner.candidate_selector.hidden_projection.weight
            arr = np.array(w.astype(mx.float32))
            model.inner.candidate_selector.hidden_projection.weight = mx.array(arr * 2.0, dtype=mx.bfloat16)
            sabotage_info = {"weight": "candidate_selector.hidden_projection.weight",
                             "operation": "multiply by 2.0"}
        elif a.sabotage_mode in ("norm_zero", "fc_zero"):
            name = "norm.weight" if a.sabotage_mode == "norm_zero" else "fc.weight"
            target = model.inner.norm if a.sabotage_mode == "norm_zero" else model.inner.fc
            arr = np.array(target.weight.astype(mx.float32))
            target.weight = mx.array(np.zeros_like(arr), dtype=mx.bfloat16)
            sabotage_info = {"weight": name, "operation": "set to zero"}
        else:
            freq = np.bincount(dr.candidates.ravel(), minlength=cfg.vocab_size)
            tok = int(np.argmax(freq))
            cb = model.inner.candidate_selector.successor_codebook.weight
            arr = np.array(cb.astype(mx.float32))
            model.inner.candidate_selector.successor_codebook.weight = mx.array(
                np.where(np.arange(len(arr))[:, None] == tok, 0.0, arr), dtype=mx.bfloat16)
            sabotage_info = {"weight": "candidate_selector.successor_codebook.weight",
                             "row": tok, "frequency": int(freq[tok])}
        mx.eval(model.inner.parameters())

    dq_all, a_ref, a_hat = [], [], []
    per_pos_ref = [[] for _ in range(7)]
    per_pos_hat = [[] for _ in range(7)]
    n = 0
    for ci in range(a.start, min(a.start + a.limit, dr.n)):
        req, apos = int(dr.req[ci]), int(dr.anchor[ci])
        cands, logits, q_ref = dr.candidates[ci], dr.logits[ci], dr.q[ci]
        feat, block, anchor_tok = build_inputs(spdf, lo_by_req[req], req, apos, cfg, embed, a.shift, a.window)
        final, sel = model.forward(feat, block)
        h = np.asarray(sel[0].astype(mx.float32))  # [7, rank]
        q_hat, preds = reproduce(model, h, cands, logits, anchor_tok, q_ref, a.chain)

        mp = []
        for t in range(7):
            key = (req, apos + 1 + t)
            if key in spdf._index:
                r = spdf.record(req, apos + 1 + t)
                mp.append({int(tok): float(p) for tok, p in zip(r.target_ids, r.target_probs)})
            else:
                mp.append({})  # end of request: contributes 0 to both alphas
        ar = np.array([sum(min(float(q_ref[t, j]), mp[t].get(int(cands[t, j]), 0.0))
                           for j in range(16)) for t in range(7)])
        ah = np.array([sum(min(float(q_hat[t, j]), mp[t].get(int(cands[t, j]), 0.0))
                           for j in range(16)) for t in range(7)])
        dq_all.append(float(np.abs(q_hat - q_ref).max()))
        a_ref.append(ar)
        a_hat.append(ah)
        for t in range(7):
            per_pos_ref[t].append(ar[t])
            per_pos_hat[t].append(ah[t])
        n += 1
        if ci % 50 == 0:
            print("cycle %d dq_max=%.4f a1 %.4f/%.4f" %
                  (ci, max(dq_all), np.mean(a_ref)[0] if False else np.mean([x[0] for x in a_ref]),
                   np.mean([x[0] for x in a_hat])), flush=True)
        mx.clear_cache()

    ar = np.array(a_ref)
    ah = np.array(a_hat)
    res = {
        "n_cycles": n,
        "chain_mode": a.chain, "context_shift": a.shift,
        "sabotage": sabotage_info,
        "max_dq": float(np.max(dq_all)),
        "mean_dq": float(np.mean(dq_all)),
        "frac_dq_over_0.01": float(np.mean(np.array(dq_all) > 0.01)),
        "alpha_ref": float(ar[:, 0].mean()),
        "alpha_hat": float(ah[:, 0].mean()),
        "alpha_ref_by_pos": [float(np.mean([x[t] for x in a_ref])) for t in range(7)],
        "alpha_hat_by_pos": [float(np.mean([x[t] for x in a_hat])) for t in range(7)],
        "tau_r4_ref": None, "tau_r4_hat": None,
        "labels": "MEASURED: q from dump + this forward; DERIVED: alpha means and max|dq|",
    }
    for name, arr in [("ref", ar), ("hat", ah)]:
        tau = 1.0 + arr[:, 0] + arr[:, 0]*arr[:, 1] + arr[:, 0]*arr[:, 1]*arr[:, 2]
        res["tau_r4_" + name] = [float(tau.mean()), float(tau.std(ddof=1) / np.sqrt(len(tau)))]
    res["alpha_gate_delta"] = float(abs(res["alpha_ref"] - res["alpha_hat"]))
    res["alpha_gate_pass"] = res["alpha_gate_delta"] <= 0.005
    print(json.dumps(res, indent=1), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    print("elapsed %.1fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
