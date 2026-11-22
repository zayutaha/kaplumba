#!/usr/bin/env python3
"""Diagnostic: can the selector codebooks + residual-stream proxy explain the
dumped edge scores? If yes, the neuron-push effect on the selector path is
computable from the safetensors alone (no target lm_head needed).

edge_i (unknown constant per row) recovered exactly from dumped l and q:
    score_i = T*log(q_i) + C  =>  edge_i = score_i - l_i = T*log(q_i) - l_i + C
(adding a constant to all edges does not change q, so compare after centering).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import torch
from common import load_dump, load_safetensors, TEMP, CAND


def rmsnorm(x, w, eps=1e-6):
    inv = 1.0 / np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps)
    return x * inv * w


def main():
    pos, ctx = load_dump()
    sd = load_safetensors()
    fc = sd["fc.weight"].numpy()                       # (2560,12800)
    hn = sd["hidden_norm.weight"].numpy()               # (2560,)
    selp = sd["candidate_selector.hidden_projection.weight"].numpy()  # (256,2560)
    pred = sd["candidate_selector.predecessor_codebook"].numpy()      # (248320,256)
    succ = sd["candidate_selector.successor_codebook"].numpy()        # (248320,256)

    d = pos[1]
    idx = d["idx"][:400]
    q, l, cand = d["q"][:400], d["l"][:400], d["cand"][:400]
    feat = ctx["anchor_feat"][idx]
    anc = ctx["anchor_tok"][idx]

    # recovered edge (up to per-row constant), keep only q>0 columns
    rec = TEMP * np.log(q + 1e-9) - l
    # proxy selectorHidden from context-projected features
    h_context = rmsnorm(feat @ fc.T, hn)                # (N,2560)
    hsel = h_context @ selp.T                           # (N,256)
    V = succ[cand]                                      # (N,16,256)
    P = pred[np.minimum(anc, pred.shape[0] - 1)]        # (N,256)
    a = P[:, None, :] * V                               # (N,16,256)
    pred_edge = np.einsum("nij,nj->ni", a, hsel)        # (N,16)

    # center each row (constant is unidentifiable)
    def center(x):
        return x - x.mean(axis=1, keepdims=True)
    rc, pc = center(rec), center(pred_edge)
    mask = q > 1e-6
    r = np.corrcoef(rc[mask], pc[mask])[0, 1]
    print(f"rows={len(idx)} cols_used={mask.sum()}")
    print(f"corr(recovered_edge, codebook_proxy_edge) = {r:.4f}")
    print(f"recovered edge std={rc[mask].std():.4f} proxy edge std={pc[mask].std():.4f}")
    # scale check: regression slope
    slope = (rc[mask] * pc[mask]).mean() / (pc[mask] ** 2).mean()
    print(f"least-squares slope recovered~proxy = {slope:.4f}")
    # rank correlation of argmax: does proxy pick same top candidate as q?
    print(f"argmax(pred_edge+ l) vs argmax(q): {np.mean((pred_edge+l).argmax(1)==q.argmax(1)):.3f}")
    print(f"argmax(l) vs argmax(q): {np.mean(l.argmax(1)==q.argmax(1)):.3f}")


if __name__ == "__main__":
    main()
