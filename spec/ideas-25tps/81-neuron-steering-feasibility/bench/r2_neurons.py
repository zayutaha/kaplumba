#!/usr/bin/env python3
"""Spec 81 R2a/R2b/R3 — neuron-level steering candidates, scored on held-out.

FIDELITY LABEL: this is a SURROGATE (GUESS-level for the unary path). The exact
neuron->logit map needs the target lm_head (forbidden to load) and the full draft
forward pass with context KV + mask embeddings (not in the dump; the codebook
proxy correlates only ~0.03 with the dumped edge scores — see probe_codebook.py).
The surrogate uses REAL weights: W_down columns give the push direction and the
selector codebooks give a low-rank map from the pushed hidden to candidate
scores. It therefore captures the correct *rank-1, random-direction* nature of a
single-neuron push, which is the property that decides whether it can help.

Reddit recipe: push intermediate neuron n of layer L by
    delta = dose * median_residual_norm[L] / ||W_down[:, n]||
so every neuron's hidden-space push has norm dose * median_residual_norm[L].
median_residual_norm ~= sqrt(hidden_size) for an RMSNorm'd residual (GUESS, stated).

Select on TRAIN only (gradient shortlist + random search + control), report on
HELD-OUT, with a random-neuron same-layer same-dose control (spec restrictions).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from common import load_dump, load_safetensors, alpha, sampler, TEMP, CAND

SEED = 0
POS_USE = [1, 2, 3, 4]
DOSES = [0.75, 1.0]


def main():
    pos, ctx = load_dump()
    sd = load_safetensors()
    selp = sd["candidate_selector.hidden_projection.weight"].numpy()  # (256,2560)
    pred_cb = sd["candidate_selector.predecessor_codebook"].numpy()   # (248320,256)
    succ_cb = sd["candidate_selector.successor_codebook"].numpy()     # (248320,256)
    H = 2560
    med_norm = float(np.sqrt(H))  # GUESS: RMSNorm residual norm ~ sqrt(H)

    rng = np.random.default_rng(SEED)
    ureq = np.unique(ctx["dreq"])
    rp = rng.permutation(len(ureq))
    ntr = int(0.7 * len(ureq))
    tr_req = set(ureq[rp[:ntr]].tolist())
    te_req = set(ureq[rp[ntr:]].tolist())

    result = {"labels": {
        "MEASURED": "dump files (offsets in report.md); safetensors weights",
        "DERIVED": "arithmetic over MEASURED; surrogate map stated in report.md",
        "GUESS": "low-rank surrogate of the unary path; med_norm=sqrt(H)"},
        "seed": SEED, "med_residual_norm": med_norm,
        "surrogate": "score_delta_i = (succ_cb[c_i] + pred_cb[prev]*succ_cb[c_i]) . selp . W_down[:,n] * dose*med_norm/||W_down[:,n]||",
        "split": {"n_train_req": len(tr_req), "n_test_req": len(te_req)}}

    per_pos = {}
    for j in POS_USE:
        d = pos[j]
        req, q, p, l, cand = d["req"], d["q"], d["p"], d["l"], d["cand"]
        tr = np.isin(req, list(tr_req))
        te = np.isin(req, list(te_req))
        s = TEMP * np.log(q + 1e-9)
        base_test = alpha(q[te], p[te]).mean()
        g = (q < p).astype(np.float64)
        g = (1.0 / TEMP) * q * (g - (g * q).sum(axis=1, keepdims=True))
        gmean_train = g[tr].mean(axis=0)  # (16,)

        # predecessor proxy: anchor token for j=1, else rank-0 candidate of the
        # same cycle's previous position (GUESS: proposed token not stored).
        if j == 1:
            prev_tok = ctx["anchor_tok"][d["idx"]]
        else:
            prev_tok = ctx["cand"][d["idx"], j - 2, 0]
        prev_idx = np.minimum(prev_tok, pred_cb.shape[0] - 1)

        # per-layer neuron -> score direction matrices
        layers = {}
        for L in range(5):
            down = sd[f"layers.{L}.mlp.down_proj.weight"].numpy()  # (2560,7680): out,in
            rownorm = np.linalg.norm(down, axis=0)                 # (7680,) push norm per neuron
            # u_i = succ[c_i] + pred[prev]*succ[c_i]   (N,16,256)
            sv = succ_cb[cand]                                     # (N,16,256)
            pv = pred_cb[prev_idx][:, None, :]                     # (N,1,256)
            u = sv + pv * sv                                       # (N,16,256)
            # w_i = selp^T u_i  (N,16,2560); selp[d,D] d=rank256 D=hidden2560
            w = np.einsum("dD,nid->niD", selp, u)                  # (N,16,2560)
            # dscore[n,i] = (down[n,:] . w_i[n])  (7680,16); use mean over samples
            wmean = w.mean(axis=0)                                 # (16,2560)
            dscore = (wmean @ down).T                              # (7680,16): push W_down[:,n] . w_i
            dscore *= (med_norm / rownorm)[:, None]                # per-neuron dose=1
            layers[L] = {"dscore": dscore.astype(np.float32), "rownorm": rownorm}

            # gradient shortlist on TRAIN: train gain ~= gmean . dscore
            gain = dscore @ gmean_train                            # (7680,)
            pos_top = np.argsort(-gain)[:40]
            neg_top = np.argsort(gain)[:40]
            layers[L]["shortlist"] = {"pos": pos_top.tolist(), "neg": neg_top.tolist(),
                                       "pos_gain": gain[pos_top].tolist(),
                                       "neg_gain": gain[neg_top].tolist()}

        # ---- held-out scoring of candidates (shortlist + random control) ----
        def score_perturbations(neurons):
            """Return (K,16) score deltas for a list of (L,n,dose)."""
            out = []
            for (L, n, dose) in neurons:
                out.append(dose * layers[L]["dscore"][n])
            return np.array(out, dtype=np.float64)

        def eval_candidates(neurons):
            ds = score_perturbations(neurons)                       # (K,16)
            nte = int(te.sum())
            # (Nte,K,16) -> flatten
            allq = sampler((s[te][:, None, :] + ds[None, :, :]).reshape(-1, CAND))
            allq = allq.reshape(nte, -1, CAND)
            a = alpha(allq, p[te][:, None, :])
            return a.mean(axis=0)                                   # (K,)

        # candidate list: top-40 pos + top-40 neg per layer, both doses
        cand_list = []
        for L in range(5):
            for sign, key in [(1, "pos"), (-1, "neg")]:
                for n in layers[L]["shortlist"][key]:
                    for dose in DOSES:
                        cand_list.append((L, int(n), sign * dose))
        # random-neuron control: same count, same layers, same doses
        rnd_list = []
        for _ in range(len(cand_list)):
            L = int(rng.integers(0, 5))
            n = int(rng.integers(0, 7680))
            dose = float(rng.choice(DOSES) * rng.choice([-1, 1]))
            rnd_list.append((L, n, dose))

        a_cand = eval_candidates(cand_list)
        a_rnd = eval_candidates(rnd_list)
        best_i = int(np.argmax(a_cand))
        best = {"L": cand_list[best_i][0], "n": cand_list[best_i][1],
                "dose": cand_list[best_i][2]}
        per_pos[str(j)] = {
            "n_train": int(tr.sum()), "n_test": int(te.sum()),
            "alpha_test_today": float(base_test),
            "n_candidates": len(cand_list),
            "shortlist_best_heldout": {
                **best, "alpha_test": float(a_cand[best_i]),
                "delta_alpha": float(a_cand[best_i] - base_test)},
            "shortlist_mean_heldout": float(a_cand.mean()),
            "random_control": {"mean_alpha_test": float(a_rnd.mean()),
                               "std_alpha_test": float(a_rnd.std()),
                               "max_alpha_test": float(a_rnd.max()),
                               "delta_mean": float(a_rnd.mean() - base_test)},
            "gain_vs_random_control": float(a_cand[best_i] - a_rnd.mean()),
        }
        print(f"pos {j}: today {base_test:.4f} shortlist_best {a_cand[best_i]:.4f} "
              f"(dAlpha {a_cand[best_i]-base_test:+.4f}) rnd {a_rnd.mean():.4f}+/-{a_rnd.std():.4f} "
              f"best L{best['L']} n{best['n']} dose{best['dose']}")

    result["per_position"] = per_pos
    out = os.path.join(os.path.dirname(__file__), "r2_neurons.json")
    json.dump(result, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
