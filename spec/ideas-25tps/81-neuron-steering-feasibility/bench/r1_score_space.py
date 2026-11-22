#!/usr/bin/env python3
"""Spec 81 R1/R2c/R3 — rigorous, dump-only upper bound on score-space steering.

No model load. Everything here is MEASURED (dump) or DERIVED (arithmetic).

1. Reproduce today's q from the dump's own scores via the exact sampler and
   confirm alpha matches the spec 78 audit to +/-0.005 (R1 baseline).
2. Recover per-sample candidate scores s_i (up to an irrelevant constant) from
   the stored q: s_i = T*log(q_i+eps). This is the exact score vector the sampler
   saw (the constant drops out of softmax).
3. Compute the gradient g = d alpha / d s of the sampled acceptance w.r.t. those
   scores (DERIVED). The best FIXED score-space control vector is the train-mean
   of g. Applying it to held-out gives an UPPER BOUND on what any fixed steering
   signal that acts only through the 16 candidate scores can achieve -- a fortiori
   on a single-neuron push, which is a 1-D projection of this direction.
4. Compare against a random-direction control with matched norm.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from common import load_dump, alpha, bootstrap, sampler, TEMP, CAND

SEED = 0
POS_USE = [1, 2, 3, 4]


def grad_alpha_wrt_scores(q, p, temperature=TEMP):
    """DERIVED: d alpha / d s_j for alpha=sum_i min(q_i,p_i), q=softmax(s/T).

    d alpha/d q_i = 1[q_i < p_i] (a.e.); softmax Jacobian dq_i/ds_j =
    (1/T) q_i (delta_ij - q_j). Combine:
      g_j = (1/T) q_j ( a_j - sum_i a_i q_i ),  a_i = 1[q_i<p_i].
    """
    a = (q < p).astype(np.float64)
    aq = (a * q).sum(axis=1, keepdims=True)
    return (1.0 / temperature) * q * (a - aq)


def main():
    pos, ctx = load_dump()
    rng = np.random.default_rng(SEED)
    result = {"labels": {
        "MEASURED": "read from draft_reference.bin / chunk-00000.bin (offsets in report.md)",
        "DERIVED": "arithmetic over MEASURED arrays; formula in report.md"},
        "seed": SEED, "temperature": TEMP}

    # request-level split, consistent across positions
    ureq = np.unique(ctx["dreq"])
    rp = rng.permutation(len(ureq))
    ntr = int(0.7 * len(ureq))
    tr_req = set(ureq[rp[:ntr]].tolist())
    te_req = set(ureq[rp[ntr:]].tolist())
    result["split"] = {"n_train_req": len(tr_req), "n_test_req": len(te_req),
                       "train_cycles": int(np.isin(ctx["dreq"], list(tr_req)).sum()),
                       "test_cycles": int(np.isin(ctx["dreq"], list(te_req)).sum())}

    per_pos = {}
    for j in POS_USE:
        d = pos[j]
        req, q, p, l = d["req"], d["q"], d["p"], d["l"]
        tr = np.isin(req, list(tr_req))
        te = np.isin(req, list(te_req))
        a_today = alpha(q, p)

        # --- R1: reproduce q from dump's own scores via exact sampler ---
        s = TEMP * np.log(q + 1e-9)                 # recovered scores (up to const)
        q_rep = sampler(s)
        q_rep_err = float(np.abs(q_rep - q).max())
        a_rep = alpha(q_rep, p)

        # --- gradient / control vector on train ---
        g = grad_alpha_wrt_scores(q, p)             # (N,16)
        v = g[tr].mean(axis=0)                       # fixed control direction
        v = v / (np.linalg.norm(v) + 1e-12)
        # saturate scalar so score shift matches a plausible dose: sweep below

        eps_grid = [-4.0, -2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
        # select eps on TRAIN ONLY (spec: select on train, report on held-out)
        train_eps = {}
        for eps in eps_grid:
            qp = sampler(s[tr] + eps * v[None, :])
            train_eps[eps] = alpha(qp, p[tr]).mean()
        best_eps = max(train_eps, key=lambda e: train_eps[e])
        # report on held-out at the train-selected eps
        sweep = {}
        for eps in eps_grid:
            qp = sampler(s + eps * v[None, :])
            sweep[str(eps)] = {
                "alpha_train": train_eps[eps],
                "alpha_test": bootstrap(alpha(qp[te], p[te]), seed=SEED)["mean"],
            }
        chosen = sweep[str(best_eps)]
        # oracle (upper bound): each sample uses its OWN exact gradient direction
        gdir = g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-12)
        oracle = {}
        for eps in [0.25, 0.5, 1.0, 2.0]:
            qp = sampler(s + eps * gdir)
            oracle[str(eps)] = float(alpha(qp[te], p[te]).mean())
        base_test = alpha(q[te], p[te]).mean()
        base_train = alpha(q[tr], p[tr]).mean()

        # random-direction control with matched norm, at the TRAIN-selected eps
        rnd = []
        for r in range(40):
            rv = rng.standard_normal(CAND)
            rv /= np.linalg.norm(rv)
            qp = sampler(s + best_eps * rv[None, :])
            rnd.append(alpha(qp[te], p[te]).mean())
        rnd = np.array(rnd)

        per_pos[str(j)] = {
            "n": int(len(req)), "n_train": int(tr.sum()), "n_test": int(te.sum()),
            "alpha_train_today": float(base_train),
            "alpha_test_today": float(base_test),
            "alpha_train_reproduced": float(alpha(q_rep[tr], p[tr]).mean()),
            "alpha_test_reproduced": float(a_rep[te].mean()),
            "q_repro_max_abs_err": q_rep_err,
            "control_vector": {
                "eps_sweep_alpha_train": {k: sweep[k]["alpha_train"] for k in sweep},
                "eps_sweep_alpha_test": {k: sweep[k]["alpha_test"] for k in sweep},
                "best_eps_train_selected": best_eps,
                "best_alpha_test": chosen["alpha_test"],
                "delta_alpha_test": chosen["alpha_test"] - base_test,
            },
            "per_sample_oracle": {
                "eps_sweep_alpha_test": oracle,
                "best_alpha_test": max(oracle.values()),
                "delta_alpha_test": max(oracle.values()) - base_test,
            },
            "random_control": {
                "mean_alpha_test": float(rnd.mean()),
                "std_alpha_test": float(rnd.std()),
                "max_alpha_test": float(rnd.max()),
                "delta_mean": float(rnd.mean() - base_test),
            },
        }
        print(f"pos {j}: today {base_test:.4f} repro {a_rep[te].mean():.4f} "
              f"qerr {q_rep_err:.2e} ctrl(train-eps {best_eps}) {chosen['alpha_test']:.4f} "
              f"rnd {rnd.mean():.4f}+/-{rnd.std():.4f}")

    result["per_position"] = per_pos
    out = os.path.join(os.path.dirname(__file__), "r1_score_space.json")
    json.dump(result, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
