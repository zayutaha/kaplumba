#!/usr/bin/env python3
"""Spec 81 R4 — ledger tok/s and verdict.

tok/s = tau*1000 / ((222 + 196*K)/4.25 + 25.3)      [spec 81 R4 / spec 77 M constants]
tau(K) = 1 + sum_{j=1}^{K-1} prod_{i=1}^{j} alpha_i  (K rows -> K-1 proposals)
Uses only numbers computed in r1_score_space.json / r2_neurons.json, all labelled.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from common import load_dump, alpha

HERE = os.path.dirname(__file__)


def ledger(alphas):
    out = []
    for K in range(1, len(alphas) + 2):
        tau, prod = 1.0, 1.0
        for al in alphas[: K - 1]:
            prod *= al
            tau += prod
        ms = (222 + 196 * K) / 4.25 + 25.3
        out.append({"K": K, "tau": round(tau, 4), "ms": round(ms, 3),
                    "tok_s": round(tau * 1000 / ms, 3)})
    return out


def best(led):
    return max(led, key=lambda x: x["tok_s"])


def main():
    pos, ctx = load_dump()
    r1 = json.load(open(os.path.join(HERE, "r1_score_space.json")))
    r2 = json.load(open(os.path.join(HERE, "r2_neurons.json")))

    # baseline alphas, MEASURED over all strict-valid cycles (audit method)
    base_all = [alpha(pos[j]["q"], pos[j]["p"]).mean() for j in (1, 2, 3, 4)]
    # held-out baseline (same split as the steering experiments)
    base_te = [r1["per_position"][str(j)]["alpha_test_today"] for j in (1, 2, 3, 4)]

    # surrogate best held-out steering (R2/R3): apply each position's best delta
    surr_te = [base_te[i] + r2["per_position"][str(j)]["shortlist_best_heldout"]["delta_alpha"]
               for i, j in enumerate((1, 2, 3, 4))]
    # score-space control vector best (train-selected, held-out reported)
    ctrl_te = [base_te[i] + r1["per_position"][str(j)]["control_vector"]["delta_alpha_test"]
               for i, j in enumerate((1, 2, 3, 4))]
    # per-sample oracle upper bound (adaptive, NOT realizable by a fixed push)
    oracle_te = [base_te[i] + r1["per_position"][str(j)]["per_sample_oracle"]["delta_alpha_test"]
                 for i, j in enumerate((1, 2, 3, 4))]

    variants = {
        "baseline_all_MEASURED": base_all,
        "baseline_heldout_MEASURED": base_te,
        "surrogate_best_neuron_heldout_GUESS": surr_te,
        "score_control_vector_heldout_DERIVED": ctrl_te,
        "per_sample_oracle_heldout_UPPER_BOUND": oracle_te,
    }
    ledgers = {}
    for name, al in variants.items():
        ledgers[name] = {"alphas": [round(x, 4) for x in al],
                         "ledger": ledger(al), "best": best(ledger(al))}
        print(f"{name:42s} alphas {[round(x,3) for x in al]} "
              f"best {ledgers[name]['best']['tok_s']:.2f} tok/s at K={ledgers[name]['best']['K']}")

    b0 = ledgers["baseline_heldout_MEASURED"]["best"]["tok_s"]
    out = {"ledger_formula": "tok/s = tau*1000/((222+196*K)/4.25+25.3)",
           "tau_formula": "tau(K)=1+sum_{j=1}^{K-1} prod_{i=1}^j alpha_i",
           "variants": ledgers,
           "comparison_heldout": {
               "baseline_tok_s": b0,
               "surrogate_best_tok_s": ledgers["surrogate_best_neuron_heldout_GUESS"]["best"]["tok_s"],
               "surrogate_delta_tok_s": ledgers["surrogate_best_neuron_heldout_GUESS"]["best"]["tok_s"] - b0,
               "surrogate_rel_pct": 100 * (ledgers["surrogate_best_neuron_heldout_GUESS"]["best"]["tok_s"] - b0) / b0,
               "control_tok_s": ledgers["score_control_vector_heldout_DERIVED"]["best"]["tok_s"],
               "control_delta_tok_s": ledgers["score_control_vector_heldout_DERIVED"]["best"]["tok_s"] - b0,
               "oracle_tok_s": ledgers["per_sample_oracle_heldout_UPPER_BOUND"]["best"]["tok_s"],
               "oracle_rel_pct": 100 * (ledgers["per_sample_oracle_heldout_UPPER_BOUND"]["best"]["tok_s"] - b0) / b0,
           }}
    json.dump(out, open(os.path.join(HERE, "r4_verdict.json"), "w"), indent=1)
    print("wrote", os.path.join(HERE, "r4_verdict.json"))


if __name__ == "__main__":
    main()
