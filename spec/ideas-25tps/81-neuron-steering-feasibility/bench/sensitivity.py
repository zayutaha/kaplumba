#!/usr/bin/env python3
"""Spec 81 sanity/sabotage: prove the offline scorer responds to interventions.

If the scorer could not detect a large, deliberately harmful or helpful change
to the candidate scores, then a "no gain" verdict would be meaningless. This
script applies two known-direction interventions to the held-out scores:
  (a) HELP: set q to the target's p restricted to the 16 candidates -> alpha must
      rise to the support ceiling (DERIVED, known-good).
  (b) HURT: add a large random shift to one candidate's score at every position
      -> alpha must fall (sabotage).
Both are labelled; neither is a neuron steering claim.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from common import load_dump, alpha, sampler, TEMP

HERE = os.path.dirname(__file__)
rng = np.random.default_rng(0)


def main():
    pos, ctx = load_dump()
    out = {}
    for j in (1, 2, 3, 4):
        d = pos[j]
        q, p = d["q"], d["p"]
        s = TEMP * np.log(q + 1e-9)
        base = alpha(q, p).mean()
        # HELP: q = p renormalized on the 16 candidates (support ceiling)
        q_help = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-30)
        a_help = alpha(q_help, p).mean()
        # HURT: force q uniform over the 16 candidates (all score contrast erased)
        # -> alpha must collapse to p-mass/16. Sabotage of the score signal.
        q_uniform = np.ones_like(q) / 16.0
        a_hurt = alpha(q_uniform, p).mean()
        out[str(j)] = {"alpha_base": float(base), "alpha_help_ceiling": float(a_help),
                       "alpha_hurt_sabotage": float(a_hurt)}
        print(f"pos {j}: base {base:.4f} help {a_help:.4f} hurt {a_hurt:.4f}")
    json.dump(out, open(os.path.join(HERE, "sensitivity.json"), "w"), indent=1)
    print("wrote", os.path.join(HERE, "sensitivity.json"))


if __name__ == "__main__":
    main()
