#!/usr/bin/env python3
"""Codex r4: block-verification (Sun et al. ICLR'25, Lemma 3) vs token-wise expected accepted length, replayed on the
spec-78 dumps. Same path approximation as the ledger: p_j is conditioned on the committed prefix, X_j ~ q_j drawn fresh.
(a) cycles with all K positions joined (paired, same draws); (b) synthetic chains drawing each position independently.
Sabotage: --sabotage sets w_i = token-wise product, so block == token (gain must be exactly 0)."""
import sys, os, numpy as np
sys.path.insert(0, os.path.expanduser("~/.kaplumba/dev/r102/bench"))
from common import load_dump, POS_USE
SAB = "--sabotage" in sys.argv
pos, ctx = load_dump(); rng = np.random.default_rng(0); DRAWS = 64
def lens(Q, Pm):                                    # Q,Pm: [K,16] -> (token-wise, block) expected accepted drafts
    K = len(Q); tw = bl = 0.0
    for _ in range(DRAWS):
        r = np.empty(K)
        for i in range(K):
            qi = Q[i] / Q[i].sum(); x = rng.choice(16, p=qi); r[i] = Pm[i][x] / max(qi[x], 1e-12)
        a = np.minimum(1, r); prod = np.cumprod(a); w = np.empty(K); wp = 1.0
        for i in range(K): wp = min(1.0, wp * r[i]); w[i] = wp
        if SAB: w = prod
        tw += prod.sum(); bl += w.sum()
    return tw / DRAWS, bl / DRAWS
for K in (2, 3, 4):
    idx = [{int(i): n for n, i in enumerate(pos[j]["idx"])} for j in range(1, K + 1)]
    common = set(idx[0]).intersection(*idx[1:])
    T = B = 0
    for ci in common:
        Q = np.stack([pos[j]["q"][idx[j - 1][ci]] for j in range(1, K + 1)]); Pm = np.stack([pos[j]["p"][idx[j - 1][ci]] for j in range(1, K + 1)])
        t, b = lens(Q, Pm); T += t; B += b
    n = len(common); T /= n; B /= n
    S = 0; S2 = 0; m = 3000
    for _ in range(m):
        Q = []; Pm = []
        for j in range(1, K + 1):
            k = int(rng.integers(len(pos[j]["idx"]))); Q.append(pos[j]["q"][k]); Pm.append(pos[j]["p"][k])
        t, b = lens(np.array(Q), np.array(Pm)); S += t; S2 += b
    S /= m; S2 /= m
    print(f"K={K} (a) joined n={n}: token {T+1:.4f} block {B+1:.4f} gain {(B-T)/(T+1)*100:+.2f}%  |  (b) indep: token {S+1:.4f} block {S2+1:.4f} gain {(S2-S)/(S+1)*100:+.2f}%", flush=True)
