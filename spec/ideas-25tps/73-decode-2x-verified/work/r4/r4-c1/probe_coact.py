#!/usr/bin/env python3
"""R4c/F1 — direct measurement of CROSS-LAYER routing predictability.

Train cycles 1..183 (0-based 0..182), test cycles 184..366 (0-based 183..365).
Question: given expert sets at blocks < b of the current cycle, can we predict
the demand expert set at block b? Compare:
  self-recurrence : e at block b in cycle c-1  (temporal baseline, F2-like)
  frequency       : global train frequency of e at block b
  cross-layer(1)  : co-activation with the IMMEDIATELY previous block b-1
  cross-layer(all): co-activation with ALL earlier blocks b'<b

Report mean precision / recall of top-k prediction (k = true set size).
"""
import sys, pickle, collections
import numpy as np

TRAIN_HI = 183   # 0-based cycles 0..182 = cycles 1..183
NB, NE = 48, 512

def main():
    obj = pickle.load(open(sys.argv[1], "rb"))
    demand = obj["demand"]; ncyc = obj["ncyc"]

    def S(c, b):
        return demand.get((c, b), ())

    # ---- train co-activation counts (uint32 to avoid overflow during build) ----
    co_imm = np.zeros((NB, NE, NE), dtype=np.uint32)   # (b, e_prev@b-1, e@b)
    co_all = np.zeros((NB, NE, NE), dtype=np.uint32)   # (b, e_prev@b', e@b) any b'<b
    freq = np.zeros((NB, NE), dtype=np.uint32)
    for c in range(TRAIN_HI):
        for b in range(1, NB):
            cur = S(c, b)
            if not cur: continue
            for e in cur:
                freq[b, e] += 1
                for ep in S(c, b-1):
                    co_imm[b, ep, e] += 1
                for bp in range(b):
                    for ep in S(c, bp):
                        co_all[b, ep, e] += 1

    # ---- test ----
    prec = collections.defaultdict(list); rec = collections.defaultdict(list)
    for c in range(TRAIN_HI, ncyc):
        for b in range(1, NB):
            true = set(S(c, b))
            if not true: continue
            k = len(true)
            # self-recurrence score
            prev = set(S(c-1, b)) if c > 0 else set()
            # frequency score
            freqv = freq[b]
            # build cross scores
            sc_imm = np.zeros(NE, dtype=np.float64)
            sc_all = np.zeros(NE, dtype=np.float64)
            for ep in S(c, b-1):
                sc_imm += co_imm[b, ep].astype(np.float64)
            for bp in range(b):
                for ep in S(c, bp):
                    sc_all += co_all[b, ep].astype(np.float64)
            # normalizers
            def topk(score):
                # argsort descending, take k
                idx = np.argpartition(-score, k-1)[:k]
                pred = set(int(x) for x in idx)
                return len(pred & true)/k, len(pred & true)/len(true)
            def rank_of(score, e):
                return int((score > score[e]).sum()) + 1
            p, r = topk(np.array([1.0 if e in prev else 0.0 for e in range(NE)]))
            prec["self"].append(p); rec["self"].append(r)
            p, r = topk(freqv.astype(np.float64))
            prec["freq"].append(p); rec["freq"].append(r)
            p, r = topk(sc_imm)
            prec["cross_imm"].append(p); rec["cross_imm"].append(r)
            p, r = topk(sc_all)
            prec["cross_all"].append(p); rec["cross_all"].append(r)

    print("test (cycle,block) cases:", len(prec["freq"]))
    for name in ["self", "freq", "cross_imm", "cross_all"]:
        print("%-11s precision %.4f  recall %.4f" % (
            name, np.mean(prec[name]), np.mean(rec[name])))
    # co-activation table deployed size (uint8 counts capped at 255)
    print("co_imm uint8 MB %.2f  co_all uint8 MB %.2f" % (
        co_imm.shape[0]*co_imm.shape[1]*co_imm.shape[2]/1e6,
        co_all.shape[0]*co_all.shape[1]*co_all.shape[2]/1e6))

if __name__ == "__main__":
    main()
