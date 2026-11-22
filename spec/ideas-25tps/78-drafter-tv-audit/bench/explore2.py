"""Spec 78 exploration 2: what are q, p, and the candidate ordering?"""
import json
import os
import struct
import sys

sys.path.insert(0, "/Users/zayaantaha/Library/Python/3.9/lib/python/site-packages")
import numpy as np

DATA = os.path.expanduser("~/.kaplumba/data/draft-proofreader")
REC = 25880
DREC = 1364
meta = json.load(open(os.path.join(DATA, "index.json")))

dt = np.dtype({"names": ["req", "pos", "tok", "stage", "tk", "tp"],
               "formats": ["<u8", "<u8", "<u4", "<u2", ("<u4", (32,)), ("<f4", (32,))],
               "offsets": [0, 8, 16, 20, 25624, 25752], "itemsize": REC})
committed = {}
a = np.memmap(os.path.join(DATA, "chunk-00000.bin"), dtype=dt, mode="r", offset=64, shape=(6275,))
for i in range(len(a)):
    if int(a["stage"][i]) == 1:
        committed[(int(a["req"][i]), int(a["pos"][i]))] = (
            int(a["tok"][i]), a["tk"][i].copy(), a["tp"][i].copy())
del a

cycles = []
with open(os.path.join(DATA, "draft_reference.bin"), "rb") as f:
    f.read(64)
    for _ in range(3154):
        raw = f.read(DREC)
        req, apos = struct.unpack_from("<QQ", raw, 0)
        c = np.frombuffer(raw[20:468], dtype="<u4").reshape(7, 16).astype(np.int64)
        l = np.frombuffer(raw[468:916], dtype="<f4").reshape(7, 16).astype(np.float64)
        q = np.frombuffer(raw[916:1364], dtype="<f4").reshape(7, 16).astype(np.float64)
        cycles.append((int(req), int(apos), c, l, q))

# ordering checks
argmax_l = argmax_q = sorted_l = sorted_q = 0
for (_, _, c, l, q) in cycles:
    for t in range(7):
        argmax_l += int(c[t][0] == c[t][np.argmax(l[t])])
        argmax_q += int(c[t][0] == c[t][np.argmax(q[t])])
        sorted_l += int(np.all(np.diff(l[t][np.argsort(-c[t])]) <= 1e-4))  # meaningless yet
print("c0==argmax l:", argmax_l, "/", 3154 * 7)
print("c0==argmax q:", argmax_q, "/", 3154 * 7)

# q vs softmax(l/T)
for T in [0.5, 0.7, 1.0]:
    d = []
    for (_, _, c, l, q) in cycles[:200]:
        for t in range(7):
            z = l[t] - l[t].max()
            e = np.exp(z / T); e /= e.sum()
            d.append(np.abs(e - q[t]).max())
    print(f"max|softmax(l/{T})-q|: median {np.median(d):.3f} mean {np.mean(d):.3f}")

# q shape: how many near one-hot, entropy
qmax = []
for (_, _, c, l, q) in cycles:
    for t in range(7):
        qmax.append(q[t].max())
print("q max: quantiles", np.round(np.quantile(qmax, [0, .1, .25, .5, .75, .9, 1]), 3))

# p shape at position 1
pmax = []
pn_nonzero = []
for (req, apos, c, l, q) in cycles:
    rec = committed.get((req, apos + 1))
    if rec is not None:
        pmax.append(float(rec[2].max()))
        pn_nonzero.append(int((rec[2] > 0).sum()))
print("p1 max: quantiles", np.round(np.quantile(pmax, [0, .1, .25, .5, .75, .9, 1]), 3))
print("p1 #nonzero: quantiles", np.quantile(pn_nonzero, [0, .1, .25, .5, .75, .9, 1]))

# alpha1 distribution
a1 = []
for (req, apos, c, l, q) in cycles:
    rec = committed.get((req, apos + 1))
    if rec is None:
        continue
    pmap = {int(x): float(v) for x, v in zip(rec[1], rec[2]) if v > 0}
    a1.append(sum(min(pmap.get(int(x), 0.0), float(v)) for x, v in zip(c[0], q[0])))
a1 = np.array(a1)
print("alpha1: mean", a1.mean(), "hist", np.histogram(a1, bins=[0,.2,.4,.6,.8,.95,.999,1.0001])[0])
print("alpha1 == 1.0 exactly:", int((a1 >= 1 - 1e-6).sum()), "/", len(a1))

# show first cycle first position in detail
req, apos, c, l, q = cycles[0]
rec = committed.get((req, apos + 1))
print("\nEXAMPLE cycle0 req", req, "apos", apos, "committed tok@apos+1", rec[0] if rec else None)
print("c[0]:", c[0])
print("l[0]:", np.round(l[0], 3))
print("q[0]:", np.round(q[0], 3))
print("p ids:", rec[1])
print("p probs:", np.round(rec[2], 3))
print("sum q", q[0].sum(), "sum p", rec[2].sum())
