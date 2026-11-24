"""Learned expert-cache eviction (spec 94): features per (layer, expert) each decode cycle, label = cycles to next
use (Belady's key), tiny GBM regressor, then simulate per-layer cache that evicts the largest predicted next use.
usage: python3 learn.py routes.jsonl [slots...]   (routes.jsonl: {"type":"routes","block","phase","selected",...})"""
import json, sys, collections, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
import os
TARGET = os.environ.get('TARGET', 'dist')
CAP = 64; RATES = (0.5, 0.8, 0.95)
path = sys.argv[1]; SLOTS = [int(x) for x in sys.argv[2:]] or [20, 25, 45]
streams = collections.defaultdict(list)          # layer -> [(experts, decode, scores or None)]
for line in open(path):
    if not line.startswith('{"type":"routes"'): continue
    r = json.loads(line); raw = r.get("selected", []); dec = r["phase"] == "decode"
    sel = sorted({e for e in raw if 0 <= e < 512})
    stats = None
    if not dec:
        stats = np.zeros((3, 512)); np.add.at(stats[0], np.array([e for e in raw if 0 <= e < 512], dtype=int), 1)
        stats[0] /= max(1, r.get("rows", 1)); stats = ("prefill", stats[0])
    elif dec and "weight_bits" in r and r.get("rows"):
        per = len(raw) // r["rows"]; live = sum(r.get("verify_rows") or [r["rows"]])
        w = np.array(r["weight_bits"], dtype=np.uint32).view(np.float32)
        stats = np.zeros((3, 512))                    # rows picking it, weight sum, picked by row 0
        for row in range(min(live, r["rows"])):
            for k in range(per):
                e = raw[row * per + k]
                if 0 <= e < 512:
                    stats[0, e] += 1; stats[1, e] += w[row * per + k]
                    if row == 0: stats[2, e] = 1
    if sel: streams[r["block"]].append((sel, dec, stats))
NF = 3 + len(RATES) + 2 + 3 + 2
def features(layer, st):
    """yield per cycle t (after its accesses): X [512, NF], plus next-use label [512]"""
    T = len(st); last = np.full(512, -10**6, float); cnt = np.zeros((len(RATES), 512)); total = np.zeros(512)
    nxt = np.full((T, 512), CAP, float); seen_next = np.full(512, T + CAP, float)
    for t in range(T - 1, -1, -1):                 # label: cycles until next use after t
        nxt[t] = np.minimum(seen_next - t, CAP)
        for e in st[t][0]: seen_next[e] = t
    out = []; wdec = np.zeros((2, 512)); now = np.zeros((3, 512)); pf = np.zeros(512)
    for t, (sel, dec, sm) in enumerate(st):
        wdec *= np.array([[0.5], [0.85]])
        if isinstance(sm, tuple): pf += sm[1]; now = np.zeros((3, 512))
        else: now = sm if sm is not None else np.zeros((3, 512))
        wdec += now[1]
        for i, a in enumerate(RATES): cnt[i] *= a
        for e in sel: last[e] = t; cnt[:, e] += 1; total[e] += 1
        age = np.minimum(t - last, 1000)
        X = np.column_stack([age, np.log1p(age), total / (t + 1), *cnt, np.full(512, layer), (age == 0).astype(float), *now, *wdec, pf, pf / (pf.sum() + 1e-9)])
        out.append((X, nxt[t], dec))
    return out
t0 = time.time(); data = {L: features(L, st) for L, st in streams.items()}
# train on the first half of each layer's decode cycles, test on the second
Xs, ys = [], []
for L, rows in data.items():
    dec_idx = [i for i, r in enumerate(rows) if r[2]]; cut = dec_idx[len(dec_idx) // 2] if dec_idx else 0
    for i in range(cut):
        X, y, _ = rows[i]; m = X[:, 0] < 200       # experts seen recently enough to matter
        Xs.append(X[m]); ys.append(y[m])
X = np.vstack(Xs); y = np.concatenate(ys)
if TARGET == 'dist':
    model = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1, max_leaf_nodes=31).fit(X, np.log1p(y))
    score = lambda F: model.predict(F)
elif TARGET.startswith('lin'):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X); lr = LogisticRegression(max_iter=300).fit(sc.transform(X), (y <= 1).astype(int))
    score = lambda F: -lr.decision_function(sc.transform(F))
    json.dump({'features': ['age','log1p_age','lifetime_freq','dec0.5','dec0.8','dec0.95','layer','used_now','rows_now','wsum_now','row0_now','wdec0.5','wdec0.85','prefill','prefill_share'], 'mean': sc.mean_.tolist(), 'scale': sc.scale_.tolist(), 'coef': lr.coef_[0].tolist(), 'intercept': float(lr.intercept_[0])}, open('linear_weights.json','w'), indent=1)
    print('coef', np.round(lr.coef_[0], 2).tolist())
else:
    h = int(TARGET[4:] or 1)          # nextH: used within the next H cycles
    model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31).fit(X, (y <= h).astype(int))
    score = lambda F: -model.predict_proba(F)[:, 1]
print(f"train rows {len(y)}  fit+features {time.time()-t0:.1f}s", flush=True)
def simulate(S, policy):
    hit = acc = 0
    for L, st in streams.items():
        rows = data[L]; dec_idx = [i for i, r in enumerate(rows) if r[2]]; cut = dec_idx[len(dec_idx) // 2] if dec_idx else 0
        cache = set(); last = {}
        for t, (sel, dec, _) in enumerate(st):
            if dec and t >= cut: hit += sum(e in cache for e in sel); acc += len(sel)
            cache.update(sel)
            for e in sel: last[e] = t
            if len(cache) > S:
                c = np.array(sorted(cache))
                if policy == "lru": key = np.array([-last[e] for e in c], float)          # evict oldest
                elif policy.startswith("lfud"): key = -rows[t][0][c][:, 3 + int(policy[4:])]   # decayed count (RATES index)
                elif policy == "belady": key = rows[t][1][c]                              # true next use
                else: key = score(rows[t][0][c])                                  # predicted next use
                cache = set(c[np.argsort(key, kind="stable")[: S]].tolist())
    return hit / acc
for S in SLOTS:
    print(f"slots/layer {S} (~{S*48*2.08/1000:.1f} GB):", {p: round(simulate(S, p), 4) for p in ("lru", "lfud0", "lfud1", "learned", "belady")}, flush=True)
