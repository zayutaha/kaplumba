"""spec 100 T4: offline predictor verdict. usage: train.py <train_dir> <test_dir>
Per (source block L, horizon k): predict expert set of block L+k for the same (request,cycle,position) row from h_L.
Baseline k=1: today's lookahead logits (router_{L+1}(h_L)) from pred.jsonl. Models: ridge on PCA(h_L) -> multi-hot;
for k=1 also ridge on [PCA(h_L), baseline logits]. Metric: row recall@10 (top-10 predicted vs actual top_k) and
per-cycle union recall when each row predicts B experts (B=10,16)."""
import json, sys, numpy as np, collections
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
def load(d):
    idx = [json.loads(l) for l in open(d + "/hidden.jsonl") if '"hidden"' in l and l.startswith('{"type":"hidden"')]
    raw = np.fromfile(d + "/hidden", dtype=np.uint16)
    H = idx[0]["hidden"]; hid = {}
    for r in idx:
        o = r["offset"] // 2; v = (raw[o:o + H].astype(np.uint32) << 16).view(np.float32)
        hid[(r["request"], r["cycle"], r["position"], r["block"])] = v
    lab = {}
    for l in open(d + "/routes.jsonl"):
        if not l.startswith('{"type":"routes"'): continue
        r = json.loads(l)
        if r["phase"] != "decode": continue
        per = len(r["selected"]) // r["rows"]; K = r["top_k"]
        for i, c in enumerate(r["row_contexts"]):
            key = (c[0], c[1], c[3], r["block"])
            if key in hid or True: lab[key] = r["selected"][i * per:i * per + K]
    base = {}
    for l in open(d + "/pred.jsonl"):
        if not l.startswith('{"type":"prediction"'): continue
        r = json.loads(l); W = r["router_width"]
        for i, c in enumerate(r["row_contexts"]):
            base[(c[0], c[1], c[3], r["producer_block"])] = np.array(r["score_bits"][i], dtype=np.uint32).view(np.float32)
    return hid, lab, base, H
tr, te = load(sys.argv[1]), load(sys.argv[2])
H = tr[3]; print("hidden", H, "train rows", len(tr[0]), "test rows", len(te[0]), flush=True)
blocks = sorted({k[3] for k in tr[0]})
def recall(pred_scores, actual, B):
    top = np.argsort(-pred_scores, axis=1)[:, :B]; return np.mean([len(set(t) & set(a)) / len(a) for t, a in zip(top, actual)])
def pairs(D, L, k, need_base=False):
    hid, lab, base, _ = D; X, Y, Bs, A = [], [], [], []
    for key, v in hid.items():
        if key[3] != L: continue
        tk = (key[0], key[1], key[2], L + k)
        if tk not in lab: continue
        if need_base and key not in base: continue
        X.append(v); A.append(lab[tk]); y = np.zeros(512); y[lab[tk]] = 1; Y.append(y)
        if need_base: Bs.append(base[key][:512])
    return np.array(X), np.array(Y), (np.array(Bs) if need_base else None), A
res = collections.defaultdict(list)
for k in (1,):
    for L in blocks:
        if L + k > max(blocks): continue
        nb = k == 1
        Xa, Ya, Ba, _ = pairs(tr, L, k, nb); Xb, Yb, Bb, Ab = pairs(te, L, k, nb)
        if len(Xa) < 50 or len(Xb) < 20: continue
        pca = PCA(n_components=min(128, len(Xa) - 1)).fit(Xa); Za, Zb = pca.transform(Xa), pca.transform(Xb)
        m = Ridge(alpha=10.0).fit(Za, Ya); P = m.predict(Zb)
        for B in (10, 16): res[(k, "ridge", B)].append(recall(P, Ab, B))
        # frequency prior baseline (no input): most-used experts of block L+k in train
        prior = np.tile(Ya.mean(0), (len(Xb), 1))
        for B in (10, 16): res[(k, "prior", B)].append(recall(prior, Ab, B))
        if nb and Ba is not None and len(Ba):
            for B in (10, 16): res[(k, "today", B)].append(recall(Bb, Ab, B))
            sc = Ba.std() + 1e-6
            m2 = Ridge(alpha=10.0).fit(np.hstack([Za, Ba / sc]), Ya); P2 = m2.predict(np.hstack([Zb, Bb / sc]))
            for B in (10, 16): res[(k, "ridge+today", B)].append(recall(P2, Ab, B))
            zb = (Bb - Bb.mean(1, keepdims=True)) / (Bb.std(1, keepdims=True) + 1e-6); zp = (P - P.mean(1, keepdims=True)) / (P.std(1, keepdims=True) + 1e-6)
            for w in (0.25, 0.5, 1.0):
                for B in (10, 16): res[(k, f"today+{w}ridge", B)].append(recall(zb + w * zp, Ab, B))
for key in sorted(res): print(f"k={key[0]} {key[1]:12s} recall@{key[2]:2d} = {100*np.mean(res[key]):5.1f}%  (blocks {len(res[key])})")
