"""Spec 21 offline analysis: drafter sampler alignment (presence penalty on the drafter q).

Data: ft4 heldout dump (target top-32 p per decode record; draft_reference.bin with
16 candidates/position, raw draft logits and today's post-filter q).
Only the dump is read. No model run.
"""
import json, os, struct, sys
import numpy as np

D = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/.kaplumba/scratch/draft-ft/ft4/heldout_dump")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(__file__), "results.json")
TEMP, TOP_P, PRESENCE = 0.7, 0.8, 1.5
R = 4  # tau(R=4): 3 proposals
rng = np.random.default_rng(0)

meta = json.load(open(os.path.join(D, "index.json")))
REC = meta["record_bytes"]
assert REC == 25880 and meta["topk"] == 32
dt = np.dtype({"names": ["req", "pos", "tok", "stage", "tk", "tp"],
               "formats": ["<u8", "<u8", "<u4", "<u2", ("<u4", (32,)), ("<f4", (32,))],
               "offsets": [0, 8, 16, 20, 25624, 25752], "itemsize": REC})
dec = {}  # req -> {pos: (tok, tk, tp)}
for c in meta["chunks"]:
    p = os.path.join(D, c["name"])
    n = (os.path.getsize(p) - 64) // REC
    a = np.memmap(p, dtype=dt, mode="r", offset=64, shape=(n,))
    m = np.asarray(a["stage"]) == 1  # decode records only (output tokens, verifier top-32)
    rq, ps, tok = np.asarray(a["req"])[m], np.asarray(a["pos"])[m], np.asarray(a["tok"])[m]
    tki, tpv = np.asarray(a["tk"])[m], np.asarray(a["tp"])[m]
    for i in range(len(rq)):
        # value = (token at pos, target top-32 ids, target top-32 probs)
        dec.setdefault(int(rq[i]), {})[int(ps[i])] = (int(tok[i]), tki[i], tpv[i])
    del a

# draft reference
dpath = os.path.join(D, "draft_reference.bin")
nd = (os.path.getsize(dpath) - 64) // 1364
cycles = []  # (req, apos, cand[7,16], raw[7,16], q[7,16])
with open(dpath, "rb") as f:
    f.seek(64)
    for _ in range(nd):
        raw = f.read(1364)
        req, apos = struct.unpack_from("<QQ", raw, 0)
        c = np.frombuffer(raw[20:468], dtype="<u4").reshape(7, 16).astype(np.int64)
        l = np.frombuffer(raw[468:916], dtype="<f4").reshape(7, 16).astype(np.float64)
        q = np.frombuffer(raw[916:1364], dtype="<f4").reshape(7, 16).astype(np.float64)
        cycles.append((int(req), int(apos), c, l, q))
print(f"decode records {sum(len(v) for v in dec.values())}, reqs {len(dec)}, draft cycles {len(cycles)}")


def nucleus(z):
    """engine order after temperature: softmax, keep smallest prefix with cum_before < TOP_P, renormalize."""
    z = z - z.max()
    p = np.exp(z); p /= p.sum()
    order = np.argsort(-p)
    cum = np.cumsum(p[order]) - p[order]
    keep = np.zeros_like(p, dtype=bool); keep[order[cum < TOP_P]] = True
    q = np.where(keep, p, 0.0)
    return q / q.sum()


def q_engine(logits):
    return nucleus(logits / TEMP)


def aligned_q(q_row, cand_row, ctx):
    """Presence-penalised proposal from the stored q (support = stored nonzero entries)."""
    keep = q_row > 0
    lq = np.full(len(q_row), -np.inf)
    lq[keep] = np.log(q_row[keep])
    pen = np.array([PRESENCE / TEMP if int(x) in ctx else 0.0 for x in cand_row])
    z = np.where(keep, lq - pen, -np.inf)
    zz = z[keep]
    e = np.exp(zz - zz.max())
    qq = np.zeros(len(q_row))
    qq[keep] = e / e.sum()  # renormalise over the stored support (no re-truncation: stored support is not top-p of unary)
    return qq


# validator: with no penalised token the aligned q must equal the stored q
_v = 0.0
for (_, _, c, l, q) in cycles[:300]:
    for t in range(7):
        _v = max(_v, np.abs(aligned_q(q[t], c[t], set()) - q[t]).max())
print(f"aligned_q identity check (no context) max|diff| {_v:.2e}")


# sanity: does today's q equal engine sampler on raw logits (no presence)?
chk = []
for (_, _, c, l, q) in cycles[:300]:
    for t in range(7):
        chk.append(np.abs(q_engine(l[t]) - q[t]).max())
print(f"[info] stored q vs unary-only sampler(raw_l): median {np.median(chk):.2e} max {np.max(chk):.2e} "
      "(large by design: engine q includes the chain edge term, which the dump does not store)")

rows = []  # per valid cycle
for (req, apos, c, l, q) in cycles:
    d = dec.get(req, {})
    T, P, valid = [], [], True
    for t in range(7):
        pos = apos + 1 + t
        if pos not in d:
            valid = False; break
        T.append(d[pos][1]); P.append(d[pos][2])
    if not valid or not all(np.sum(p) > 0.5 for p in P):
        continue
    T = np.array(T); P = np.array(P)
    alpha_today, alpha_al, top1_al = [], [], []
    for t in range(7):
        qt = dict(zip(c[t].tolist(), q[t].tolist()))
        alpha_today.append(sum(min(float(p), qt.get(int(x), 0.0)) for x, p in zip(T[t], P[t])))
        # aligned q: stored q keeps the edge terms (not in dump), so shift in log space:
        # presence 1.5 on the logit before /TEMP => -1.5/TEMP on log q of output-token candidates,
        # then re-truncate with top_p over the surviving support and renormalize.
        ctx = {d[pp][0] for pp in range(apos - 2000 if apos > 2000 else 0, apos + t + 1) if pp in d}
        qa = aligned_q(q[t], c[t], ctx)
        qm = dict(zip(c[t].tolist(), qa.tolist()))
        alpha_al.append(sum(min(float(p), qm.get(int(x), 0.0)) for x, p in zip(T[t], P[t])))
        top1_al.append(float(qa.max()))
    rows.append((np.array(alpha_today), np.array(alpha_al), np.array(top1_al)))

A_t = np.array([r[0] for r in rows]); A_a = np.array([r[1] for r in rows]); TOP = np.array([r[2] for r in rows])
N = len(rows)
print(f"valid cycles {N}")


def tau_r(al, r=R):
    k = r - 1; tau = 1.0; prod = 1.0
    for t in range(min(k, al.shape[-1])):
        prod = prod * al[..., t]
        tau = tau + prod
    return tau


def boot(vals, B=2000):
    idx = rng.integers(0, len(vals), size=(B, len(vals)))
    means = vals[idx].mean(axis=1)
    return float(vals.mean()), float(means.std(ddof=1))


res = {"cycles": N}
for name, A in [("today", A_t), ("aligned", A_a)]:
    pos_m = {}
    for t in range(3):
        m, se = boot(A[:, t]); pos_m[f"a{t+1}"] = [round(m, 4), round(se, 4)]
    tm, ts = boot(tau_r(A))
    res[name] = {**pos_m, "tau_r4": [round(tm, 4), round(ts, 4)]}
dtau = tau_r(A_a) - tau_r(A_t)
dm, ds = boot(dtau)
res["paired_delta_tau_r4"] = [round(dm, 4), round(ds, 4)]
print(json.dumps(res, indent=1))

# theta sweep for dynamic block length, decision on aligned top-1 prob, cap = 3 proposals.
sweep = {}
for theta in [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
    L = np.zeros(N, dtype=int)
    for i in range(N):
        n = 0
        while n < 3 and TOP[i, n] >= theta:
            n += 1
        L[i] = n
    tau_c = np.ones(N)
    for i in range(N):
        prod, tau = 1.0, 1.0
        for t in range(L[i]):
            prod *= A_a[i, t]; tau += prod
        tau_c[i] = tau
    m, se = boot(tau_c)
    sweep[str(theta)] = {"tau_r4": [round(m, 4), round(se, 4)], "mean_rows": round(float(1 + L.mean()), 3)}
res["theta_sweep"] = sweep
print("theta", json.dumps(sweep))

# bonus seeding estimate: consecutive cycles per request. accepted_i = apos_{i+1}-apos_i-1
byreq = {}
for i, (req, apos, *_ ) in enumerate(cycles):
    byreq.setdefault(req, []).append((apos, i))
prev_acc = np.full(N, -1)
row_index = {}  # map cycles idx -> row idx
ri = 0
for i, (req, apos, *_ ) in enumerate(cycles):
    pass
# rebuild valid-row mapping
valid_idx = []
for i, (req, apos, c, l, q) in enumerate(cycles):
    d = dec.get(req, {})
    if all((apos + 1 + t) in d for t in range(7)) and all(np.sum(d[apos + 1 + t][2]) > 0.5 for t in range(7)):
        valid_idx.append(i)
assert len(valid_idx) == N
vpos = {ci: k for k, ci in enumerate(valid_idx)}
for req, lst in byreq.items():
    lst.sort()
    for (a0, i0), (a1, i1) in zip(lst, lst[1:]):
        if i0 in vpos and i1 in vpos:
            acc = a1 - a0 - 1
            prev_acc[vpos[i1]] = acc
has = prev_acc >= 0
cold = has & (prev_acc == 0)
warm = has & (prev_acc >= 1)
res["bonus_seed"] = {"pairs": int(has.sum()), "cold_frac": round(float(cold.sum() / max(has.sum(), 1)), 4)}
if cold.sum() > 10 and warm.sum() > 10:
    a1c, a1w = A_a[cold, 0], A_a[warm, 0]
    res["bonus_seed"].update({"a1_after_reject": [round(a1c.mean(), 4), round(a1c.std(ddof=1) / np.sqrt(len(a1c)), 4)],
                             "a1_after_accept": [round(a1w.mean(), 4), round(a1w.std(ddof=1) / np.sqrt(len(a1w)), 4)]})
    # estimate: cold cycles' a1 lifted to warm level
    A_seed = A_a[has].copy(); c_mask = cold[has]
    A_seed[c_mask, 0] = a1w.mean()
    tau_now = tau_r(A_a[has]); tau_seed = tau_r(A_seed)
    res["bonus_seed"]["tau_r4_now_vs_seeded"] = [round(tau_now.mean(), 4), round(tau_seed.mean(), 4)]
print("bonus", json.dumps(res["bonus_seed"]))
json.dump(res, open(OUT, "w"), indent=1)
print("wrote", OUT)
