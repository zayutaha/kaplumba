"""Spec 78 — offline acceptance-ceiling audit for the drafter.

Read-only analysis of ~/.kaplumba/data/draft-proofreader. No model load, no build.
Run:  python3 -I bench/audit.py [out.json]
numpy is injected explicitly because -I drops the user site-packages directory.

All quantities are labelled in the emitted JSON:
  MEASURED = read straight from the dump files (with path:offset provenance)
  DERIVED  = arithmetic on MEASURED arrays (formula documented in report.md)
  GUESS    = none in this script (estimates live only in report.md, labelled)
"""
import json
import os
import struct
import sys
from collections import defaultdict

sys.path.insert(0, "/Users/zayaantaha/Library/Python/3.9/lib/python/site-packages")
import numpy as np

DATA = os.path.expanduser("~/.kaplumba/data/draft-proofreader")
REC = 25880          # index.json:13  (MEASURED)
DREC = 1364          # index.json:25  (MEASURED)
NCHUNK = 6275        # index.json:15  (MEASURED)
NCYC = 3154          # index.json:29  (MEASURED)
POS = 7              # index.json:27
CAND = 16            # index.json:28
SEED = 0
B = 2000             # bootstrap resamples
rng = np.random.default_rng(SEED)

# ----------------------------------------------------------------------------- load
meta = json.load(open(os.path.join(DATA, "index.json")))
assert meta["record_bytes"] == REC and meta["topk"] == 32
dt = np.dtype({"names": ["req", "pos", "tok", "stage", "tk", "tp"],
               "formats": ["<u8", "<u8", "<u4", "<u2", ("<u4", (32,)), ("<f4", (32,))],
               "offsets": [0, 8, 16, 20, 25624, 25752], "itemsize": REC})

# MEASURED: chunk-00000.bin, offset 64 + i*25880; fields per index.json/spec-21-analyze.py:19-21
committed = {}  # (req,pos) -> (tok, tids[32], tprob[32])
a = np.memmap(os.path.join(DATA, "chunk-00000.bin"), dtype=dt, mode="r", offset=64, shape=(NCHUNK,))
for i in range(len(a)):
    if int(a["stage"][i]) == 1:
        committed[(int(a["req"][i]), int(a["pos"][i]))] = (
            int(a["tok"][i]), a["tk"][i].copy(), a["tp"][i].copy())
del a

# MEASURED: draft_reference.bin, offset 64 + i*1364; layout per spec-68 verify_dump.py:141-145
cycles = []  # dict: req, apos, c[7,16], l[7,16], q[7,16], gap
with open(os.path.join(DATA, "draft_reference.bin"), "rb") as f:
    f.read(64)
    for _ in range(NCYC):
        raw = f.read(DREC)
        req, apos = struct.unpack_from("<QQ", raw, 0)
        c = np.frombuffer(raw[20:468], dtype="<u4").reshape(POS, CAND).astype(np.int64)
        l = np.frombuffer(raw[468:916], dtype="<f4").reshape(POS, CAND).astype(np.float64)
        q = np.frombuffer(raw[916:1364], dtype="<f4").reshape(POS, CAND).astype(np.float64)
        cycles.append({"req": int(req), "apos": int(apos), "c": c, "l": l, "q": q})

# ----------------------------------------------------------------------------- join (R1)
# MEASURED anchor ordering: cycles sorted by (req, apos); next anchor = apos + gap.
# gap = number of committed tokens produced by this cycle (adaptive row budget + rejection).
# A cycle "reaches" position j iff gap >= j: positions 1..j-1 were verified under the
# drafted prefix, so p at (req, apos+j) is the target distribution after that prefix.
byreq = defaultdict(list)
for cy in cycles:
    byreq[cy["req"]].append(cy)
for req, lst in byreq.items():
    lst.sort(key=lambda x: x["apos"])
    for i, cy in enumerate(lst):
        if i + 1 < len(lst):
            gap = lst[i + 1]["apos"] - cy["apos"]
        else:  # last cycle: count available consecutive committed records, cap at 7
            gap = 0
            while gap < POS and (req, cy["apos"] + 1 + gap) in committed:
                gap += 1
        cy["gap"] = gap

gap_hist = {int(g): int(sum(cy["gap"] == g for cy in cycles)) for g in range(1, POS + 1)}
reach = {j: int(sum(cy["gap"] >= j for cy in cycles)) for j in range(1, POS + 1)}

# Build per-position (q, p) arrays for the STRICT R1 join and for a RELAXED diagnostic.
# pv[n,16] = p mass on each of the 16 draft candidates; psum = sum(pv).
# pmiss = p mass outside the 16 candidates (unreachable in this support).
strict = {}
relaxed = {}
for j in range(1, POS + 1):
    t = j - 1
    sq, spv, spmiss, s_pm, s_tok, s_c0, s_cyc = [], [], [], [], [], [], []
    rq, rpv, rpmiss, r_tok, r_c0, r_cyc, r_has = [], [], [], [], [], [], []
    for cy in cycles:
        rec = committed.get((cy["req"], cy["apos"] + j))
        if rec is None:
            continue
        tok, tids, tp = rec
        pmap = {int(x): float(v) for x, v in zip(tids, tp) if v > 0}
        qrow = cy["q"][t]
        pv = np.array([pmap.get(int(x), 0.0) for x in cy["c"][t]])
        qt = int(cy["c"][t][int(np.argmax(qrow))])
        if cy["gap"] >= j:
            sq.append(qrow); spv.append(pv); spmiss.append(1.0 - pv.sum())
            s_pm.append(pmap); s_tok.append(tok); s_c0.append(int(cy["c"][t][0])); s_cyc.append(cy)
        # relaxed: any cycle with a committed record at this absolute position
        rq.append(qrow); rpv.append(pv); rpmiss.append(1.0 - pv.sum())
        r_tok.append(tok); r_c0.append(int(cy["c"][t][0])); r_cyc.append(cy); r_has.append(cy["gap"] >= j)
    def _mat(x, cols):
        return np.array(x).reshape(-1, cols)
    strict[j] = {"q": _mat(sq, CAND), "pv": _mat(spv, CAND), "miss": np.array(spmiss),
                 "pm": s_pm, "tok": s_tok, "c0": s_c0, "cyc": s_cyc,
                 "cand": [cy["c"][t].copy() for cy in s_cyc],
                 "qrow": [cy["q"][t].copy() for cy in s_cyc],
                 "lrow": [cy["l"][t].copy() for cy in s_cyc]}
    relaxed[j] = {"q": _mat(rq, CAND), "pv": _mat(rpv, CAND), "miss": np.array(rpmiss),
                  "tok": r_tok, "c0": r_c0, "cyc": r_cyc, "has": np.array(r_has)}

# ----------------------------------------------------------------------------- helpers
def overlap(q, pv):
    """DERIVED: alpha = sum_x min(q(x), p(x)) = 1 - TV(p,q); p(x)=0 outside the 16 candidates."""
    q = np.asarray(q, dtype=np.float64)
    pv = np.asarray(pv, dtype=np.float64)
    if q.size == 0:
        return np.array([], dtype=np.float64)
    return np.minimum(q, pv).sum(axis=-1)

def boot(vals):
    """DERIVED: mean and bootstrap SE (B=2000, seed 0) of a per-cycle quantity."""
    v = np.asarray(vals, dtype=np.float64)
    if len(v) == 0:
        return {"mean": None, "se": None, "n": 0}
    idx = rng.integers(0, len(v), size=(B, len(v)))
    m = v[idx].mean(axis=1)
    return {"mean": float(v.mean()), "se": float(m.std(ddof=1)), "n": int(len(v))}

def ceiling_support(d):
    """DERIVED: q' = p renormalised over the 16 candidates => alpha = p-mass on candidates."""
    return d["pv"].sum(axis=-1)  # == sum min(p/Z, p) with Z = pv.sum

def ceiling_mode(d, within=False):
    """DERIVED: one-hot on argmax p -> alpha = max p (within support: max pv)."""
    if len(d["pv"]) == 0:
        return np.array([])
    # full p is needed for the any-token mode; reconstruct p on candidates plus miss mass.
    # max p over the full 32-token support is max(pv); the miss mass is spread over tokens
    # outside the candidate set and can only raise the mode if a single outside token holds
    # it all. We store that separately below (p['pm']); here use max(pv) as the within-support
    # mode and the true max over stored p for the unrestricted mode.
    return d["pv"].max(axis=-1)

def ceiling_mode_full(j, d):
    return np.array([max(pm.values()) if pm else 0.0 for pm in d["pm"]])

def calibrate(d):
    """DERIVED: fit inference-only q transforms on half the cycles, score on the other half.

    Family A: power of today's probabilities q^gamma, mixed with uniform/16 by weight w.
    Family B: temperature T of the stored raw draft logits l (softmax(l/T) over the 16
              candidates), mixed with today's q by weight w.
    Both are inference-only (use q and l only, never p). Best family/parameters by train
    mean alpha; reported alpha is the HELD-OUT test mean, so the fit cannot inflate it.
    """
    if len(d["q"]) < 20:
        return None
    q, pv, l = d["q"], d["pv"], np.array(d["lrow"], dtype=np.float64)
    n = len(q)
    perm = rng.permutation(n)
    tr, te = perm[: n // 2], perm[n // 2:]
    ws = [0.0, 0.25, 0.5, 0.75, 1.0]
    best = (-1, None, None, None, None)
    for g in [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]:
        qg = np.power(q, g); qg = qg / qg.sum(axis=-1, keepdims=True)
        for w in ws:
            qc = w * qg + (1 - w) / CAND
            sc = overlap(qc[tr], pv[tr]).mean()
            if sc > best[0]:
                best = (sc, "power_uniform", g, w, None)
    for T in [0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0]:
        z = l - l.max(axis=-1, keepdims=True)
        e = np.exp(z / T); e = e / e.sum(axis=-1, keepdims=True)
        for w in ws:
            qc = w * e + (1 - w) * q
            sc = overlap(qc[tr], pv[tr]).mean()
            if sc > best[0]:
                best = (sc, "logit_temp_mix_q", None, w, T)
    _, fam, g, w, T = best
    if fam == "power_uniform":
        qg = np.power(q, g); qg = qg / qg.sum(axis=-1, keepdims=True)
        qc = w * qg + (1 - w) / CAND
    else:
        z = l - l.max(axis=-1, keepdims=True)
        e = np.exp(z / T); e = e / e.sum(axis=-1, keepdims=True)
        qc = w * e + (1 - w) * q
    return {"family": fam, "gamma": g, "w": w, "T": T,
            "train_alpha": float(overlap(qc[tr], pv[tr]).mean()),
            "test_alpha": float(overlap(qc[te], pv[te]).mean()),
            "today_test": float(overlap(q[te], pv[te]).mean())}

# ----------------------------------------------------------------------------- R2/R3
result = {"labels": {
    "MEASURED": "read from dump files (path:offset cited in report.md)",
    "DERIVED": "arithmetic over MEASURED arrays; formula stated in report.md",
    "GUESS": "estimate with no measurement; only in report.md"},
    "data": DATA,
    "join": {"gap_histogram": gap_hist, "reach_gap_ge_j": reach,
             "rule": "valid at j iff next_anchor - apos = gap >= j"}}

r2, r3 = {}, {}
for j in range(1, POS + 1):
    d = strict[j]
    a_today = overlap(d["q"], d["pv"])
    r2[str(j)] = {"alpha_today": boot(a_today),
                  "alpha_today_all_cycles_relaxed": boot(overlap(relaxed[j]["q"], relaxed[j]["pv"]))}

    sup = ceiling_support(d)
    mode_in = ceiling_mode(d)
    mode_full = ceiling_mode_full(j, d)
    cal = calibrate(d)
    r3[str(j)] = {
        "support": boot(sup),
        "mode_within_16": boot(mode_in),
        "mode_any_token": boot(mode_full),
        "calibration": cal,
    }

    # R3d: conditioning split -- earlier drafted (committed) tokens == argmax of own q
    if j == 1:
        r3[str(j)]["cond_split"] = {"all_vacuous": boot(a_today)}
    else:
        qs, toks, cys = d["q"], d["tok"], d["cyc"]
        ok = np.ones(len(cys), dtype=bool)
        for t in range(j - 1):
            for i, cy in enumerate(cys):
                qr = cy["q"][t]
                argq = int(cy["c"][t][int(np.argmax(qr))])
                rec = committed.get((cy["req"], cy["apos"] + 1 + t))
                ok[i] &= (rec is not None and rec[0] == argq)
        av = overlap(qs, d["pv"])
        r3[str(j)]["cond_split"] = {
            "earlier_match_argmax_q": boot(av[ok]),
            "earlier_mismatch_argmax_q": boot(av[~ok]),
            "n_match": int(ok.sum()), "n_mismatch": int((~ok).sum())}

result["R2"] = r2
result["R3"] = r3

# Diagnostic only: positions 5-7 have ZERO strict-valid cycles (cycle gap <= 4).
# Report the relaxed join (any cycle with a committed record at apos+j) so all seven
# positions have a number, clearly flagged as NOT satisfying R1's acceptance condition.
result["R3_relaxed_diagnostic_j5_7"] = {}
for j in (5, 6, 7):
    d = relaxed[j]
    result["R3_relaxed_diagnostic_j5_7"][str(j)] = {
        "n": len(d["q"]),
        "today": boot(overlap(d["q"], d["pv"])),
        "support": boot(d["pv"].sum(axis=-1)),
        "mode_within_16": boot(d["pv"].max(axis=-1)),
    }

# ----------------------------------------------------------------------------- R4 sabotage
sab = {}
for j in range(1, POS + 1):
    d = strict[j]
    if len(d["q"]) < 10:
        sab[str(j)] = {"mean": None, "n": len(d["q"])}
        continue
    perm = rng.permutation(len(d["q"]))
    # Shuffle the p DISTRIBUTION across cycles by token identity: cycle i's q is
    # scored against donor cycle perm[i]'s p map, looked up on cycle i's candidate
    # token ids. Do NOT permute the pv matrix (its columns are rank-aligned, which
    # would preserve the spurious "mass on rank 0" correlation and fail to collapse).
    a_sab = []
    for i, pm in enumerate(d["pm"]):
        donor = d["pm"][perm[i]]
        cand = d["cand"][i]
        qi = d["qrow"][i]
        a_sab.append(sum(min(float(qi[k]), float(donor.get(int(cand[k]), 0.0)))
                         for k in range(CAND)))
    sab[str(j)] = {**boot(np.array(a_sab)), "today_mean": r2[str(j)]["alpha_today"]["mean"]}
result["R4_sabotage_shuffle_p"] = sab

# ----------------------------------------------------------------------------- R5 ledger
# tok/s = tau*1000 / ((222 + 196*K)/4.25 + 25.3)   [M constants: spec 77 report.md:15-17]
# tau(K) = 1 + sum_{j=1}^{K-1} prod_{i=1}^j alpha_i  (K rows -> K-1 proposals)
def ledger(alphas):
    out = []
    for K in range(1, len(alphas) + 2):
        tau, prod = 1.0, 1.0
        for al in alphas[: K - 1]:
            prod *= al
            tau += prod
        ms = (222 + 196 * K) / 4.25 + 25.3
        tgs = tau * 1000 / ms
        out.append({"K": K, "tau": round(tau, 4), "ms": round(ms, 3), "tok_s": round(tgs, 3)})
    return out

def pick_best(lst):
    ok = [x for x in lst if x["tok_s"] is not None]
    return max(ok, key=lambda x: x["tok_s"]) if ok else None

# alpha arrays up to the last position with strict data
alphas = {}
for name, key in [("today", "alpha_today"), ("support", "support"),
                  ("mode_within_16", "mode_within_16"), ("mode_any_token", "mode_any_token")]:
    src = r2 if key == "alpha_today" else r3
    alphas[name] = [src[str(j)][key]["mean"]
                    for j in range(1, POS + 1) if src[str(j)][key]["n"] > 0]
cal_alphas = []
for j in range(1, POS + 1):
    c = r3[str(j)]["calibration"]
    cal_alphas.append(c["test_alpha"] if c else None)
# ledger for calibration uses only the positions with strict data (j=1..4)
alphas["calibration_heldout"] = [v for v in cal_alphas[:4] if v is not None]

r5 = {"per_ceiling_ledger": {}, "best_K": {}, "alpha_series": alphas}
for name, vals in alphas.items():
    if any(v is None for v in vals):
        r5["per_ceiling_ledger"][name] = "insufficient data"
        continue
    led = ledger(vals)
    r5["per_ceiling_ledger"][name] = led
    r5["best_K"][name] = pick_best(led)
result["R5"] = r5

out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "audit_results.json")
json.dump(result, open(out, "w"), indent=1, default=str)
print("wrote", out)
print("join reach:", reach, "gap hist:", gap_hist)
for j in range(1, POS + 1):
    print(f"pos {j}: today {r2[str(j)]['alpha_today']} sup {r3[str(j)]['support']} "
          f"mode16 {r3[str(j)]['mode_within_16']['mean']} "
          f"modeany {r3[str(j)]['mode_any_token']['mean']}")
print("best K:", r5["best_K"])
