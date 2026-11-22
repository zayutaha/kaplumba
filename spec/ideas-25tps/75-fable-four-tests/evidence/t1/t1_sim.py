#!/usr/bin/env python3
"""spec 75 / T1: adaptive verify length, offline (R1). Streams routes.jsonl once.

Cache model: per-pool LRU over (block, expert) using the arena slot counts and
slot bytes from spec 73 c1-a result.json (pools). Validated against csim's
LRU arena replay (csim: lru_misses 165913 vs trace 158178). Physical MB is
scaled by one constant k so that fixed R=8 reproduces the measured 745 MB/cycle
(spec.md ledger). Speculative reads are not modelled; k absorbs them (GUESS).

Policies (all simulated in the same pass, each with its own LRU state):
  fixed R=2..8, oracle (R = max(2, v_now)), P1 (R = clip(v_prev+1)),
  P2 (EMA of v, alpha 0.2), L (ledger marginal rule using history only),
  and mirrored sabotages S1 = mirror(P1), S2 = mirror(L): R' = 10 - R.
usage: python3 t1_sim.py ROUTES RESULT_JSON OUT_JSON
"""
import json, sys, collections, os

ROUTES, RESULT, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
TAU_BASE, MB_BASE, IDLE_MS, BUSY_GBPS = 2.43, 745.0, 25.3, 4.25
WARM = 20          # cycles used for history only (excluded from stats)
ROWS = 8
RMIN = 2

pinfo = json.load(open(RESULT))["pools"]
pool_of, pool_cap, pool_bytes = {}, {}, {}
for pid, (slots, arena_bytes, blocks) in pinfo.items():
    for b in blocks:
        pool_of[b] = pid
    pool_cap[pid] = max(1, int(round(slots * float(os.environ.get("CAP_SCALE", "1")))))
    pool_bytes[pid] = arena_bytes / slots

def clip(x):
    return max(RMIN, min(ROWS, x))

class Cache:
    def __init__(self):
        self.lru = {p: collections.OrderedDict() for p in pool_cap}
        self.hits = self.misses = 0
    def access(self, block, expert):
        p = pool_of[block]; d = self.lru[p]; key = (block, expert)
        if key in d:
            d.move_to_end(key); self.hits += 1; return 0.0
        d[key] = True; self.misses += 1
        if len(d) > pool_cap[p]:
            d.popitem(last=False)
        return pool_bytes[p] / 1e6   # MB

POL = {}
for R in range(2, ROWS + 1):
    POL[f"fixed_R{R}"] = {"kind": "fixed", "R": R}
POL["oracle"] = {"kind": "oracle"}
POL["P1_prev_accept"] = {"kind": "p1"}
POL["P2_ema"] = {"kind": "ema"}
POL["L_ledger_marginal"] = {"kind": "ledger"}
POL["S1_mirror_P1"] = {"kind": "mirror", "of": "P1_prev_accept"}
POL["S2_mirror_L"] = {"kind": "mirror", "of": "L_ledger_marginal"}
state = {n: {"cache": Cache(), "mb": [], "commit": [], "R": []} for n in POL}
vs_hist = []            # v per cycle (history only)
ema = None
Ssum = [0.0] * ROWS     # history count of [v > k]
msum = [0.0] * ROWS     # history sum of per-row marginal raw MB (REF = fixed R=8)
ref_rows = []           # per cycle REF per-row raw MB
nh = 0                  # history cycles

def decide_history(name):
    """Pre-verify decision, from history only (never this cycle's v or routes)."""
    kind = POL[name]["kind"]
    if kind == "fixed": return POL[name]["R"]
    if kind == "p1": return clip(vs_hist[-1] + 1) if vs_hist else ROWS
    if kind == "ema": return clip(round(ema) + 1) if ema is not None else ROWS
    if kind == "ledger":
        if nh < WARM: return ROWS
        # add row k iff S_k/tau_k > ms_k/T_k (local break-even of the ledger);
        # k_hat = 745 / mean(REF raw MB) uses history only.
        mbref = sum(sum(r) for r in ref_rows) / len(ref_rows)
        khat = MB_BASE / mbref
        mean_m = [msum[k] / nh for k in range(ROWS)]
        mean_S = [Ssum[k] / nh for k in range(ROWS)]
        R = RMIN
        for k in range(RMIN, ROWS):
            tau_k = sum(mean_S[:k])
            T_k = khat * sum(mean_m[:k]) / BUSY_GBPS + IDLE_MS
            ms_k = khat * mean_m[k] / BUSY_GBPS
            if tau_k > 0 and mean_S[k] / tau_k > ms_k / T_k:
                R = k + 1
            else:
                break
        return clip(R)
    raise ValueError(name)

def simulate(st, rows_by_block, R):
    mb = 0.0; ref = [0.0] * ROWS
    for b in range(48):
        seen = set()
        for k in range(R):
            for e in rows_by_block[b][k]:
                if e in seen: continue
                seen.add(e)
                m = st["cache"].access(b, e)
                mb += m; ref[k] += m
    return mb, ref

def run_cycle(v, rows_by_block):
    global ema, nh
    R_of = {}
    for n in POL:
        if POL[n]["kind"] == "oracle":
            R_of[n] = ROWS if os.environ.get("SAB_ORACLE") else clip(v)  # sabotage: oracle ignores acceptance
        elif POL[n]["kind"] == "mirror": continue
        else: R_of[n] = decide_history(n)
    for n in POL:
        if POL[n]["kind"] == "mirror": R_of[n] = clip(10 - R_of[POL[n]["of"]])
    ref_marg = None
    for n in POL:
        st = state[n]; R = R_of[n]
        mb, ref = simulate(st, rows_by_block, R)
        if n == "fixed_R8": ref_marg = ref
        st["mb"].append(mb); st["commit"].append(min(v, R)); st["R"].append(R)
    ref_rows.append(ref_marg)
    for k in range(ROWS):
        msum[k] += ref_marg[k]
        Ssum[k] += 1.0 if v > k else 0.0
    nh += 1
    vs_hist.append(v)
    ema = float(v) if ema is None else 0.2 * v + 0.8 * ema

nrec = 0; ncyc = 0; cyc_blocks = {}; cur_v = None
with open(ROUTES) as f:
    for line in f:
        d = json.loads(line)
        if d.get("type") != "routes": continue
        idx = nrec; nrec += 1
        b = idx % 48
        if b == 0:
            cyc_blocks = {}; cur_v = d["verify_rows"][0]
        sel = d["selected"]
        cyc_blocks[b] = [[x for x in sel[11 * k: 11 * k + 11] if x != 512] for k in range(ROWS)]
        if b == 47:
            assert len(cyc_blocks) == 48
            run_cycle(cur_v, [cyc_blocks[i] for i in range(48)])
            ncyc += 1

# Stats (skip warm-up cycles)
def stats(n):
    st = state[n]
    mb = st["mb"][WARM:]; cm = st["commit"][WARM:]; R = st["R"][WARM:]
    return dict(mean_R=sum(R) / len(R), commit=sum(cm) / len(cm), mb_raw=sum(mb) / len(mb),
                cache_miss=st["cache"].misses, cache_hit=st["cache"].hits)

raw = {n: stats(n) for n in state}
c8 = raw["fixed_R8"]
k_scale = MB_BASE / c8["mb_raw"]
lam = TAU_BASE / c8["commit"]
res = {}
for n, s in raw.items():
    tau = lam * s["commit"]
    mb = k_scale * s["mb_raw"]
    toks = tau * 1000.0 / (mb / BUSY_GBPS + IDLE_MS)
    res[n] = dict(mean_R=round(s["mean_R"], 3), tau=round(tau, 4), mb_per_cycle=round(mb, 2),
                  tok_s_model=round(toks, 4), miss_frac=round(s["cache_miss"] / (s["cache_miss"] + s["cache_hit"]), 4))
ref_tok = res["fixed_R8"]["tok_s_model"]
best_fixed = max((n for n in res if n.startswith("fixed")), key=lambda n: res[n]["tok_s_model"])
out = dict(cycles=ncyc, records=nrec, warm=WARM, k_scale=round(k_scale, 5), lam=round(lam, 5),
           v_mean_all=round(sum(vs_hist) / len(vs_hist), 4), commit_R8_mean=round(c8["commit"], 4),
           results=res, vs_fixed8={n: round(100 * (res[n]["tok_s_model"] / ref_tok - 1), 2) for n in res},
           best_fixed=best_fixed, vs_best_fixed={n: round(100 * (res[n]["tok_s_model"] / res[best_fixed]["tok_s_model"] - 1), 2) for n in res},
           p_row_accept=[round(sum(1 for v in vs_hist if v > k) / len(vs_hist), 4) for k in range(ROWS)])
out["cap_scale"] = float(os.environ.get("CAP_SCALE", "1"))
json.dump(out, open(OUT, "w"), indent=1)
print(json.dumps({k: out[k] for k in ["cycles", "records", "k_scale", "lam", "v_mean_all", "commit_R8_mean", "best_fixed", "p_row_accept"]}, indent=None))
for n in res:
    print(f"{n:22s} R={res[n]['mean_R']:6.3f} tau={res[n]['tau']:6.3f} MB={res[n]['mb_per_cycle']:8.1f} "
          f"tok/s={res[n]['tok_s_model']:7.3f} vsR8={out['vs_fixed8'][n]:+7.2f}% vsBest={out['vs_best_fixed'][n]:+7.2f}% miss={res[n]['miss_frac']}")
