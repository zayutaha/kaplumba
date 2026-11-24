"""spec 96 official two-tier scorer. usage: python3 score2t.py <policy.py> <author-id> [--quick]
Policy file defines class Policy(S, T) with optional methods (defaults = today's behaviour):
  fit(train)                      train: {layer: [(sel, dec, stats), ...]} TRAINING cycles only
  observe(layer, t, sel, dec, stats)   each cycle, after this cycle's lookups (past + present only)
  arena_victims(layer, t, cands, k)    -> k experts from cands (arena minus this cycle's experts) to evict
  tier_keep(layer, t, e)               -> bool: keep an arena-evicted expert in the OS-cache tier?
  tier_victims(layer, t, cands, k)     -> k experts to drop from the tier
sel = sorted expert ids used this cycle at this layer; stats = None | ("prefill", [512] share) | np[3,512]
(rows picking, routing-weight sum, picked by row 0) over live verify rows.
Metric: % of decode lookups (test half) served WITHOUT the SSD = arena hit + tier hit. Arena S=40 (~4 GB);
tier T=20/30 slots/layer (~2/3 GB of OS page cache), exclusive. PRIMARY = cross sc1->sc2 at S=40,T=30."""
import sys, os, json, ast, time, hashlib, fcntl, pickle, importlib.util, collections
import numpy as np
R = os.path.expanduser("~/.kaplumba/dev/r96"); TR = R + "/traces"
ALLOWED = {"numpy", "math", "collections", "heapq", "itertools", "functools", "random", "sklearn", "bisect", "dataclasses", "typing"}
def check_policy(path):
    src = open(path).read(); tree = ast.parse(src)
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""]
            for m in mods:
                if m.split(".")[0] not in ALLOWED: raise SystemExit(f"REJECTED: import {m} not allowed (allowed: {sorted(ALLOWED)})")
        if isinstance(n, ast.Name) and n.id in ("open", "exec", "eval", "__import__", "compile", "globals", "getattr"):
            raise SystemExit(f"REJECTED: use of {n.id} not allowed (no file access / dynamic code)")
    return hashlib.sha1(src.encode()).hexdigest()[:10]
def load(name):
    cp = f"{R}/cache/{name}.pkl"
    if os.path.exists(cp): return pickle.load(open(cp, "rb"))
    st = collections.defaultdict(list)
    for line in open(f"{TR}/{name}.routes.jsonl"):
        if not line.startswith('{"type":"routes"'): continue
        r = json.loads(line); raw = r.get("selected", []); dec = r["phase"] == "decode"
        sel = sorted({e for e in raw if 0 <= e < 512}); stats = None
        if not dec:
            s = np.zeros(512); np.add.at(s, np.array([e for e in raw if 0 <= e < 512], dtype=int), 1); stats = ("prefill", s / max(1, r.get("rows", 1)))
        elif "weight_bits" in r and r.get("rows"):
            per = len(raw) // r["rows"]; live = sum(r.get("verify_rows") or [r["rows"]])
            w = np.array(r["weight_bits"], dtype=np.uint32).view(np.float32); stats = np.zeros((3, 512))
            for row in range(min(live, r["rows"])):
                for k in range(per):
                    e = raw[row * per + k]
                    if 0 <= e < 512: stats[0, e] += 1; stats[1, e] += w[row * per + k]; stats[2, e] = max(stats[2, e], float(row == 0))
        if sel: st[r["block"]].append((sel, dec, stats))
    st = dict(st); tmp = cp + f".{os.getpid()}"; pickle.dump(st, open(tmp, "wb")); os.replace(tmp, cp); return st
def cut_of(cycles):
    d = [i for i, c in enumerate(cycles) if c[1]]; return d[len(d) // 2] if d else 0
class Today:                      # engine-like: decayed-count (0.5) arena eviction, tier keeps all, tier LRU
    def __init__(self, S, T): self.c = {}; self.tl = {}
    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
    def arena_victims(self, L, t, cands, k): c = self.c[L]; return sorted(cands, key=lambda e: c[e])[:k]
    def tier_keep(self, L, t, e): self.tl[(L, e)] = t; return True
    def tier_victims(self, L, t, cands, k): return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
def run(P, S, T, test, cut_mode):
    """time-major: cycle t of every layer (in layer order) before cycle t+1, so a policy at (L, t) has seen only
    cycles < t of all layers and cycle t of layers < L (what the engine knows when layer L routes)."""
    free = acc = 0; Ls = sorted(test); A = {L: set() for L in Ls}; Ti = {L: set() for L in Ls}
    cuts = {L: (cut_of(test[L]) if cut_mode else 0) for L in Ls}
    for t in range(max(len(c) for c in test.values())):
        for L in Ls:
            cyc = test[L]
            if t >= len(cyc): continue
            sel, dec, stats = cyc[t]; s = set(sel); a, ti = A[L], Ti[L]
            if dec and t >= cuts[L]: free += len(s & a) + len(s & ti); acc += len(s)
            ti -= s; a |= s
            P.observe(L, t, sel, dec, stats)
            if len(a) > S:
                cands = sorted(a - s); k = min(len(a) - S, len(cands))
                v = list(P.arena_victims(L, t, cands, k)) if k else []
                if len(set(v)) != k or not set(v) <= set(cands): raise SystemExit(f"INVALID arena_victims at L{L} t{t}: need {k} distinct from cands, got {v[:12]}")
                for e in v:
                    a.discard(e)
                    if T and P.tier_keep(L, t, e): ti.add(e)
            if len(ti) > T:
                cands = sorted(ti); k = len(ti) - T; v = list(P.tier_victims(L, t, cands, k))
                if len(set(v)) != k or not set(v) <= ti: raise SystemExit(f"INVALID tier_victims at L{L} t{t}")
                ti -= set(v)
    return 100.0 * free / max(1, acc)
def bound(S, T, test, cut_mode):            # Belady on combined capacity S+T (upper bound for any 2-tier policy)
    free = acc = 0; C = S + T
    for L, cyc in test.items():
        cut = cut_of(cyc) if cut_mode else 0; n = len(cyc); nxt = [None] * n; seen = {}
        for t in range(n - 1, -1, -1):
            nxt[t] = dict(seen)
            for e in cyc[t][0]: seen[e] = t
        cache = set()
        for t, (sel, dec, _) in enumerate(cyc):
            s = set(sel)
            if dec and t >= cut: free += len(s & cache); acc += len(s)
            cache |= s
            if len(cache) > C:
                cache = set(sorted(cache, key=lambda e: (e not in s, nxt[t].get(e, 10**9)))[:C])
    return 100.0 * free / max(1, acc)
def evaluate(make, quick=False):
    sc1, sc2 = load("sc1"), load("sc2"); out = {}
    trainh = lambda st: {L: c[:cut_of(c)] for L, c in st.items()}
    cfgs = [(40, 30)] if quick else [(40, 20), (40, 30), (40, 40)]
    for S, T in cfgs:
        for name, train, test, cm in ([("cross", sc1, sc2, True)] if quick else [("sc1", trainh(sc1), sc1, True), ("sc2", trainh(sc2), sc2, True), ("cross", sc1, sc2, True)]):
            P = make(S, T)
            if hasattr(P, "fit"): P.fit({L: list(c) for L, c in train.items()})
            out[f"{name}_S{S}_T{T}"] = round(run(P, S, T, test, cm), 2)
    return out
if __name__ == "__main__":
    path, author = sys.argv[1], sys.argv[2]; quick = "--quick" in sys.argv
    sha = check_policy(path); spec = importlib.util.spec_from_file_location("pol", path); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    base = {"Today": Today}; 
    class Mixed(Today):
        def __init__(self, S, T):
            super().__init__(S, T); self.p = mod.Policy(S, T)
            for m in ("fit", "observe", "arena_victims", "tier_keep", "tier_victims"):
                if hasattr(self.p, m): setattr(self, m, getattr(self.p, m))
            if hasattr(self.p, "observe") and not hasattr(self.p, "arena_victims"): pass
    slot = None
    for i in range(6):                       # at most 6 scorer runs at once machine-wide
        f = open(f"{R}/score/.slot{i}", "w")
        try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); slot = f; break
        except OSError: f.close()
    if slot is None:
        f = open(f"{R}/score/.slot0", "w"); fcntl.flock(f, fcntl.LOCK_EX); slot = f
    t0 = time.time(); res = evaluate(Mixed, quick)
    bp = f"{R}/score/baselines{'_quick' if quick else ''}.json"
    if os.path.exists(bp): bl = json.load(open(bp))
    else:
        bl = {"today": evaluate(Today, quick)}
        bl["bound"] = {k: round(bound(int(k.split('_S')[1].split('_')[0]), int(k.split('_T')[1]), load("sc2") if k.startswith(("cross", "sc2")) else load("sc1"), True), 2) for k in bl["today"]}
        json.dump(bl, open(bp, "w"))
    key = "cross_S40_T30"
    rec = {"time": time.strftime("%H:%M:%S"), "author": author, "policy": os.path.abspath(path), "sha": sha, "quick": quick,
           "primary": res[key], "today": bl["today"][key], "bound": bl["bound"][key], "gain": round(res[key] - bl["today"][key], 2),
           "all": res, "secs": round(time.time() - t0, 1)}
    print(json.dumps(rec))
    with open(f"{R}/board/leaderboard.jsonl", "a") as lb:
        fcntl.flock(lb, fcntl.LOCK_EX); lb.write(json.dumps(rec) + "\n")
