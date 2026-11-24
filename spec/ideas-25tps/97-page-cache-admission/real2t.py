"""REALISTIC two-tier (what macOS allows at no extra SSD reads): an expert enters the page-cache tier only when it is
read from SSD (cached read) — keep_copy decides; the copy then occupies the tier even while the expert is in the arena
(inclusive). Arena eviction cannot place anything. Tier eviction = policy (engine: drop pages via msync/F_NOCACHE-style
control) or OS LRU (today). Metric: % decode lookups not read from SSD. usage: real2t.py policy.py (Policy API of
score2t plus optional keep_copy(L,t,e)->bool; tier_victims as before)."""
import sys, importlib.util, numpy as np
sys.path.insert(0, __import__("os").path.dirname(__file__)); import score2t as S2
def run(P, S, T, test):
    free = acc = 0; Ls = sorted(test); A = {L: set() for L in Ls}; Ti = {L: set() for L in Ls}; cuts = {L: S2.cut_of(test[L]) for L in Ls}
    for t in range(max(len(c) for c in test.values())):
        for L in Ls:
            cyc = test[L]
            if t >= len(cyc): continue
            sel, dec, stats = cyc[t]; s = set(sel); a, ti = A[L], Ti[L]
            miss = s - a - ti
            if dec and t >= cuts[L]: free += len(s) - len(miss); acc += len(s)
            for e in s - a:                     # loaded into arena: from tier (page cache hit) or SSD
                if e in miss and T and (P.keep_copy(L, t, e) if hasattr(P, "keep_copy") else True): ti.add(e)
            a |= s; P.observe(L, t, sel, dec, stats)
            if hasattr(P, "tier_touch"): P.tier_touch(L, t, s & ti)
            if len(a) > S:
                cands = sorted(a - s); k = min(len(a) - S, len(cands)); v = P.arena_victims(L, t, cands, k)
                a -= set(v)
            if len(ti) > T:
                cands = sorted(ti); k = len(ti) - T; ti -= set(P.tier_victims(L, t, cands, k))
    return 100.0 * free / max(1, acc)
class TodayReal(S2.Today):                    # OS page cache = LRU by last touch (touch on page-cache read)
    def tier_touch(self, L, t, hits):
        for e in hits: self.tl[(L, e)] = t
    def keep_copy(self, L, t, e): self.tl[(L, e)] = t; return True
def ev(make):
    out = {}
    for name in ("sc1", "sc2"):
        st = S2.load(name)
        for T in (20, 30, 40):
            P = make(40, T)
            if hasattr(P, "fit"): P.fit({L: c[:S2.cut_of(c)] for L, c in st.items()})
            out[f"{name}_T{T}"] = run(P, 40, T, st)
    return {f"T{T}": round((out[f'sc1_T{T}'] + out[f'sc2_T{T}']) / 2, 2) for T in (20, 30, 40)}
if __name__ == "__main__":
    print("today-real (OS LRU, keep every copy):", ev(TodayReal))
    for p in sys.argv[1:]:
        S2.check_policy(p); sp = importlib.util.spec_from_file_location("p", p); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
        class Mx(TodayReal):
            def __init__(s, S, T):
                super().__init__(S, T); s.p = m.Policy(S, T)
                for k in ("fit", "observe", "arena_victims", "tier_victims", "keep_copy"):
                    if hasattr(s.p, k): setattr(s, k, getattr(s.p, k))
        print(p.split("/")[-1], ev(Mx))
