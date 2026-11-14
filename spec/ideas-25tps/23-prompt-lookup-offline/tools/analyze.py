"""Spec 23 T1b/T2: prompt-lookup (copy from context) offline stats and switch-policy tau estimate.
Input: ~/.kaplumba/scratch/prompt-lookup-23/*.npz (from extract.py). No model run.

Lookup at decode position t: key = last n tokens before t; match = most recent earlier occurrence j
(its next token index j < t); proposal = T[j..j+2] (R=4 -> 3 proposals, only known tokens).
run = leading proposals equal to the true T[t..]; matchlen = n + backward extension (cap 32).
Cycle model: a verify cycle emits 1 + accepted tokens. Lookup cycle: accepted = run (<=3).
DFlash cycle: accepted drawn from today's per-position acceptance ALPHA (90/61/35 %), independent of content.
Policy 'switch(n,L)': use lookup when matched and matchlen >= L, else DFlash.
"""
import json, os
import numpy as np

OUT = os.path.expanduser("~/.kaplumba/scratch/prompt-lookup-23")
NS = (2, 3, 4)
ALPHA = (0.90, 0.61, 0.35)
R_PROPOSALS = 3
LS = (2, 3, 4, 6, 8)
REPS = 200


def requests(name):
    z = np.load(f"{OUT}/{name}.npz")
    req, tok, stage = z["req"], z["tok"].astype(np.int64), z["stage"]
    cuts = np.flatnonzero(np.diff(req)) + 1
    for seg in np.split(np.arange(len(req)), cuts):
        yield int(req[seg[0]]), tok[seg].tolist(), stage[seg].tolist()


def scan(T, S, n):
    """Return dict t -> (matched, matchlen, run) for each decode position t >= n."""
    N = len(T)
    table, out = {}, {}
    for t in range(n, N):
        key = tuple(T[t - n:t])
        if S[t] == 1:
            j = table.get(key)
            if j is None:
                out[t] = (0, 0, 0)
            else:
                ml = n
                while ml < 32 and j - ml - 1 >= 0 and t - ml - 1 >= 0 and T[j - ml - 1] == T[t - ml - 1]:
                    ml += 1
                m_eff = min(R_PROPOSALS, t - j)
                run = 0
                while run < m_eff and t + run < N and T[j + run] == T[t + run]:
                    run += 1
                out[t] = (1, ml, run)
        table[key] = t
    return out


def dflash_accept(rng):
    a = 0
    for p in ALPHA:
        if rng.random() < p:
            a += 1
        else:
            break
    return a


def simulate(T, S, info, policy_L, rng):
    """Walk decode cycles; return (emitted_tokens, cycles, lookup_cycles)."""
    N = len(T)
    t = next((i for i in range(N) if S[i] == 1), N)
    emitted = cycles = look = 0
    while t < N:
        if S[t] != 1:
            t += 1
            continue
        m, ml, run = info.get(t, (0, 0, 0))
        if policy_L is not None and m and ml >= policy_L:
            a = min(run, R_PROPOSALS); look += 1
        else:
            a = dflash_accept(rng)
        step = 1 + a
        emitted += step; cycles += 1
        t += step
    return emitted, cycles, look


def main():
    summary = {}
    for name in ("train200k", "heldout"):
        reqs = list(requests(name))
        # req -> domain via done file order (req ids are sequential over prompts; checked by decode counts)
        done = [json.loads(l) for l in open(os.path.expanduser(
            "~/.kaplumba/scratch/draft-ft/data200k/done_prompts.jsonl" if name == "train200k"
            else "~/.kaplumba/scratch/draft-ft/ft4/heldout_done.jsonl")) if l.strip()]
        dec_counts = [sum(s == 1 for s in S) for _, _, S in reqs]
        match_frac = np.mean([d == o["output_tokens"] for d, o in zip(dec_counts, done)]) if len(done) == len(reqs) else float("nan")
        n_mismatch = sum(d != o["output_tokens"] for d, o in zip(dec_counts, done)) if len(done) == len(reqs) else -1
        dom = [o["domain"] for o in done] if len(done) == len(reqs) and n_mismatch == 0 else ["unknown"] * len(reqs)
        print(f"[{name}] reqs {len(reqs)} done {len(done)} decode-count match {match_frac} mismatches {n_mismatch}")
        res = {"reqs": len(reqs), "decode_tokens": int(sum(dec_counts)), "domain_mapping_ok": n_mismatch == 0,
               "lookup": {}, "policy": {}}
        classes = sorted(set(dom)) + ["ALL"]
        for n in NS:
            infos = [scan(T, S, n) for _, T, S in reqs]
            for cls in classes:
                idx = [i for i in range(len(reqs)) if cls == "ALL" or dom[i] == cls]
                rows = [v for i in idx for v in infos[i].values()]
                if not rows:
                    continue
                a = np.array(rows)
                m = a[:, 0] == 1
                mr = float(m.mean())
                run3 = a[m, 2]
                # P(run>=k | match) for k=1..3, and expected accepted run (cap 3)
                pk = [float((run3 >= k).mean()) for k in (1, 2, 3)] if m.any() else [0, 0, 0]
                buckets = {}
                for lo, hi in ((2, 3), (4, 7), (8, 15), (16, 99)):
                    sel = m & (a[:, 1] >= lo) & (a[:, 1] <= hi)
                    if sel.any():
                        buckets[f"{lo}-{hi}"] = [round(float(sel.sum() / len(a)), 4), round(float(a[sel, 2].mean()), 3)]
                res["lookup"][f"n{n}|{cls}"] = {"positions": len(a), "match_rate": round(mr, 4),
                    "E_run_cap3_given_match": round(float(run3.mean()), 3) if m.any() else 0,
                    "P_run_ge_1_2_3_given_match": [round(x, 3) for x in pk], "matchlen_buckets[frac_of_pos,E_run]": buckets}
        # switch policy vs DFlash-only, per class, averaged over REPS random DFlash draws
        for cls in classes:
            idx = [i for i in range(len(reqs)) if cls == "ALL" or dom[i] == cls]
            if not idx:
                continue
            base_t = []
            for rep in range(REPS):
                rng = np.random.default_rng(rep)
                e = c = 0
                for i in idx:
                    _, T, S = reqs[i]
                    ee, cc, _ = simulate(T, S, {}, None, rng)
                    e += ee; c += cc
                base_t.append(e / c)
            base = float(np.mean(base_t))
            res["policy"][f"dflash_only|{cls}"] = {"tau": round(base, 4), "sd_over_reps": round(float(np.std(base_t)), 4)}
            for n in (2, 3):
                infos = {i: scan(reqs[i][1], reqs[i][2], n) for i in idx}
                for L in LS:
                    taus, fr = [], []
                    for rep in range(REPS):
                        rng = np.random.default_rng(1000 + rep)
                        e = c = lk = 0
                        for i in idx:
                            _, T, S = reqs[i]
                            ee, cc, ll = simulate(T, S, infos[i], L, rng)
                            e += ee; c += cc; lk += ll
                        taus.append(e / c); fr.append(lk / c)
                    tau = float(np.mean(taus))
                    res["policy"][f"switch n{n} L>={L}|{cls}"] = {"tau": round(tau, 4),
                        "gain_pct_vs_dflash": round(100 * (tau / base - 1), 2),
                        "lookup_cycle_frac": round(float(np.mean(fr)), 4)}
        summary[name] = res
    json.dump(summary, open(f"{OUT}/results.json", "w"), indent=1)
    for name, res in summary.items():
        print(f"== {name}")
        for k, v in res["lookup"].items():
            print("L", k, v["positions"], v["match_rate"], v["E_run_cap3_given_match"], v["P_run_ge_1_2_3_given_match"])
        for k, v in res["policy"].items():
            print("P", k, v)


if __name__ == "__main__":
    main()
