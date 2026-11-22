#!/usr/bin/env python3
"""spec 75 / T2: offline cold-row analysis (R2).

Streams routes.jsonl (69-ten-gb-no-loss oracle), replays a two-tier residency proxy:
  * arena: per-pool LRU over (block, expert), slot counts from the 10.7 GB trace pool_init
    (73-decode-2x-verified/evidence/p0/trace.slots.jsonl lines 1-7);
  * page cache: byte-capacity LRU over (block, expert), C = 2.5 GB (csim.py calibration),
    expert region = 2,228,224 B (sum of the three projection reads, trace read_start events).
For each (cycle, row k>=1): novel physical misses in blocks 0-5 (early) and 6-47 (late), where
novel = needed by row k, not needed by rows < k in the same block, and in neither tier at block start.
Outputs Pearson/Spearman (overall and per row), abort sweep if r>=0.40, optional sabotage.
usage: t2_cold_row.py [--sabotage shuffle_late] [--out DIR]
"""
import json, sys, collections, random, argparse, math, os

ROUTES = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl"
POOLS = {  # pool -> (slots, blocks) from trace pool_init
    0: (368, [0, 7, 14, 16, 18, 22, 31, 33, 37, 38, 41, 42, 43, 46]),
    1: (320, [1, 8, 10, 13, 36]),
    2: (394, [2, 3, 4, 5, 6, 9, 11, 15, 19, 23, 24, 26, 32, 34, 39]),
    3: (320, [12, 20, 30]),
    4: (320, [17, 25, 27, 28, 29, 35, 40, 44, 45]),
    5: (320, [21]),
    6: (320, [47]),
}
S = 655360 + 638976 + 933888      # bytes per expert region (3 projections)
C_PAGE = 2.5e9                    # page-cache capacity (csim.py calibration)
EARLY = range(0, 6)               # blocks 0-5
NB = 48
TAU = 2.43; BUSY = 4.25; IDLE = 25.3; BASE_MB = 745.0   # P0 ledger


def pearson(x, y):
    n = len(x); mx = sum(x) / n; my = sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x); syy = sum((b - my) ** 2 for b in y)
    return sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else float("nan")


def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for t in range(i, j + 1):
            r[order[t]] = avg
        i = j + 1
    return r


def spearman(x, y):
    return pearson(ranks(x), ranks(y))


def replay(path):
    """Return per-cycle arrays: early[c][k], late[c][k] (k=0..7), v[c], and physical MB/cycle."""
    pool_of = {b: p for p, (_, bl) in POOLS.items() for b in bl}
    slots = {p: s for p, (s, _) in POOLS.items()}
    arenas = {p: collections.OrderedDict() for p in POOLS}
    pc = collections.OrderedDict()
    pc_cap = int(C_PAGE // S)
    cur = None; blocks_buf = {}
    early, late, vrows, phys_per_cycle = [], [], [], []
    phys_cycle = 0; arena_miss_cycle = 0; arena_miss_tot = 0; pc_hit_tot = 0; phys_tot = 0
    n_rec = 0; bad = 0

    def do_block(blk, rows_sel):
        nonlocal phys_cycle, arena_miss_cycle, arena_miss_tot, pc_hit_tot, phys_tot
        arena = arenas[pool_of[blk]]; cap = slots[pool_of[blk]]
        needs = [set(s) for s in rows_sel]
        novel_miss = [0] * 8
        seen = set()
        for k in range(8):
            nov = needs[k] - seen
            novel_miss[k] = sum(1 for e in nov if (blk, e) not in arena and (blk, e) not in pc)
            seen |= needs[k]
        # physical bytes = misses over all rows
        phys = sum(novel_miss)
        phys_cycle += phys; phys_tot += phys
        arena_miss_tot += sum(1 for k in range(8) for e in needs[k] if (blk, e) not in arena)
        # update state (rows in order)
        for k in range(8):
            for e in sorted(needs[k]):
                key = (blk, e)
                if key in arena:
                    arena.move_to_end(key); continue
                if key in pc:
                    pc.move_to_end(key); pc_hit_tot += 1
                else:
                    pc[key] = True
                    while len(pc) > pc_cap:
                        pc.popitem(last=False)
                arena[key] = True
                while len(arena) > cap:
                    arena.popitem(last=False)
        return novel_miss

    def flush_cycle(blocks):
        e_row = [0] * 8; l_row = [0] * 8
        for blk in range(NB):
            nm = blocks[blk]
            tgt = e_row if blk in EARLY else l_row
            for k in range(8):
                tgt[k] += nm[k]
        early.append(e_row); late.append(l_row)

    v_cycle = None
    with open(path) as fh:
        for line in fh:
            d = json.loads(line)
            if d.get("type") != "routes":
                continue
            n_rec += 1
            sel = d["selected"]; c = d["number"] // NB; b = d["block"]
            if d["rows"] != 8 or len(sel) != 88 or any(sel[11 * k + 10] != 512 for k in range(8)):
                bad += 1
            rows_sel = [[x for x in sel[11 * k:11 * k + 10] if x != 512] for k in range(8)]
            if d["number"] % NB != b:
                raise SystemExit("order assumption broken at number %d" % d["number"])
            if cur is None:
                cur = c; blocks_buf = {}
            if c != cur:
                flush_cycle(blocks_buf); vrows.append(v_cycle)
                phys_per_cycle.append(phys_cycle)
                phys_cycle = 0; blocks_buf = {}; cur = c
            v_cycle = d["verify_rows"][0]
            blocks_buf[b] = do_block(b, rows_sel)
    if blocks_buf:
        flush_cycle(blocks_buf); vrows.append(v_cycle); phys_per_cycle.append(phys_cycle)
    return dict(early=early, late=late, v=vrows, phys=phys_per_cycle, n_rec=n_rec, bad=bad,
                pc_hits=pc_hit_tot, phys_tot=phys_tot, arena_miss_tot=arena_miss_tot)


def abort_eval(early, late, v, theta, late_src=None):
    """Abort suffix from first row k>=1 with early_k > theta. Returns per-cycle saved MB, lost tokens."""
    saved = []; lost = []; aborted_cnt = 0
    ls = late_src if late_src is not None else late
    for c in range(len(early)):
        k_ab = None
        for k in range(1, 8):
            if early[c][k] > theta:
                k_ab = k; break
        if k_ab is None:
            saved.append(0.0); lost.append(0.0); continue
        aborted_cnt += 1
        saved.append(sum(ls[c][j] for j in range(k_ab, 8)) * S / 1e6)
        lost.append(max(0, v[c] - k_ab))
    return saved, lost, aborted_cnt


def net_toks(mb, tau):
    return tau * 1000 / (mb / BUSY + IDLE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sabotage", choices=["none", "shuffle_late"], default="none")
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--pc-gb", type=float, default=2.5, help="page-cache capacity in GB (calibration probe)")
    a = ap.parse_args()
    global C_PAGE
    C_PAGE = a.pc_gb * 1e9
    R = replay(ROUTES)
    early, late, v = R["early"], R["late"], R["v"]
    ncyc = len(early)
    print("cycles", ncyc, "records", R["n_rec"], "malformed", R["bad"])
    print("model physical MB/cycle (demand only, arena+PC proxy): %.1f" % (sum(R["phys"]) / ncyc * S / 1e6))
    print("mean verify_rows v: %.3f" % (sum(v) / ncyc))
    if a.sabotage == "shuffle_late":
        rng = random.Random(a.seed)
        flat = [(c, k) for c in range(ncyc) for k in range(1, 8)]
        vals = [late[c][k] for c, k in flat]
        rng.shuffle(vals)
        late_s = [row[:] for row in late]
        for (c, k), val in zip(flat, vals):
            late_s[c][k] = val
        late = late_s
    X, Y, K = [], [], []
    for c in range(ncyc):
        for k in range(1, 8):
            X.append(early[c][k]); Y.append(late[c][k]); K.append(k)
    res = {"sabotage": a.sabotage, "n_samples": len(X), "overall_pearson": pearson(X, Y),
           "overall_spearman": spearman(X, Y), "per_row": {}}
    for k in range(1, 8):
        xs = [early[c][k] for c in range(ncyc)]; ys = [late[c][k] for c in range(ncyc)]
        res["per_row"][k] = {"pearson": pearson(xs, ys), "spearman": spearman(xs, ys),
                             "mean_early": sum(xs) / ncyc, "mean_late": sum(ys) / ncyc}
    print("sabotage=%s  overall Pearson r=%.3f  Spearman rho=%.3f  n=%d" % (
        a.sabotage, res["overall_pearson"], res["overall_spearman"], len(X)))
    for k in range(1, 8):
        p = res["per_row"][k]
        print("  row %d: r=%.3f rho=%.3f mean early=%.1f late=%.1f" % (k, p["pearson"], p["spearman"],
              p["mean_early"], p["mean_late"]))
    rr = res["overall_pearson"]
    res["verdict_R2"] = "KILL" if rr < 0.25 else ("ABORT_SIM" if rr >= 0.40 else "UNCLEAR_0.25_0.40")
    print("R2 gate (r<0.25 kill, r>=0.40 simulate): %s" % res["verdict_R2"])
    if rr >= 0.40 or a.sabotage != "none":   # sabotage: sim forced so the gain can be seen to vanish
        base_mb = sum(R["phys"]) / ncyc * S / 1e6
        base_v = sum(v) / ncyc
        sweep = []
        allearly = sorted(set(early[c][k] for c in range(ncyc) for k in range(1, 8)))
        qs = sorted(set(allearly[int(q * (len(allearly) - 1))] for q in [i / 20 for i in range(20)]))
        for th in qs:
            sv, lo, nab = abort_eval(early, late, v, th)
            s_mb = sum(sv) / ncyc; l_tok = sum(lo) / ncyc
            base_t = net_toks(BASE_MB, TAU)
            scale = BASE_MB / base_mb
            mb_after = BASE_MB - s_mb * scale
            tau_after = TAU * (base_v - l_tok) / base_v
            sweep.append({"theta": th, "aborted_frac": nab / ncyc, "saved_MB_model": s_mb,
                          "saved_MB_scaled": s_mb * scale, "lost_tokens_per_cycle": l_tok,
                          "net_toks": net_toks(mb_after, tau_after), "gain_pct": 100 * (net_toks(mb_after, tau_after) / base_t - 1)})
        for s in sweep:
            print("  theta=%5.1f abort=%.2f saved(model)=%.1f MB saved(scaled)=%.1f lost tok=%.3f net=%.2f tok/s (%+.2f%%)" % (
                s["theta"], s["aborted_frac"], s["saved_MB_model"], s["saved_MB_scaled"], s["lost_tokens_per_cycle"], s["net_toks"], s["gain_pct"]))
        res["abort_sweep"] = sweep
        res["baseline_model_MB"] = base_mb; res["baseline_v"] = base_v
        res["baseline_tok_s_ledger"] = net_toks(BASE_MB, TAU)
    res["model"] = {"S_bytes": S, "pc_cap_regions": int(C_PAGE // S), "cycles": ncyc,
                    "pc_hits": R["pc_hits"], "arena_miss_total": R["arena_miss_tot"]}
    with open(os.path.join(a.out, "result_%s_pc%s.json" % (a.sabotage, a.pc_gb)), "w") as fh:
        json.dump(res, fh, indent=1, default=float)


if __name__ == "__main__":
    main()
