#!/usr/bin/env python3
"""T6 trace replay: expert-cache upper bounds from a SPLASH_MOE_TRACE file (dev engine).

Per decode MoE record (one block, one verify cycle): tiles [[expert, rows]], live_grouped_routes (route = row *
routes_per_token + k), row_contexts [[request, cycle, lane, position]]. Shared experts (id >= experts) are always
resident and ignored.

Accepted rows: a row at logical position p is "accepted" if the next cycle of the same request starts at a position
> p (its input token was kept). The last cycle of a request counts all rows as accepted (conservative for the bound).

Policies (per pool, fixed slot counts, unit = one expert of the pool):
  LRU, LFU-with-aging (LRFU-like), OPT (Belady, perfect future knowledge; the best any demand cache can do).
Streams: "all" = every routed expert of the cycle (what the engine must compute), "accepted" = only experts routed by
accepted rows (a zero-waste speculative decoder that never touched rejected rows).
Bound: tok/s <= BW / (miss_bytes / tokens) with BW given (default 6.4 GB/s = best measured effective read rate).

Usage: cache_replay.py TRACE.jsonl --status STATUS.json [--bw 6.4e9] [--pool-scale 1.0]
"""
import argparse
import collections
import heapq
import json
import sys


def load(trace_path):
    recs = []
    with open(trace_path) as f:
        for line in f:
            if not line.startswith('{"type":"routes"'):
                continue
            r = json.loads(line)
            if r.get("phase") != "decode" or not r.get("row_contexts"):
                continue
            recs.append(r)
    return recs


def cycles_from(recs):
    """Return list of cycles: dict(key=(req,cycle), blocks={block: {"all": set, "acc": set}}, rows=[positions])."""
    by = collections.OrderedDict()
    for r in recs:
        routes = r["top_k"] + r["shared_slices"]
        experts = r["experts"]
        ctx = r["row_contexts"]
        tile_rows = r["tile_rows"]
        grouped = r["live_grouped_routes"]
        # live_grouped_routes lists only live rows of each tile in order -> walk tiles
        at = 0
        per_row = collections.defaultdict(set)
        for expert, nrows in r["tiles"]:
            for _ in range(nrows):
                route = grouped[at]
                at += 1
                if expert < experts:
                    per_row[route // routes].add(expert)
        for row, c in enumerate(ctx):
            key = (c[0], c[1])
            cyc = by.setdefault(key, {"req": c[0], "cycle": c[1], "pos": set(), "blocks": {}})
            cyc["pos"].add(c[3])
            b = cyc["blocks"].setdefault(r["block"], {})
            b.setdefault(c[3], set()).update(per_row.get(row, ()))
        del tile_rows
    cycles = list(by.values())
    # tokens produced and accepted positions
    nxt = {}
    for i in range(len(cycles) - 1, -1, -1):
        c = cycles[i]
        c["next_start"] = nxt.get(c["req"])
        nxt[c["req"]] = min(c["pos"])
    return cycles


def streams(cycles):
    """Per block: list of (cycle_index, set) for all and accepted. Tokens = sum accepted rows (+1 per cycle)."""
    all_s = collections.defaultdict(list)
    acc_s = collections.defaultdict(list)
    tokens = 0
    for i, c in enumerate(cycles):
        start = min(c["pos"])
        ns = c["next_start"]
        accepted = {p for p in c["pos"] if ns is None or p < ns}
        tokens += max(len(accepted), 1) if ns is not None else len(c["pos"])
        for b, rows in c["blocks"].items():
            a = set().union(*rows.values()) if rows else set()
            acc = set().union(*(rows[p] for p in rows if p in accepted)) if rows else set()
            all_s[b].append((i, a))
            acc_s[b].append((i, acc))
        del start
    return all_s, acc_s, tokens


def simulate(seq, slots, policy):
    """seq: list of sets (one per cycle). Returns (accesses, misses)."""
    accesses = misses = 0
    if policy == "OPT":
        # next-use index per (time, expert)
        flat = []
        for t, s in enumerate(seq):
            for e in s:
                flat.append((t, e))
        nxt_use = {}
        future = [0] * len(flat)
        for idx in range(len(flat) - 1, -1, -1):
            t, e = flat[idx]
            future[idx] = nxt_use.get(e, float("inf"))
            nxt_use[e] = t
        cache = {}
        heap = []  # (-next_use, expert)
        idx = 0
        for t, s in enumerate(seq):
            for e in s:
                nu = future[idx]
                idx += 1
                accesses += 1
                if e not in cache:
                    misses += 1
                    if len(cache) >= slots:
                        # evict farthest next use (lazy heap); never evict an expert used this cycle
                        while True:
                            negnu, victim = heapq.heappop(heap)
                            if victim in cache and cache[victim] == -negnu and victim not in s:
                                del cache[victim]
                                break
                            if victim in cache and cache[victim] == -negnu and victim in s:
                                heapq.heappush(heap, (negnu, victim))
                                # fall back: evict any other
                                other = next(v for v in cache if v not in s)
                                del cache[other]
                                break
                cache[e] = nu
                heapq.heappush(heap, (-nu, e))
        return accesses, misses
    cache = collections.OrderedDict()
    freq = {}
    for t, s in enumerate(seq):
        for e in s:
            accesses += 1
            if e in cache:
                cache.move_to_end(e)
                freq[e] = freq.get(e, 0) * 0.999 + 1
                continue
            misses += 1
            if len(cache) >= slots:
                if policy == "LRU":
                    for v in cache:
                        if v not in s:
                            del cache[v]
                            break
                else:  # LFU with aging
                    victim = min((v for v in cache if v not in s), key=lambda v: freq.get(v, 0))
                    del cache[victim]
            cache[e] = True
            freq[e] = freq.get(e, 0) * 0.999 + 1
    return accesses, misses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--status", required=True, help="a /status JSON (or harness record) for cache_pools")
    ap.add_argument("--bw", type=float, default=6.4e9)
    ap.add_argument("--pool-scale", type=float, default=1.0, help="multiply every pool's slot count")
    ap.add_argument("--policies", default="LRU,LFU,OPT")
    a = ap.parse_args()
    st = json.load(open(a.status))
    st = st.get("status_snapshot", st)
    pools = st["streamed_experts"]["cache_pools"]
    block_pool = {}
    for p in pools:
        for b in p["blocks"]:
            block_pool[b] = p
    recs = load(a.trace)
    cycles = cycles_from(recs)
    all_s, acc_s, tokens = streams(cycles)
    print(f"cycles {len(cycles)} tokens {tokens} tok/cycle {tokens / max(len(cycles), 1):.3f} blocks {len(all_s)}")
    for name, S in (("all", all_s), ("accepted", acc_s)):
        for pol in a.policies.split(","):
            acc_total = miss_total = 0
            miss_bytes = 0.0
            for p in pools:
                # one shared slot pool per layout: time steps = (cycle, block) in order, items = (block, expert)
                steps = {}
                for b in p["blocks"]:
                    for i, s in S.get(b, ()):
                        steps[(i, b)] = {(b, e) for e in s}
                seq = [steps[k] for k in sorted(steps)]
                slots = max(1, int(p["slots"] * a.pool_scale))
                per = p["arena_bytes"] / p["slots"]
                ac, mi = simulate(seq, slots, pol)
                acc_total += ac
                miss_total += mi
                miss_bytes += mi * per
            mbt = miss_bytes / tokens / 1e6
            print(f"stream={name:8s} policy={pol:4s} accesses/token {acc_total / tokens:7.1f} hit {1 - miss_total / max(acc_total, 1):.3f} "
                  f"miss MB/token {mbt:7.1f} -> bound {a.bw / (mbt * 1e6):5.1f} tok/s at {a.bw / 1e9:.1f} GB/s")


if __name__ == "__main__":
    sys.exit(main())
