#!/usr/bin/env python3
"""Offline replay gate for the token-keyed prefetch table (spec/splash-token-prefetch-table).

Per layer: LRU residency (S slots) driven by the real routes; the table predicts, from the
cycle's input tokens (anchor + drafts, known before the layer runs), which experts to read
early. Reports recall of demand misses, precision of issued reads, MB/token.
Usage: token_table_replay.py [--thr 0.6] [--layers 3] [--slots 93] [--entries N] pkl...
(each pkl = one session; --concat joins all pkls into one long session)
"""
import pickle, sys, argparse, collections

EXPERT_MB = 2.1

class LRU:
    def __init__(s, n): s.n = n; s.d = collections.OrderedDict()
    def has(s, e): return e in s.d
    def touch(s, e):
        if e in s.d: s.d.move_to_end(e)
        else:
            if len(s.d) >= s.n: s.d.popitem(last=False)
            s.d[e] = 1

class Table:
    """Python twin of runtime/model/TokenExpertTable.hpp (4-way sets, 12 (expert,count) pairs, halve at 15).
    predict() returns experts with count*1000 >= permille*n, highest count first (stable by slot)."""
    WAYS, PAIRS, MAXC, HALVE = 4, 12, 15, 15
    def __init__(s, permille, entries, mode='cnt'):
        s.permille = permille
        s.sets = max((entries or (1 << 18)) // s.WAYS, 1)
        s.ways = {}          # (set, way) -> dict(token, stamp, n, pairs=[[expert,count]])
        s.clock = 0; s.evictions = 0
    def _set(s, tok): return (tok * 2654435761 & 0xFFFFFFFF) % s.sets
    def _find(s, tok):
        st = s._set(tok)
        for w in range(s.WAYS):
            e = s.ways.get((st, w))
            if e and e['token'] == tok: return e
        return None
    def predict(s, tok):
        e = s._find(tok)
        if e is None: return ()
        sel = [(i, p) for i, p in enumerate(e['pairs']) if p[1] * 1000 >= s.permille * e['n']]
        sel.sort(key=lambda ip: -ip[1][1])
        return tuple(p[0] for _, p in sel)
    def learn(s, tok, exps):
        e = s._find(tok)
        if e is None:
            st = s._set(tok); victim = None
            for w in range(s.WAYS):
                if (st, w) not in s.ways: victim = w; break
            if victim is None:
                victim = min(range(s.WAYS), key=lambda w: (s.ways[(st, w)]['stamp'], w))
                s.evictions += 1
            e = {'token': tok, 'stamp': 0, 'n': 0, 'pairs': []}
            s.ways[(st, victim)] = e
        s.clock += 1; e['stamp'] = s.clock
        e['n'] = min(e['n'] + 1, 255)
        for x in exps:
            for p in e['pairs']:
                if p[0] == x:
                    if p[1] < s.MAXC: p[1] += 1
                    break
            else:
                if len(e['pairs']) < s.PAIRS: e['pairs'].append([x, 1])
                else:
                    wk = min(range(s.PAIRS), key=lambda i: (e['pairs'][i][1], i))
                    e['pairs'][wk] = [x, 1]
        if e['n'] >= s.HALVE:
            e['n'] = (e['n'] + 1) // 2
            for p in e['pairs']: p[1] = (p[1] + 1) // 2

def run(sessions, layers, slots, thr, entries, mode, use_table=True, learn='valid', lookup='all'):
    res = {L: collections.Counter() for L in range(layers)}
    for sess in sessions:
        caches = [LRU(slots) for _ in range(layers)]
        tabs = [Table(int(round(thr * 1000)), entries, mode) for _ in range(layers)]
        for cyc in sess:
            for L in range(layers):
                c = res[L]
                need = set()
                for tok, valid, exps in cyc['rows']: need.update(exps[L])
                issued = set()
                if use_table:
                    for ri, (tok, valid, exps) in enumerate(cyc['rows']):
                        if lookup == 'anchor' and ri: break
                        for x in tabs[L].predict(tok):
                            if not caches[L].has(x): issued.add(x)
                    for x in issued: caches[L].touch(x)
                misses = [x for x in need if not caches[L].has(x)]
                # baseline-miss set = need not in cache before prefetch
                c['issued'] += len(issued); c['useful'] += len(issued & need)
                c['miss_after'] += len(misses)
                c['need'] += len(need)
                for x in need: caches[L].touch(x)
                c['tokens'] += cyc['retained']
                if use_table:
                    for tok, valid, exps in cyc['rows']:
                        if valid or learn == 'all': tabs[L].learn(tok, exps[L])
    return res

def baseline_misses(sessions, layers, slots):
    r = run(sessions, layers, slots, 0, 0, 'cnt', use_table=False)
    return {L: r[L]['miss_after'] for L in r}, {L: r[L]['tokens'] for L in r}

def report(name, sessions, a):
    bm, toks = baseline_misses(sessions, a.layers, a.slots)
    r = run(sessions, a.layers, a.slots, a.thr, a.entries, a.mode, learn=a.learn, lookup=a.lookup)
    print(f'== {name}: tokens {toks[0]}  thr={a.thr} mode={a.mode} entries={a.entries} slots={a.slots}')
    print(' L  base_miss/tok  miss_after/tok  recall  precision  issued_MB/tok  wasted_MB/tok  demand_MB/tok(base->after)')
    tot = collections.Counter()
    for L in range(a.layers):
        c = r[L]; t = c['tokens']
        saved = bm[L] - c['miss_after']
        rec = saved / bm[L] if bm[L] else 0
        prec = c['useful'] / c['issued'] if c['issued'] else 0
        print(f' {L:2d} {bm[L]/t:13.3f} {c["miss_after"]/t:15.3f} {rec:7.3f} {prec:9.3f} {c["issued"]*EXPERT_MB/t:13.2f} {(c["issued"]-c["useful"])*EXPERT_MB/t:13.2f}  {bm[L]*EXPERT_MB/t:7.2f}->{c["miss_after"]*EXPERT_MB/t:.2f}')
        tot['base'] += bm[L]; tot['after'] += c['miss_after']; tot['issued'] += c['issued']; tot['useful'] += c['useful']; tot['t'] = t
    t = tot['t']
    print(f' ALL recall {1-tot["after"]/tot["base"] if tot["base"] else 0:.3f} prec {tot["useful"]/max(1,tot["issued"]):.3f} issued {tot["issued"]*EXPERT_MB/t:.2f} MB/tok wasted {(tot["issued"]-tot["useful"])*EXPERT_MB/t:.2f} MB/tok  demand {tot["base"]*EXPERT_MB/t:.2f}->{tot["after"]*EXPERT_MB/t:.2f} MB/tok')

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--thr', type=float, default=0.6); p.add_argument('--layers', type=int, default=3)
    p.add_argument('--slots', type=int, default=93); p.add_argument('--entries', type=int, default=0)
    p.add_argument('--mode', default='cnt'); p.add_argument('--learn', default='valid'); p.add_argument('--lookup', default='all'); p.add_argument('--concat', action='store_true')
    p.add_argument('files', nargs='+')
    a = p.parse_args()
    ss = [pickle.load(open(f, 'rb')) for f in a.files]
    if a.concat:
        report('concat(' + str(len(ss)) + ')', [sum(ss, [])], a)
    else:
        for f, s in zip(a.files, ss): report(f.split('/')[-1], [s], a)
