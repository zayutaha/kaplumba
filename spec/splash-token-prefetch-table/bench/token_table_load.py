#!/usr/bin/env python3
"""Offline loader for the token-keyed prefetch table gate (spec/splash-token-prefetch-table).

Joins a decode trace (cycle records: input tokens, verified/retained rows) with a
routing trace (per block, per row expert lists) into per-cycle records:
  {'req': id, 'cycle': n, 'rows': [(token, valid, [experts at layer 0..L-1])...]}
Rows are the first `verified` rows; `valid` = row index < `retained` (the row's input
token is on the accepted path, so its route may be learned from).
"""
import gzip, json, re, sys, pickle, os

BLK = re.compile(r'"block":\s*(\d+)')
def op(p): return gzip.open(p, 'rt') if p.endswith('.gz') else open(p)

def load(decode_path, routes_path, layers=12):
    cyc = {}
    order = []
    for l in op(decode_path):
        if '"cycle"' not in l[:40]: continue
        d = json.loads(l)
        if d.get('type') != 'cycle': continue
        k = (d['request'], d['cycle'])
        cyc[k] = d; order.append(k)
    routes = {}
    for l in op(routes_path):
        if '"decode"' not in l[:400]: continue
        m = BLK.search(l[:200])
        if not m or int(m.group(1)) >= layers: continue
        r = json.loads(l)
        if r.get('phase') != 'decode' or not r.get('row_contexts'): continue
        ctx = r['row_contexts'][0]
        k = (str(ctx[0]), ctx[1])
        routes.setdefault(k, {})[r['block']] = r
    out = []
    seen = set()
    for k in order:
        d = cyc[k]
        rt = routes.get((str(k[0]), k[1]))
        if not rt or len(rt) < layers or k in seen: continue
        seen.add(k)
        V = d['verified']; R = d['retained']
        rows = []
        for i in range(V):
            exps = []
            for b in range(layers):
                r = rt[b]; kk = r['top_k'] + 1
                exps.append(sorted(set(e for e in r['selected'][i*kk:(i+1)*kk] if e < r['experts'])))
            rows.append((d['input'][i], i < R, exps))
        out.append({'req': k[0], 'cycle': k[1], 'pos': d['position'], 'rows': rows, 'retained': R})
    return out

if __name__ == '__main__':
    dec, rt, outp = sys.argv[1:4]
    c = load(dec, rt, int(sys.argv[4]) if len(sys.argv) > 4 else 12)
    pickle.dump(c, open(outp, 'wb'))
    print(outp, len(c), 'cycles', sum(x['retained'] for x in c), 'tokens')
