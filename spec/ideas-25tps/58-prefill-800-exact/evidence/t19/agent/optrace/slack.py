import sys, re
rows = []
for l in open(sys.argv[1]):
    p = l.split()
    if len(p) != 5: continue
    rows.append((float(p[4]), p[0], int(p[1]), p[2], float(p[3])))
rows.sort()
sess = []; cur = []
for r in rows:
    if cur and r[0] - (cur[-1][0] + cur[-1][4]/1e3) > 2000: sess.append(cur); cur = []
    cur.append(r)
if cur: sess.append(cur)
print('sessions', [(len(s), round(s[0][0]), sum(1 for x in s if x[1]=='moe_route_select_f32_e512')) for s in sess])
rows = max(sess, key=lambda s: sum(x[4] for x in s))
# keep the prefill: from first moe_route_select_f32_e512 to the last moe_combine
rs = [i for i, r in enumerate(rows) if r[1] == 'moe_route_select_f32_e512']
print('route_select count', len(rs), 'first/last begin ms', rows[rs[0]][0], rows[rs[-1]][0])
# trace ends: prefill ends at last moe_combine
cb = [i for i, r in enumerate(rows) if r[1] == 'moe_combine']
print('moe_combine count', len(cb))
# split route_select into layers of 3
layers = [rs[k:k+3] for k in range(0, len(rs)-len(rs)%3, 3)]
def end(r): return r[0] + r[4]/1e3
res = []
for L in range(1, len(layers)):
    prev_comb_c2 = None
    # chunk-2 combine of layer L-1: the 3rd moe_combine after layer L-1's routing starts
    lo = layers[L-1][0]; hi = layers[L][0]
    combs = [i for i in cb if lo < i < hi]
    if len(combs) < 3: continue
    c2_end = end(rows[combs[2]]) if len(combs) >= 3 else None
    c2_end = end(rows[combs[-1]])  # last combine of layer L-1 (chunk 2)
    r_c1_end = end(rows[layers[L][1]])
    # first chunk-2 projection of layer L: GPU prefill linear with y grid 160 (qkv) or 96 (gate) after route c1
    cons = None
    for i in range(layers[L][1]+1, len(rows)):
        r = rows[i]
        if r[1].startswith('gguf_prefill') and r[3].split(',')[1] in ('160','96'):
            cons = r; break
        if r[1].startswith('prefill_attention_qkv') or r[1].startswith('prefill_attention_q'):
            cons = r; break
    if cons is None: continue
    slack_A = (rows[layers[L][2]][0] - c2_end)*1e3 if False else (end(rows[layers[L][1]]) - c2_end)*1e3
    slack_B = (cons[0] - c2_end)*1e3
    res.append((L-1, slack_A, slack_B, cons[1], cons[3], rows[layers[L][0]][0]-c2_end*0))
print('layer  chunk0+1 mixers+route (ms)  to chunk2 consumer (ms)  consumer op')
for L, a, b, n, g, _ in res:
    print('%3d   %10.1f                %10.1f   %s %s' % (L, a, b, n, g))
import statistics as st
A=[a for _,a,_,_,_,_ in res]; B=[b for _,_,b,_,_,_ in res]
print('median A %.1f ms, median B %.1f ms, n=%d' % (st.median(A), st.median(B), len(res)))
print('layers with B>=60 ms: %d of %d' % (sum(1 for b in B if b>=60), len(B)))
