# T1(c): depth-1 vs depth-2 prediction precision/recall for block b (cap3 = LOOKAHEAD_DEPTH=3 capture), vs nonresident-needed.
import sys, numpy as np, collections
sys.path.insert(0, '/Users/zayaantaha/.kaplumba/scratch/r38')
import ptparse
cy = ptparse.load(sys.argv[1] + '/precise.bin', scores=False)
print("cycles", len(cy))
# record layout: cyc -> blk -> {X: exact routes (sel rows x routes), P:{depth:{ex,w,res}}}
# P record at (c, blk, depth): predictions FOR blk made 'depth' layers earlier
st = collections.defaultdict(lambda: collections.Counter())
rank_hit = {1: collections.Counter(), 2: collections.Counter()}; rank_n = {1: collections.Counter(), 2: collections.Counter()}
for c, bl in cy.items():
    for b, r in bl.items():
        if 'X' not in r or 'P' not in r: continue
        sel = set(np.unique(r['X']['sel']).tolist()); res = r['X']['res']
        need = {e for e in sel if not res[e]}
        if not need: continue
        for dpt, p in r['P'].items():
            if dpt not in (1, 2): continue
            ex = p['ex']; w = p['w']
            # union over rows by summed weight
            sc = collections.defaultdict(float)
            for row in range(ex.shape[0]):
                for j in range(ex.shape[1]): sc[int(ex[row, j])] += float(w[row, j])
            ranked = [e for e, _ in sorted(sc.items(), key=lambda x: -x[1]) if not p['res'][e]]
            for k in (2, 4, 6, 10):
                top = set(ranked[:k]); st[(dpt, k)]['issued'] += len(top); st[(dpt, k)]['hit'] += len(top & need); st[(dpt, k)]['need'] += len(need)
for (dpt, k), v in sorted(st.items()):
    print("depth", dpt, "top", k, "issued/blk-use", v['issued'], "precision %.3f" % (v['hit'] / v['issued']), "recall(nonres needed) %.3f" % (v['hit'] / v['need']))
