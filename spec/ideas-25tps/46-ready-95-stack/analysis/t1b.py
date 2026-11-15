# T1(b): block-0 spec reads vs other blocks, from ssd.csv (cap4). Cycles delimited by B,D block 0 rows.
import csv, sys, collections
f = sys.argv[1]
spec_bytes = collections.Counter(); spec_pieces = collections.Counter()
cy = collections.Counter(); consumed = collections.Counter(); notc = collections.Counter()
ncyc = 0; seen0 = False
qd = collections.defaultdict(list)
dem_b = 0
rows = csv.reader(open(f)); next(rows)
for k, c, blk, by, t0, t1, ex, aux in rows:
    blk = int(blk)
    if k == 'B' and c == 'D' and blk == 0: ncyc += 1
    if k == 'R' and c == 'S': spec_bytes[blk] += int(by); spec_pieces[blk] += 1
    if k == 'R' and c == 'D': dem_b += int(by)
    if k == 'C': (consumed if c == 'Y' else notc)[blk] += int(aux or 0) if False else 1
    if k == 'Q' and c == 'S': qd[blk].append(int(t1))
tot = sum(spec_bytes.values())
print("cycles(B,D blk0):", ncyc, "total spec MB", tot/1e6, "per cycle MB", tot/1e6/ncyc, "demand MB/cycle", dem_b/1e6/ncyc)
print("block0 spec MB", spec_bytes[0]/1e6, "per cycle", spec_bytes[0]/1e6/ncyc, "share of spec", spec_bytes[0]/tot)
print("C,Y/C,N group counts blk0: Y", consumed[0], "N", notc[0], " waste groups frac", notc[0]/max(1,consumed[0]+notc[0]))
import statistics
allq = [x for b in qd for x in qd[b]]
allq.sort()
print("Q,S n", len(allq), "mean ms", statistics.mean(allq)/1e6, "p50", allq[len(allq)//2]/1e6, "p90", allq[int(len(allq)*.9)]/1e6)
for b in (0,1,2,10,28):
    v = sorted(qd[b]); 
    if v: print(" block", b, "queue mean ms", statistics.mean(v)/1e6, "n", len(v))
tc = sum(consumed.values()); tn = sum(notc.values())
print("all blocks C,Y", tc, "C,N", tn, "unused frac", tn/(tc+tn))
