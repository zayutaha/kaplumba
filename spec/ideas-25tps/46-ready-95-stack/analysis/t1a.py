# T1(a): for decode spec batches, split piece latency into queue wait (submit->start) and service (start->end);
# compare against route time of the target block (E record ns from precise.bin) to decompose LATE reads.
import csv, sys, collections, statistics, bisect
sys.path.insert(0, '/Users/zayaantaha/.kaplumba/scratch/r38')
import ptparse
d = sys.argv[1]
# ssd.csv: batches B,S rows (t0=submit) ; R,S rows after belong to that batch (same block) until next B,S/B,D.
subs = []  # (submit_ns, block)
pieces = []  # (block, bytes, start, end, expert, batch_idx)
cur = None
for k, c, blk, by, t0, t1, ex, aux in list(csv.reader(open(d + '/ssd.csv')))[1:]:
    blk = int(blk); t0 = int(t0)
    if k == 'B' and c == 'S': subs.append((t0, blk)); cur = len(subs) - 1
    elif k == 'R' and c == 'S' and cur is not None and subs[cur][1] == blk:
        pieces.append((blk, int(by), t0, int(t1), int(ex), cur))
print("spec batches", len(subs), "pieces", len(pieces))
cy = ptparse.load(d + '/precise.bin', scores=False)
# route time per (cycle, block) = E ns; map via time: collect sorted E times per block
Ens = collections.defaultdict(list)
for c, bl in cy.items():
    for b, r in bl.items():
        if 'Ens' in r: Ens[b].append(r['Ens'])
for b in Ens: Ens[b].sort()
# clock domain check
print("ssd t range", subs[0][0], subs[-1][0], "precise E range", min(min(v) for v in Ens.values()), max(max(v) for v in Ens.values()))
lead = []; ontime = late = 0; lateq = []; lates = []; startedafter = 0; tot_b = ontime_b = 0
q_all = []; s_all = []; qtime_late = 0; stime_late = 0
byb = collections.defaultdict(lambda: [0, 0])
for blk, by, st, en, ex, bi in pieces:
    s = subs[bi][0]
    arr = Ens[blk]; i = bisect.bisect_right(arr, s)
    if i >= len(arr): continue
    r = arr[i]
    q_all.append(st - s); s_all.append(en - st)
    tot_b += by
    if en <= r: ontime += 1; ontime_b += by; byb[blk][0] += 1
    else:
        late += 1; byb[blk][1] += 1
        if st >= r: startedafter += 1
        # time past route decomposed: of the (en - r) lateness, portion that is queue wait beyond r vs service
        qtime_late += max(0, st - max(r, s)); stime_late += en - max(st, r)
for bi, (s, blk) in enumerate(subs[:0]): pass
# lead per batch
leads = []
for s, blk in subs:
    arr = Ens[blk]; i = bisect.bisect_right(arr, s)
    if i < len(arr): leads.append(arr[i] - s)
leads.sort()
pc = lambda v, p: v[int(len(v) * p)] / 1e6
print("lead (submit->route) ms p10/p50/p90/mean", pc(leads, .1), pc(leads, .5), pc(leads, .9), statistics.mean(leads) / 1e6)
q_all.sort(); s_all.sort()
print("piece queue wait submit->start ms p50/p90/mean", pc(q_all, .5), pc(q_all, .9), statistics.mean(q_all) / 1e6)
print("piece service start->end ms p50/p90/mean", pc(s_all, .5), pc(s_all, .9), statistics.mean(s_all) / 1e6)
print("pieces on time", ontime, "late", late, "late frac", late / (ontime + late), "bytes on time frac", ontime_b / tot_b)
print("late pieces whose start >= route (never started in time)", startedafter, "frac of late", startedafter / max(1, late))
print("late-time decomposition (ms total): waiting-in-queue past route", qtime_late / 1e6, " service past route", stime_late / 1e6)
# cause of queue wait: overlap with in-flight demand reads vs other (per-batch cap 4 / spec-only)
dem = []; specp = collections.defaultdict(list)
for k, c, blk, by, t0, t1, ex, aux in list(csv.reader(open(d + '/ssd.csv')))[1:]:
    if k == 'R' and c == 'D': dem.append((int(t0), int(t1)))
dem.sort(); dst = [x[0] for x in dem]
import itertools
# demand pieces in flight at time t: sweep with interval list; build event array
ev = sorted([(a, 1) for a, b in dem] + [(b, -1) for a, b in dem]); times = [e[0] for e in ev]; cnt = []; c = 0
for t, dlt in ev: c += dlt; cnt.append(c)
def active(t):
    i = bisect.bisect_right(times, t) - 1
    return cnt[i] if i >= 0 else 0
wait_dem = wait_other = 0; n = 0
for blk, by, st, en, ex, bi in pieces[::7]:  # sample 1/7
    s = subs[bi][0]
    if st <= s: continue
    step = max(1, (st - s) // 50)
    for t in range(s, st, step):
        if active(t) > 0: wait_dem += step
        else: wait_other += step
print("queue-wait time with >=1 demand read in flight: %.1f%%, none: %.1f%%" % (100 * wait_dem / (wait_dem + wait_other), 100 * wait_other / (wait_dem + wait_other)))
