#!/usr/bin/env python3
"""P0: SSD duty cycle from saved routes.jsonl. Math mode, no model load.

Fits per-block dt = a + b*misses (misses = distinct missing experts, union over
active rows, shared expert skipped). 2.405 MB/read (FACTS.md:70).
"""
import json, math, statistics, random, collections, csv, os

PATH = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl"
OUT = os.path.dirname(os.path.abspath(__file__))
BYTES_PER_READ_MB = 2.405  # FACTS.md:70
SPLASH_TVR = 8             # ExecutionGeometry.h:7
NO_SLOT = 0xFFFFFFFF
TOPK = 10
ROUTES = 11  # top_k 10 + shared 1

# ---------- extraction ----------
recs = []
with open(PATH) as f:
    for line in f:
        o = json.loads(line)
        if o.get("type") != "routes":
            continue
        vr = o["verify_rows"]
        sel = o["selected"]
        inv = o["inverse"]
        rows = o["rows"]
        # live rows per MoeTrace.hpp:159-160: row % 8 < verify_rows[row//8]
        active = []
        for r in range(rows):
            if (r % SPLASH_TVR) < vr[r // SPLASH_TVR]:
                active.append(r)
        miss_set = set()
        active_routes = 0
        for r in active:
            base = r * ROUTES
            for k in range(ROUTES):
                if k >= TOPK:      # shared sentinel, always resident
                    continue
                idx = base + k
                active_routes += 1
                if inv[idx] == NO_SLOT:
                    miss_set.add(sel[idx])
        recs.append({
            "number": o["number"], "block": o["block"], "ts": o["timestamp_ns"],
            "vrows": vr[0], "active": len(active), "active_routes": active_routes,
            "misses": len(miss_set), "miss_set": miss_set,
        })
assert len(recs) == 28416, len(recs)
N = len(recs) // 48  # 592 cycles

# verify each cycle is 48 blocks 0..47 and constant vrows
for c in range(N):
    ch = recs[c*48:(c+1)*48]
    assert [r["block"] for r in ch] == list(range(48))
    assert len(set(r["vrows"] for r in ch)) == 1

# ---------- assemble per-block observations ----------
# For alignment='lag' (assignment): dt(L)=ts[L+1]-ts[L] paired with misses[L].
# For alignment='lead' (timestamp is at END of MoE block L, so dt(L) spans
#   block L+1's compute): dt(L) paired with misses[L+1].
ATTN_BLOCKS = set(range(3, 48, 4))  # {3,7,...,47}

def build(alignment, exclude_large_gap=True):
    pts = []  # (dt_ms, misses, layer_type, cycle, block_L)
    boundary = []
    for c in range(N):
        ch = recs[c*48:(c+1)*48]
        for L in range(47):
            dt = (ch[L+1]["ts"] - ch[L]["ts"]) / 1e6
            m_idx = L if alignment == "lag" else L+1
            m = ch[m_idx]["misses"]
            ltype = "attn" if (m_idx in ATTN_BLOCKS) else "gdn"
            pts.append((dt, m, ltype, c, L))
        # boundary gap block47 -> next cycle block0
        if c < N-1:
            gap = (recs[(c+1)*48]["ts"] - ch[47]["ts"]) / 1e6
            boundary.append((gap, c))
    return pts, boundary

def ols(xs, ys):
    n = len(xs)
    mx = sum(xs)/n; my = sum(ys)/n
    sxx = sum((x-mx)**2 for x in xs)
    sxy = sum((x-mx)*(y-my) for x,y in zip(xs,ys))
    b = sxy/sxx if sxx else float('nan')
    a = my - b*mx
    ss_res = sum((y-(a+b*x))**2 for x,y in zip(xs,ys))
    ss_tot = sum((y-my)**2 for y in ys)
    r2 = 1 - ss_res/ss_tot if ss_tot else float('nan')
    resid = [y-(a+b*x) for x,y in zip(xs,ys)]
    return dict(a=a,b=b,r2=r2,n=n,resid=resid,
                rmse=math.sqrt(ss_res/n), mib=statistics.median(resid),
                maxabs=max(abs(r) for r in resid))

def fmt_fit(tag, ft):
    rate = (BYTES_PER_READ_MB/ft['b']*1000) if ft['b']>0 else float('nan')  # MB/s
    print(f"{tag:32s} a={ft['a']:8.4f} ms  b={ft['b']:8.5f} ms/miss  "
          f"rate={rate:7.1f} MB/s ({rate/1000:5.2f} GB/s)  R2={ft['r2']:7.4f}  "
          f"RMSE={ft['rmse']:6.3f} med|res|={abs(ft['mib']):6.3f} max|res|={ft['maxabs']:7.2f}  n={ft['n']}")
    return rate

print("="*120)
print("P0 — SSD duty cycle from routes.jsonl (10.7 GB config, READ_CACHE=1)")
print("Cycles:", N, " blocks/cycle: 48  records:", len(recs))
print("2.405 MB/read (FACTS.md:70); G=32.73 ms/cycle (FACTS.md:131); prefetch 59% bytes, 21% unused (FACTS.md via task); f=0.301 page-cache (FACTS.md:131)")
print("="*120)

# boundary gap distribution
_, boundary_all = build("lag")
gaps = [g for g,_ in boundary_all]
gs = sorted(gaps)
small = [g for g in gaps if g < 50]
print("\nBOUNDARY GAPS (block47 -> next block0), ms: n=%d median=%.3f p90=%.3f min=%.3f max=%.3f"
      % (len(gaps), statistics.median(gaps), gs[int(.9*len(gs))], gs[0], gs[-1]))
print("  small (<50ms, draft/sample/accept): n=%d median=%.3f mean=%.3f"
      % (len(small), statistics.median(small), statistics.mean(small)))
print("  large (>=50ms, turn-boundary prefill): n=%d values=%s"
      % (len(gaps)-len(small), [round(g,1) for g in gaps if g>=50]))
BOUNDARY_MS = statistics.median(small)

# ---------- fits ----------
results = {}
for align in ("lag","lead"):
    pts, _ = build(align)
    print(f"\n--- FITS alignment={align} (dt(L) paired with misses[L{'/' + str(L+1) if align=='lead' else ''}]) ---")
    xs=[p[1] for p in pts]; ys=[p[0] for p in pts]
    ft = ols(xs,ys); results[(align,'all')]=ft
    fmt_fit(f"[{align}] overall", ft)
    for lt in ("attn","gdn"):
        sub=[p for p in pts if p[2]==lt]
        f=ols([p[1] for p in sub],[p[0] for p in sub]); results[(align,lt)]=f
        fmt_fit(f"[{align}] {lt} ({'12attn' if lt=='attn' else '36gdn'})", f)
    # residuals by miss count bucket (overall)
    bym=collections.defaultdict(list)
    for p,r in zip(pts,ft['resid']):
        bym[min(p[1],20)].append(r)
    print(f"  [{align}] residual mean by miss bucket (0..20+):")
    print("   ", {k:round(statistics.mean(v),3) for k,v in sorted(bym.items())})

# use 'lag' as assignment-prescribed for ledger
pts, _ = build("lag")
ft_all = results[('lag','all')]
ft_attn = results[('lag','attn')]
ft_gdn = results[('lag','gdn')]

# ---------- per-cycle ledger ----------
print("\n--- PER-CYCLE LEDGER (alignment=lag) ---")
# a from per-type fits applied to the 48 blocks of each cycle
# lag alignment has L=0..46 (47 dt's). Blocks 3..43 attn (11), rest gdn (36).
# Map each dt observation (L) to its type and fitted a.
def a_for_L(L, align='lag'):
    return ft_attn['a'] if L in ATTN_BLOCKS else ft_gdn['a']

ledger=[]
for c in range(N):
    ch=recs[c*48:(c+1)*48]
    sum_a=0.0; sum_bm=0.0; sum_dt=0.0; tot_miss=0; zero=0
    for L in range(47):
        dt=(ch[L+1]["ts"]-ch[L]["ts"])/1e6
        m=ch[L]["misses"]
        a=a_for_L(L)
        b=ft_attn['b'] if L in ATTN_BLOCKS else ft_gdn['b']
        sum_a+=a; sum_bm+=b*m; sum_dt+=dt; tot_miss+=m
        if m==0: zero+=1
    # boundary gap for this cycle (median small gap if large)
    gap = BOUNDARY_MS
    wall_blockspan = (ch[47]["ts"]-ch[0]["ts"])/1e6  # measured block0..47 span
    ledger.append(dict(c=c,sum_a=sum_a,sum_bm=sum_bm,sum_dt=sum_dt,
                       wall_blockspan=wall_blockspan,tot_miss=tot_miss,zero=zero,
                       boundary=gap))

def stats(key):
    v=[l[key] for l in ledger]
    return statistics.median(v), statistics.mean(v), min(v), max(v)
for key in ('sum_a','sum_bm','sum_dt','wall_blockspan','tot_miss','zero'):
    med,mean,mn,mx=stats(key)
    print(f"  {key:16s} median={med:9.3f} mean={mean:9.3f} min={mn:9.3f} max={mx:9.3f}")

med_a=statistics.median([l['sum_a'] for l in ledger])
med_bm=statistics.median([l['sum_bm'] for l in ledger])
med_dt=statistics.median([l['sum_dt'] for l in ledger])
med_wallspan=statistics.median([l['wall_blockspan'] for l in ledger])
med_miss=statistics.median([l['tot_miss'] for l in ledger])
print(f"\n  G (FACTS.md:131) = 32.73 ms/cycle")
print(f"  Median sum_a (11attn+36gdn intercepts) = {med_a:.2f} ms  -> vs G: {med_a/32.73*100:.1f}%")
print(f"  Median block0..47 span (measured)      = {med_wallspan:.2f} ms")
print(f"  Median sum_dt (block-to-block dt)      = {med_dt:.2f} ms")
print(f"  Median sum_b*m (read-attributable)     = {med_bm:.2f} ms")
print(f"  Median total misses/cycle              = {med_miss:.1f}")

# ---------- zero-miss blocks ----------
print("\n--- ZERO-MISS BLOCKS (pure compute) ---")
zero_dts=[p[0] for p in pts if p[1]==0]
all_dts=[p[0] for p in pts]
print(f"  blocks with 0 misses: {len(zero_dts)}/{len(pts)} = {len(zero_dts)/len(pts)*100:.1f}%")
print(f"  their dt: median={statistics.median(zero_dts):.3f} mean={statistics.mean(zero_dts):.3f} ms")
print(f"  all-block dt: median={statistics.median(all_dts):.3f} mean={statistics.mean(all_dts):.3f} ms")

# ---------- SSD busy fraction ----------
print("\n--- SSD BUSY FRACTION ESTIMATES ---")
# median measured cycle wall = block span + boundary gap
wall_cycle = med_wallspan + BOUNDARY_MS
print(f"  measured cycle wall (blockspan {med_wallspan:.2f} + boundary {BOUNDARY_MS:.2f}) = {wall_cycle:.2f} ms")
# demand bytes/cycle from misses (each miss -> arena miss -> file read of 2.405MB; may be page-cache served)
demand_bytes_mb = med_miss * BYTES_PER_READ_MB
print(f"  demand read bytes/cycle = {med_miss:.1f} misses x 2.405MB = {demand_bytes_mb:.1f} MB")
# method A: physical SSD bytes use f=0.301 page-cache fraction, prefetch 59% extra bytes
f = 0.301
prefetch_factor = 1.59  # 59% more bytes
# 'demand' misses are the counted ones; lookahead prefetch adds 59% bytes but 21% unused
ssd_bytes_mb = demand_bytes_mb * prefetch_factor * (1-f)
R_peak = 6.69  # GB/s, FACTS.md:86
# busy time = ssd bytes / R_peak ; busy fraction over wall cycle
busy_A = (ssd_bytes_mb/1000)/R_peak / (wall_cycle/1000)
print(f"  [A] SSD bytes = demand x 1.59 x (1-f=0.699) = {ssd_bytes_mb:.1f} MB; "
      f"busy = bytes/6.69GB/s over wall = {busy_A*100:.1f}%")
# method B: effective-rate view; read-attributable time from fit sum_b*m over wall
busy_B = med_bm / wall_cycle
print(f"  [B] read-attributable fit time (sum b*m = {med_bm:.2f}ms) / wall {wall_cycle:.2f}ms = {busy_B*100:.1f}%")
# method C: demand bytes only, effective rate 4.84 GB/s
R_eff=4.84
busy_C=(demand_bytes_mb/1000)/R_eff/(wall_cycle/1000)
print(f"  [C] demand bytes / R_eff(4.84GB/s) over wall = {busy_C*100:.1f}%  (upper-ish, assumes all demand from SSD)")

# ---------- h upper bound ----------
print("\n--- h UPPER BOUND (hide reads under fixed compute) ---")
# hideable per block = min(fixed a, read time b*m of the NEXT block that lookahead prefetches)
# use lead alignment: dt(L) spans block L+1; reads of L+1 issued during L's compute (~a of L)
# For each cycle, sum over L=0..46: min(a_L, b_{L+1} * misses_{L+1})
# then h = total hideable / total fixed (sum a over 48 blocks)
hideable_cycles=[]
for c in range(N):
    ch=recs[c*48:(c+1)*48]
    hid=0.0; fixed=0.0
    for L in range(48):
        a = ft_attn['a'] if L in ATTN_BLOCKS else ft_gdn['a']
        fixed += a
        if L+1 < 48:
            nxt=L+1
            b = ft_attn['b'] if nxt in ATTN_BLOCKS else ft_gdn['b']
            hid += min(a, b*ch[nxt]["misses"])
    hideable_cycles.append((hid,fixed,hid/fixed if fixed else 0))
hids=[x[0] for x in hideable_cycles]; fixeds=[x[1] for x in hideable_cycles]; hs=[x[2] for x in hideable_cycles]
print(f"  median hideable/cycle = {statistics.median(hids):.2f} ms ; fixed/cycle = {statistics.median(fixeds):.2f} ms")
print(f"  h_upper = median(min(a,b*m_next)/a) = {statistics.median(hs)*100:.1f}%  (range {min(hs)*100:.1f}-{max(hs)*100:.1f}%)")

# prediction accuracy of miss set L -> L+1 (lookahead proxy)
jacs=[]; recalls=[]
for c in range(N):
    ch=recs[c*48:(c+1)*48]
    for L in range(47):
        A=ch[L]["miss_set"]; B=ch[L+1]["miss_set"]
        if not A and not B:
            jacs.append(1.0); recalls.append(1.0); continue
        jacs.append(len(A&B)/len(A|B) if A|B else 1.0)
        recalls.append(len(A&B)/len(B) if B else 1.0)
print(f"  miss-set L->L+1 Jaccard median={statistics.median(jacs):.3f} mean={statistics.mean(jacs):.3f}")
print(f"  miss-set L->L+1 recall (=fraction of next block's misses already in L) median={statistics.median(recalls):.3f} mean={statistics.mean(recalls):.3f}")

# ---------- sabotage ----------
print("\n--- SABOTAGE: shuffle misses across blocks ---")
ms=[p[1] for p in pts]; ys=[p[0] for p in pts]
rng=random.Random(12345)
ms_sh=ms[:]; rng.shuffle(ms_sh)
ft_sh=ols(ms_sh,ys)
fmt_fit("[lag] overall SHUFFLED", ft_sh)
# also per-cycle shuffle (within cycle) - more subtle
pts_by_c=collections.defaultdict(list)
for p in pts: pts_by_c[p[3]].append(p)
ms_sh2=[]
rng2=random.Random(999)
for c in sorted(pts_by_c):
    v=[p[1] for p in pts_by_c[c]]; rng2.shuffle(v); ms_sh2.extend(v)
ft_sh2=ols(ms_sh2,ys)
fmt_fit("[lag] overall SHUFFLED-within-cycle", ft_sh2)

# ---------- save machine-readable outputs ----------
with open(os.path.join(OUT,"per_block.csv"),"w",newline="") as f:
    w=csv.writer(f); w.writerow(["cycle","block","ts_ns","vrows","active","active_routes","misses"])
    for i,r in enumerate(recs):
        w.writerow([i//48,r["block"],r["ts"],r["vrows"],r["active"],r["active_routes"],r["misses"]])
with open(os.path.join(OUT,"results.json"),"w") as f:
    json.dump({
        "boundary_median_ms":BOUNDARY_MS,
        "fits":{f"{k[0]}_{k[1]}":{kk:vv for kk,vv in v.items() if kk!='resid'} for k,v in results.items()},
        "ledger_median":dict(sum_a=med_a,sum_bm=med_bm,sum_dt=med_dt,
                             wall_blockspan=med_wallspan,tot_miss=med_miss,boundary=BOUNDARY_MS),
        "zero_miss":dict(n=len(zero_dts),total=len(pts),dt_median=statistics.median(zero_dts)),
        "ssd_busy":dict(A=busy_A,B=busy_B,C=busy_C,wall_ms=wall_cycle,demand_mb=demand_bytes_mb,ssd_mb=ssd_bytes_mb),
        "h_upper":dict(median=statistics.median(hs),hideable_ms=statistics.median(hids),fixed_ms=statistics.median(fixeds),
                       jaccard=statistics.median(jacs),recall=statistics.median(recalls)),
        "sabotage":dict(b=ft_sh['b'],r2=ft_sh['r2'],b_wc=ft_sh2['b'],r2_wc=ft_sh2['r2']),
    },f,indent=2)
print("\nSaved per_block.csv, results.json to", OUT)
