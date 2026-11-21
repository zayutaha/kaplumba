#!/usr/bin/env python3
import pickle, sys
sys.path.insert(0, "work/r2/r2-a")
import r2a
S = pickle.load(open("work/r2/r2-a/state.pkl", "rb"))
curves = S["curves"]; pools = S["pools"]; sb = S["slot_bytes"]
tb = S["total_bytes"]; base = S["base_slots"]

def mc(p,c): return r2a.misses_curve(curves,p,c)

print("slot_bytes", {p: round(sb[p]) for p in pools})
print("baseline cost", sum(base[p]*sb[p] for p in pools), "target", tb)
print("\nmarginal save per slot at baseline and per-byte:")
for p in pools:
    m0 = mc(p, base[p]) - mc(p, base[p]+1)
    print(" p%d base=%d miss@base=%d msave@base=%d msave/byte=%.3e  miss@2x=%d" % (
        p, base[p], mc(p,base[p]), m0, m0/sb[p], mc(p,2*base[p])))

# replicate alloc at several lambdas
def alloc(lam, maximize=False, min_slots=1):
    maxn = {p: max(curves[p]["distinct"],4)+2 for p in pools}
    msave = {p: [mc(p,k)-mc(p,k+1) for k in range(maxn[p]+1)] for p in pools}
    n={}
    for p in pools:
        k=min_slots
        while k<maxn[p] and ((msave[p][k-1] >= lam*sb[p]) != maximize):
            k+=1
        n[p]=k
    return n

print("\nalloc sweep (minimize):")
for lam in [1e-9,1e-7,1e-6,1e-5,1e-4,1e-3,1e-2,1e-1,1,1e1,1e2]:
    n=alloc(lam)
    cost=sum(n[p]*sb[p] for p in pools)
    miss=sum(mc(p,n[p]) for p in pools)
    print(" lam=%-8g n=%-32s cost=%12.0f (%.3f of TB) miss=%d" % (
        lam, str([n[p] for p in pools]), cost, cost/tb, miss))

print("\ncall optimize minimize:", r2a.optimize(curves,sb,tb,False))
