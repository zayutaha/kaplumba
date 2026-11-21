#!/usr/bin/env python3
import numpy as np
from scipy.optimize import least_squares
exec(open("proto4.py").read().split("def search")[0])  # rows loaded

# Form 1: G constant per cycle, f from srh/routed
def p1(p,r,R):
    G,o,cf=p; f=min(.98,cf*r['f_raw']) if r['flag'] else 0
    return G+(1-o)*(1-f)*r['B']/R
def f1(R):
    s=least_squares(lambda p:np.array([p1(p,r,R)-r['W'] for r in rows]),[40,0.1,1.3],bounds=([0,-2,0],[300,0.95,20]))
    return s.x,max(abs(p1(s.x,r,R)-r['W'])/r['W']*100 for r in rows)
b=None
for R in np.arange(3.0,5.61,0.1):
    p,m=f1(R)
    if b is None or m<b[0]:b=(m,R,p)
print("Form1 G const: maxerr=%.2f R=%.2f G=%.2f o=%.3f cfit=%.3f"%(b[0],b[1],*b[2]))

# Form 3: page cache raises effective SSD rate: R_eff=R0*(1+k*srh/routed) if flag
# wall = g*tau + B/R_eff ; 3 params g,R0,k
def p3(p,r):
    g,R0,k=p; reff=R0*(1+k*r['f_raw']) if r['flag'] else R0
    return g*r['tau']+r['B']/reff
s=least_squares(lambda p:np.array([p3(p,r)-r['W'] for r in rows]),[14,4.2,1.0],bounds=([0,1,0],[100,15,20]))
mx=max(abs(p3(s.x,r)-r['W'])/r['W']*100 for r in rows)
print("Form3 Reff: maxerr=%.2f g=%.2f R0=%.2f k=%.3f"%(mx,*s.x))
for r in rows:
    reff=s.x[1]*(1+s.x[2]*r['f_raw']) if r['flag'] else s.x[1]
    pr=p3(s.x,r)
    print(f"   {r['c']:18s} Reff={reff:.2f} W={r['W']:.1f} pred={pr:.1f} err={(pr-r['W'])/r['W']*100:+.1f}%")
