#!/usr/bin/env python3
import numpy as np
from scipy.optimize import minimize
exec(open("proto4.py").read().split("def search")[0])  # rows

def predict(p,r,R,form):
    g,o,cf=p; f=min(.98,cf*r['f_raw']) if r['flag'] else 0
    if form=='cycle': return g*r['tau']+(1-o)*(1-f)*r['B']/R
    if form=='tok': return (g+(1-o)*(1-f)*r['B']/r['tau']/R)*r['tau']

def minimax(R,form,init=[14,0.15,1.35]):
    def obj(p):
        return max(abs(predict(p,r,R,form)-r['W'])/r['W']*100 for r in rows)
    best=None
    for st in [init,[16,0.18,1.4],[12,0.05,1.3],[18,0.25,1.5],[20,0.3,1.6]]:
        s=minimize(obj,st,method='Nelder-Mead',options={'maxiter':20000,'xatol':1e-8,'fatol':1e-8})
        if best is None or s.fun<best.fun: best=s
    return best.x,best.fun

for R in [3.8,4.0,4.2,4.4,4.67,5.0]:
    p,m=minimax(R,'cycle')
    print(f"R={R}: minimax maxerr={m:.2f}% g={p[0]:.2f} o={p[1]:.3f} cfit={p[2]:.3f}")
    if R==4.2:
        for r in rows:
            pr=predict(p,r,R,'cycle'); print(f"   {r['c']:18s} W={r['W']:7.1f} pred={pr:7.1f} err={(pr-r['W'])/r['W']*100:+6.1f}%")
