#!/usr/bin/env python3
"""Search model structure/params to minimize max abs error across 14 points."""
import json, os, glob, statistics, numpy as np
from scipy.optimize import least_squares
exec(open("proto2.py").read().split("R=4.2")[0])  # loads rows, FLAGS, CFG, gv

def predict(p, r, R):
    g,o,cf=p
    f=min(0.95,cf*r['fraw']) if r['flag'] else 0.0
    return g*r['tau']+(1-o)*(1-f)*r['B']/R
def fit(R, rows, init=(12,0.1,1.4)):
    def resid(p): return np.array([predict(p,r,R)-r['W'] for r in rows])
    s=least_squares(resid,init,bounds=([0,-2,0],[200,0.95,20]))
    return s.x, max(abs(predict(s.x,r,R)-r['W'])/r['W']*100 for r in rows)

best=None
for R in np.arange(3.6,6.81,0.1):
    p,mx=fit(R,rows)
    if best is None or mx<best[0]: best=(mx,R,p)
print("BEST f=cfit*fraw  maxerr=%.2f%% R=%.2f g=%.2f o=%.3f cfit=%.3f"%(best[0],best[1],*best[2]))

# Try G = a*tau with a fixed at FACTS 14.76 -> fit only o,cfit, grid R
def predict2(p,r,R,a=14.76):
    o,cf=p
    f=min(0.95,cf*r['fraw']) if r['flag'] else 0.0
    return a*r['tau']+(1-o)*(1-f)*r['B']/R
def fit2(R):
    def resid(p): return np.array([predict2(p,r,R)-r['W'] for r in rows])
    s=least_squares(resid,[0.1,1.4],bounds=([-2,0],[0.95,20]))
    return s.x,max(abs(predict2(s.x,r,R)-r['W'])/r['W']*100 for r in rows)
best2=None
for R in np.arange(3.6,6.81,0.1):
    p,mx=fit2(R)
    if best2 is None or mx<best2[0]: best2=(mx,R,p)
print("BEST G=a*tau(a=14.76) maxerr=%.2f%% R=%.2f o=%.3f cfit=%.3f"%(best2[0],best2[1],*best2[2]))

# Try f from a fixed constant per flag (original proto) grid R
def predict3(p,r,R):
    g,o,fn=p
    f=fn if r['flag'] else 0.0
    return g*r['tau']+(1-o)*(1-f)*r['B']/R
def fit3(R):
    def resid(p): return np.array([predict3(p,r,R)-r['W'] for r in rows])
    s=least_squares(resid,[13,0.1,0.25],bounds=([0,-2,0],[200,0.95,0.95]))
    return s.x,max(abs(predict3(s.x,r,R)-r['W'])/r['W']*100 for r in rows)
best3=None
for R in np.arange(3.6,6.81,0.1):
    p,mx=fit3(R)
    if best3 is None or mx<best3[0]: best3=(mx,R,p)
print("BEST f=const per flag maxerr=%.2f%% R=%.2f g=%.2f o=%.3f f_on=%.3f"%(best3[0],best3[1],*best3[2]))
