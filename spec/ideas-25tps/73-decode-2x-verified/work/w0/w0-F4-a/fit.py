#!/usr/bin/env python3
"""Least-squares fit wall_ms_per_token = a + b*MB_per_token on the 6 spec-69 sweep arms.
Each arm = mean of its two reps. Primary y = status_delta decode wall/token.
Alternative y = 1000/tgs_median. Reports arithmetic, residuals, R^2.
"""
import statistics as st

# (arm, MB/tok, wall_ms/tok status_delta, tgs_median, hit%)
arms=[
 ("iso8300",     (255.1+242.0)/2, (67.714+64.706)/2, (14.76+15.50)/2, 75.05),
 ("shared9200",  (273.4+274.8)/2, (70.945+71.674)/2, (14.235+13.740)/2, 70.55),
 ("shared8100",  (323.1+323.7)/2, (80.763+80.324)/2, (12.585+12.610)/2, 63.85),
 ("shared7000",  (365.3+364.7)/2, (91.929+90.866)/2, (10.83+11.085)/2, 58.9),
 ("shared6000",  (415.4+423.7)/2, (102.613+104.195)/2, (9.79+9.56)/2, 51.75),
 ("shared4950",  (452.7+449.0)/2, (107.710+104.679)/2, (9.48+9.70)/2, 51.5),
]

def fit(xs,ys):
    xb=st.mean(xs); yb=st.mean(ys)
    sxy=sum((x-xb)*(y-yb) for x,y in zip(xs,ys))
    sxx=sum((x-xb)**2 for x in xs)
    b=sxy/sxx; a=yb-b*xb
    ss_res=sum((y-(a+b*x))**2 for x,y in zip(xs,ys))
    ss_tot=sum((y-yb)**2 for y in ys)
    return a,b,1-ss_res/ss_tot,xb,yb,sxy,sxx

def report(name, ys):
    xs=[r[1] for r in arms]
    a,b,r2,xb,yb,sxy,sxx=fit(xs,ys)
    print(f"=== {name} ===")
    print(f" xbar={xb:.3f} MB/tok  ybar={yb:.3f}")
    print(f" sum(x-xbar)(y-ybar)={sxy:.3f}   sum(x-xbar)^2={sxx:.3f}")
    print(f" b={b:.5f}  a={a:.3f}  R2={r2:.4f}")
    print(f" model: y = {a:.3f} + {b:.5f}*MB/tok")
    print(f" {'arm':14s} {'MB/tok':>7s} {'y':>7s} {'pred':>7s} {'resid':>7s} {'resid%':>7s}")
    for r,y in zip(arms,ys):
        pred=a+b*r[1]; res=y-pred
        print(f" {r[0]:14s} {r[1]:7.1f} {y:7.2f} {pred:7.2f} {res:7.2f} {100*res/y:7.1f}%")
    return a,b

aA,bA=report("A: y=decode wall/token (status_delta), ms/tok", [r[2] for r in arms])
print(f" => implied SSD rate 1/b = {1/bA:.3f} GB/s\n")
aB,bB=report("B: y=1000/tgs_median, ms/tok", [1000.0/r[3] for r in arms])
print(f" => implied SSD rate 1/b = {1/bB:.3f} GB/s\n")

t9=[("t9 BASE",472.6,12.19),("t9 TOK",460.5,11.91)]
print("=== out-of-sample t9 tenGB (MB/tok from result.json; flags ON) ===")
for name,mb,tgs in t9:
    pred=aA+bA*mb
    print(f" {name:9s} modelA: MB={mb:.1f} pred_wall={pred:.2f}ms pred_tgs={1000/pred:.2f} vs actual {tgs} tok/s")
