#!/usr/bin/env python3
"""spec 73 frame: what combination of levers reaches 24.4 tok/s, using the calibrated speed model's constants.

Calibrated model (model/speed_model.py, PASS 3.61% / LOO 3.89%):
    wall_cycle = G + B*(1-f)/R,  G = 32.7255 ms, R = 4.84 GB/s, BASE f = 0.301, tau = 2.055, x = 472.6 MB/token
Extension used here (NOT calibrated; overlap was measured as o≈0 today):
    wall_cycle = (1-h)*G + max(h*G, B*(1-f)/R)   h = fraction of the fixed GPU/host time that SSD reads can hide behind
"""
G, R0, F0, TAU0, X0 = 32.7255, 4.84, 0.301, 2.055, 472.6


def tps(tau=TAU0, x=X0, f=F0, R=R0, h=0.0):
    B = x * tau
    io = B * (1 - f) / R
    wall = (1 - h) * G + max(h * G, io)
    return 1000 * tau / wall


def x_needed(target=24.4, tau=TAU0, f=F0, R=R0, h=0.0):
    lo, hi = 1.0, 2000.0
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if tps(tau, mid, f, R, h) > target else (lo, mid)
    return lo


if __name__ == "__main__":
    print(f"BASE check: {tps():.2f} tok/s (model 11.88, measured 12.19)")
    print("\nMB/token needed for 24.4 tok/s (today 472.6):")
    print(f"{'tau':>5} {'f':>5} {'h':>4} | " + " ".join(f"R={r:>4}" for r in (4.84, 5.5, 6.0, 6.69)))
    for tau in (2.055, 2.4, 2.8):
        for f in (0.301, 0.45):
            for h in (0.0, 0.5, 1.0):
                row = " ".join(f"{x_needed(tau=tau, f=f, R=r, h=h):6.0f}" for r in (4.84, 5.5, 6.0, 6.69))
                print(f"{tau:5.3f} {f:5.3f} {h:4.1f} | {row}")
    print("\nsingle levers from BASE:")
    for lbl, kw in [("hide all fixed time (h=1)", dict(h=1)), ("SSD 6.69", dict(R=6.69)),
                    ("h=1 + SSD 6.69", dict(h=1, R=6.69)), ("-12.4% bytes (unused prefetch)", dict(x=X0 * 0.876)),
                    ("h=1 + 6.69 + -12.4%", dict(h=1, R=6.69, x=X0 * 0.876)),
                    ("Belady 74.2% (x=253.8)", dict(x=253.8)), ("Belady + h=1 + 6.69", dict(x=253.8, h=1, R=6.69))]:
        print(f"  {lbl:<34s} {tps(**kw):6.2f} tok/s")
