#!/usr/bin/env python3
"""R4b - stack forecast of all alive+exact levers at 10.7 GB, P0 ledger.

P0 ledger (assignment R4, c1-a.md:117-133):
    busy_ms = phys_MB / R          # R in GB/s == MB/ms
    cycle_ms = busy_ms + idle_ms
    tok/s   = tau * 1000 / cycle_ms

Constants (all MEASURED / cited in the report):
    phys0 = 739.5 MB/cycle   (c1-a result.json:baseline; r2-d lru25_sanity; P0 742.1 within 0.4%)
    R0    = 4.25 GB/s        (FACTS.md:160; busy-time rate)
    idle  = 25.3 ms/cycle    (FACTS.md:161-162)
    tau0  = 2.4295           (c1-a.md:120, calibrated to give 12.19 at 739.5)
    belady= 451.1 MB/cycle   (r2-d.md:43)  -> gain denominator 288.4
No model load, no build, no engine run. Pure arithmetic.
"""


def tps(phys=739.5, rate=4.25, idle=25.3, tau=2.4295):
    busy = phys / rate
    cycle = busy + idle
    return tau * 1000.0 / cycle


def row(name, phys, rate, tau, note=""):
    busy = phys / rate
    cycle = busy + idle
    t = tau * 1000.0 / cycle
    share = (739.5 - phys) / (739.5 - 451.1) * 100.0
    print(f"{name:38s} phys={phys:7.1f} R={rate:5.3f} tau={tau:5.3f} "
          f"busy={busy:6.1f} cyc={cycle:6.1f} tok/s={t:6.2f} "
          f"d={t-12.19:+5.2f} belady_share={share:6.1f}%  {note}")
    return t


idle = 25.3
tau0 = 2.4295
phys0 = 739.5
R0 = 4.25

print("=" * 130)
print("BASELINE REPRODUCTION (mandated: must give 739.5 -> 12.19)")
print("=" * 130)
base = row("BASELINE (shipped)", phys0, R0, tau0)
assert abs(base - 12.19) < 0.01, base
print(f"CHECK baseline 12.19 +/- 0.01 : PASS ({base:.3f})")

print()
print("=" * 130)
print("LEVER DEFINITIONS (LOW/HIGH)")
print("=" * 130)
# E: expert-major layout (P1b) - RATE lever, bytes unchanged.
#    measured FAR/NEAR by run 0.935/0.919/0.939 (p1b-a.md:84-87)
#    rate gain = NEAR/FAR = 1/0.935 .. 1/0.919 -> [1.065, 1.088], median 1.068
gE_lo, gE_hi = 1.065, 1.088
# R: arena resbias (c1-a P-resbias) - BYTE lever on demand bytes only.
#    ratio 0.82295 -> phys 677.7 (bound); live evidence says flat -> 0.
resbias_phys = 348.954 * 0.82295 + 390.574   # = 677.7
print(f"resbias phys recompute = {resbias_phys:.2f} (c1-a 677.7)")
# I21: stop-on-non-chain RRSw - TAU lever, bytes flat (Delta-union=0).
#    historical tau lift at ~2.3 rows +4.2%..+7.5% on ESTIMATE cells;
#    stop-on-non-chain is strictly less and unmeasured -> LOW = 0.
lift_lo, lift_hi = 0.0, 0.075

print()
print("-- E expert-major layout (rate), standalone --")
e_lo = row("E LOW  g=1.065", phys0, R0 * gE_lo, tau0)
e_hi = row("E HIGH g=1.088", phys0, R0 * gE_hi, tau0)
print("-- R arena resbias (byte), standalone --")
r_lo = row("R LOW  live flat (0)", phys0, R0, tau0)
r_hi = row("R HIGH c1-a bound", resbias_phys, R0, tau0)
print("-- I21 stop-on-non-chain (tau), standalone --")
i_lo = row("I21 LOW lift=0 (unmeasured)", phys0, R0, tau0 * (1 + lift_lo))
i_hi = row("I21 HIGH lift=+7.5% (ESTIMATE)", phys0, R0, tau0 * (1 + lift_hi))
print("-- P page-cache steering / M R2c (0 gain) --")
row("P/M no gain", phys0, R0, tau0)

print()
print("=" * 130)
print("STAGED CUMULATIVE STACK (order: E -> R -> I21; P/M/I13 not staged = 0)")
print("=" * 130)
# LOW band: measured floor for E, risky levers R/I21 deliver 0.
low = tps(phys=phys0, rate=R0 * gE_lo, tau=tau0)
print(f"S0 baseline                       = {12.19:6.2f}")
print(f"S1 +E (LOW g=1.065)               = {low:6.2f}")
low2 = tps(phys=phys0, rate=R0 * gE_lo, tau=tau0)  # R adds 0 at LOW
low3 = low2                                        # I21 adds 0 at LOW
print(f"S2 +R (LOW = 0 live)              = {low2:6.2f}")
print(f"S3 +I21 (LOW = 0 unmeasured)      = {low3:6.2f}")
print(f"LOW BAND TOTAL                    = {low3:6.2f}  (vs 12.19: {low3-12.19:+.2f}, {low3/12.19:.2f}x)")

# HIGH band: all bounds realised simultaneously (different ledger factors).
tau_hi = tau0 * (1 + lift_hi)
hi1 = tps(phys=phys0, rate=R0 * gE_hi, tau=tau0)
hi2 = tps(phys=resbias_phys, rate=R0 * gE_hi, tau=tau0)
hi3 = tps(phys=resbias_phys, rate=R0 * gE_hi, tau=tau_hi)
print(f"S1 +E (HIGH g=1.088)              = {hi1:6.2f}")
print(f"S2 +R (HIGH bound 677.7)          = {hi2:6.2f}")
print(f"S3 +I21 (HIGH +7.5% tau)          = {hi3:6.2f}")
print(f"HIGH BAND TOTAL                   = {hi3:6.2f}  (vs 12.19: {hi3-12.19:+.2f}, {hi3/12.19:.2f}x)")

# Central (illustrative midpoint).
mid = tps(phys=(phys0 + resbias_phys) / 2, rate=R0 * 1.068,
          tau=tau0 * 1.05)
print(f"CENTRAL (E 1.068, R half, I21 +5%)= {mid:6.2f}")

print()
print(f"TARGET 24.4 -> LOW short by {24.4-low3:.2f}, HIGH short by {24.4-hi3:.2f} tok/s")

print()
print("=" * 130)
print("SABOTAGE (all levers inverted -> gain must collapse below baseline)")
print("=" * 130)
# inverted rate (FAR instead of NEAR), P-excl byte number (c1-a 844.0), inverted tau
sab = row("SAB inverted stack", 844.0, R0 / 1.068, tau0 / 1.075)
print(f"SABOTAGE collapses stack to {sab:.2f} < baseline 12.19 : "
      f"{'PASS' if sab < 12.19 else 'FAIL'}")

print()
print("=" * 130)
print("SINGLE-LEVER-ONLY sensitivity of HIGH stack (drop one lever at a time)")
print("=" * 130)
row("HIGH minus E  (R+I21 only)", resbias_phys, R0, tau_hi)
row("HIGH minus R  (E+I21 only)", phys0, R0 * gE_hi, tau_hi)
row("HIGH minus I21(E+R only)  ", resbias_phys, R0 * gE_hi, tau0)
