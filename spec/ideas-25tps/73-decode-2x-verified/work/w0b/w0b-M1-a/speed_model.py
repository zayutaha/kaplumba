#!/usr/bin/env python3
"""
speed_model.py -- calibrated per-cycle decode speed model (spec 73 / R2).

PREDICTS decode tok/s from physical inputs, per config:
  tau  : committed tokens / decode cycle
  B    : expert bytes READ per cycle (MB/cycle) -- includes demand+prefetch reads
  f    : fraction of those bytes served by the OS page cache (READ_CACHE flags)
  R    : physical SSD read rate (GB/s == MB/ms) for this random-access workload
  G    : fixed GPU+host ms per cycle = g * tau
  o    : overlap factor (fraction of SSD time hidden behind GPU/host compute)

MODEL (wall-clock per cycle):
  wall_cyc = G + (1 - o) * (1 - f) * B / R
           = g*tau + (1 - o) * (1 - f) * B / R
  tok/s    = 1000 * tau / wall_cyc

FITTED PARAMETERS (exactly 3): g, o, cfit.  Everything else is MEASURED or a
cited measurement.  cfit maps a MEASURED cache-hit counter to f:
  f = min(0.98, cfit * srh)  when READ_CACHE on;  f = 0 when off,
where srh = streamed_experts.decode.source_ready_hits / .routed
       = fraction of arena misses whose bytes were already ready from the
         source pipeline / OS cache (ExpertStore.cpp:1554-1558, wt-59-t4i).
No direct "bytes served from page cache" counter exists in the result.json
files (NOT FOUND), hence this measured-proxy + one fitted scale.

DATA provenance: every CAL row was derived from the cited result.json files by
extract.py / extra.py in this directory (counters: usage.completion_tokens,
scheduler.decode_batches, model_timing.decode.total_wall_ms,
streamed_experts.decode.read_bytes, streamed_experts.decode.source_ready_hits,
streamed_experts.decode.routed).  MEASURED, aggregated across each config's reps.

Usage:
  python3 speed_model.py                 # fit + calibration + what-ifs -> calibration.txt
  python3 speed_model.py --sabotage      # multiply one fitted param x1.5 -> sabotage.txt
"""
import sys

R_SSD = 4.2   # GB/s. MEASURED flags-off achieved random-expert read rate:
              #   69 T2 sweep effective 3.74-4.29 GB/s (extract.py 'eff GB/s');
              #   F4-b row10 shared4950 = 4.25 GB/s; FACTS.md:16 SSD 5.77 logical @BASE.
              #   Physical rand2m ceiling 6.47-6.70 GB/s (FACTS.md:86) used in what-if (c).

# config -> measured inputs.  flag=1 means the shipped binary with SPLASH_EXPERT_READ_CACHE=1
# (wt-59-t4i ExpertStore.cpp:393); flag=0 means F_NOCACHE.  D30 flag=0 because the
# wt-72-d30 custom binary has NO expertReadsCacheable()/SPLASH_EXPERT_READ_CACHE symbol at all
# (grep of wt-72-d30/runtime/model/ExpertStore.cpp), so the env flag is ignored -> ~9.1 not ~12.
CAL = {
  'sweep_iso8300'    : dict(tau=2.216099, B=550.782401, W=146.710758, srh=0.06815016, flag=0, headline=15.130,
                             src='69ev/t2/sweep/iso8300_{1,2}/result.json; F4-c:5'),
  'sweep_shared9200' : dict(tau=2.213256, B=606.700295, W=157.825812, srh=0.08298599, flag=0, headline=13.990,
                             src='69ev/t2/sweep/shared9200_{1,2}/result.json; F4-c:6'),
  'sweep_shared8100' : dict(tau=2.306306, B=745.890947, W=185.758877, srh=0.10034155, flag=0, headline=12.600,
                             src='69ev/t2/sweep/shared8100_{1,2}/result.json; F4-c:7'),
  'sweep_shared7000' : dict(tau=2.192719, B=800.316903, W=200.409487, srh=0.11239295, flag=0, headline=10.960,
                             src='69ev/t2/sweep/shared7000_{1,2}/result.json; F4-c:8'),
  'sweep_shared6000' : dict(tau=2.106996, B=884.043088, W=217.871469, srh=0.12907396, flag=0, headline=9.680,
                             src='69ev/t2/sweep/shared6000_{1,2}/result.json; F4-c:9'),
  'sweep_shared4950' : dict(tau=2.175637, B=980.843995, W=231.040534, srh=0.12967637, flag=0, headline=9.590,
                             src='69ev/t2/sweep/shared4950_{1,2}/result.json; F4-c:10'),
  't9_BASE'          : dict(tau=2.055224, B=971.285336, W=168.229216, srh=0.20033375, flag=1, headline=12.190,
                             src='69ev/t9/tenGB/BASE_1/result.json; FACTS.md:12-15; F4-c:11'),
  't9_TOK'           : dict(tau=2.289121, B=1054.132105, W=188.536662, srh=0.20210837, flag=1, headline=11.910,
                             src='69ev/t9/tenGB/TOK_1/result.json; F4-c:11'),
  't4_A'             : dict(tau=2.081301, B=946.964354, W=225.913424, srh=0.13056524, flag=0, headline=9.140,
                             src='69ev/t4/cache/A_{1,2}/result.json; F4-c:12'),
  't4_B'             : dict(tau=2.175637, B=1007.805176, W=198.709989, srh=0.18026817, flag=1, headline=10.855,
                             src='69ev/t4/cache/B_{1,2}/result.json; F4-c:12'),
  'd23_A'            : dict(tau=2.154294, B=1008.328811, W=193.212014, srh=0.18380637, flag=1, headline=11.290,
                             src='wt-72-d23/out/abab/A_{1,2,3}/result.json; F4-c:13'),
  'd30_A'            : dict(tau=2.121547, B=954.943462, W=236.898199, srh=0.12473317, flag=0, headline=9.095,
                             src='wt-72-d30/out-d30/ab/A_{1,2,3}/result.json; F4-c:14'),
  'd23_B'            : dict(tau=2.248902, B=957.972624, W=195.815351, srh=0.16245776, flag=1, headline=11.680,
                             src='wt-72-d23/out/abab/B_{1,2,3}/result.json; F4-c:13'),
  'd30_B'            : dict(tau=2.171536, B=982.056767, W=241.382967, srh=0.12637731, flag=0, headline=9.055,
                             src='wt-72-d30/out-d30/ab/B_{1,2,3}/result.json; F4-c:14'),
}
ORDER = list(CAL)


def page_frac(row, cfit, sabotage=False):
    """f from READ_CACHE flag + measured source-ready-hit fraction."""
    if not row['flag']:
        return 0.0
    c = cfit * 1.5 if sabotage else cfit
    return min(0.98, c * row['srh'])


def wall_cycle(g, o, cfit, tau, B, row, R=R_SSD, sabotage=False):
    f = page_frac(row, cfit, sabotage) if row is not None else 0.0
    return g * tau + (1 - o) * (1 - f) * B / R


def tps(g, o, cfit, tau, B, row, R=R_SSD, sabotage=False):
    return 1000.0 * tau / wall_cycle(g, o, cfit, tau, B, row, R, sabotage)


def err_w(p, rows):
    g, o, cfit = p
    return max(abs(wall_cycle(g, o, cfit, r['tau'], r['B'], r) - r['W']) / r['W'] * 100 for r in rows)


def nelder_mead(f, x0, step=(3.0, 0.10, 0.30), iters=4000, tol=1e-11):
    """Small pure-stdlib Nelder-Mead (minimise f)."""
    n = len(x0)
    simplex = [list(x0)]
    for i in range(n):
        p = list(x0); p[i] += step[i]; simplex.append(p)
    fv = [f(p) for p in simplex]
    for _ in range(iters):
        order = sorted(range(n + 1), key=lambda i: fv[i])
        simplex = [simplex[i] for i in order]; fv = [fv[i] for i in order]
        if max(abs(fv[0] - fv[i]) for i in range(1, n + 1)) < tol and \
           max(max(abs(simplex[0][j] - simplex[i][j]) for j in range(n)) for i in range(1, n + 1)) < tol:
            break
        cen = [sum(simplex[i][j] for i in range(n)) / n for j in range(n)]
        xr = [cen[j] + (cen[j] - simplex[-1][j]) for j in range(n)]
        fr = f(xr)
        if fr < fv[0]:
            xe = [cen[j] + 2 * (xr[j] - cen[j]) for j in range(n)]
            fe = f(xe)
            simplex[-1], fv[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < fv[-2]:
            simplex[-1], fv[-1] = xr, fr
        else:
            xc = [cen[j] + 0.5 * ((xr if fr < fv[-1] else simplex[-1])[j] - cen[j]) for j in range(n)]
            fc = f(xc)
            if fc < min(fr, fv[-1]):
                simplex[-1], fv[-1] = xc, fc
            else:
                for i in range(1, n + 1):
                    simplex[i] = [(simplex[i][j] + simplex[0][j]) / 2 for j in range(n)]
                    fv[i] = f(simplex[i])
    k = min(range(n + 1), key=lambda i: fv[i])
    return tuple(simplex[k]), fv[k]


def fit(rows):
    """Minimax fit of (g, o, cfit) to wall/cycle, multi-start for robustness."""
    best = None
    for seed in ([16.0, 0.12, 1.50], [14.0, 0.10, 1.30], [18.0, 0.20, 1.60], [12.0, 0.00, 1.20]):
        p, v = nelder_mead(lambda x: err_w(x, rows), seed)
        if best is None or v < best[1]:
            best = (p, v)
    return best


def main():
    sabotage = '--sabotage' in sys.argv
    out = []
    def P(s=''):
        out.append(s); print(s)

    P("=== spec 73 R2 -- calibrated per-cycle decode speed model ===")
    P("MODEL:  wall_cyc[ms] = g*tau + (1-o)*(1-f)*B/R ;  tok/s = 1000*tau/wall_cyc")
    P("        f = min(0.98, cfit*srh) if READ_CACHE on else 0 ; srh=source_ready_hits/routed")
    P("FITTED (3): g [ms/token], o [overlap], cfit [cache-hit->byte-fraction scale].")
    P("INPUT (MEASURED): tau, B [MB/cyc], srh, W [ms/cyc] from result.json counters;")
    P("                  R = %.2f GB/s (flags-off achieved random-expert read rate, FACTS.md:16,86)." % R_SSD)

    rows = [CAL[k] for k in ORDER]
    (g, o, cfit), maxerr = fit(rows)
    if sabotage:
        # AGENTS §3 sabotage: inflate cfit 1.5x -> must break the PASS check.
        cfit_used = cfit * 1.5
        P("\n*** SABOTAGE ON: cfit multiplied by 1.5 (%.4f -> %.4f) ***" % (cfit, cfit_used))
    else:
        cfit_used = cfit

    P("\nFITTED PARAMETERS:")
    P("  g    = %.4f ms/token   (fixed GPU+host per token; G=g*tau per cycle)" % g)
    P("  o    = %.4f            (fraction of SSD time hidden behind compute)" % o)
    P("  cfit = %.4f            (srh -> page-cache byte fraction)" % cfit_used)

    # Calibration table (predict vs actual, counter-consistent wall/cycle and tok/s)
    P("\nCALIBRATION TABLE  (actual = counter-derived from result.json; headline = published median)")
    P("%-18s %5s %7s %6s %7s %8s %8s %7s %8s" %
      ("config", "tau", "B(MB/c)", "f", "Wmeas", "Wpred", "act_tps", "pred_tps", "err%"))
    errs = {}
    for k in ORDER:
        r = CAL[k]
        f = page_frac(r, cfit_used, sabotage)
        wp = wall_cycle(g, o, cfit_used, r['tau'], r['B'], r, sabotage=sabotage)
        a = 1000.0 * r['tau'] / r['W']            # counter-derived actual tok/s
        pr = 1000.0 * r['tau'] / wp               # predicted tok/s
        e = (pr - a) / a * 100
        errs[k] = e
        P("%-18s %5.3f %7.1f %6.3f %7.2f %8.2f %8.3f %8.3f %+7.2f%%" %
          (k, r['tau'], r['B'], f, r['W'], wp, a, pr, e))
    maxe = max(abs(v) for v in errs.values())
    P("\nmax |in-sample tok/s error| = %.2f%%   (limit 5%%)" % maxe)

    # Leave-one-out: fit on 13, predict held-out
    P("\nLEAVE-ONE-OUT (fit params on the other 13 points, predict held-out):")
    loo = {}
    for k in ORDER:
        tr = [CAL[x] for x in ORDER if x != k]
        (pg, po, pc), _ = fit(tr)
        if sabotage:
            pc *= 1.5
        r = CAL[k]
        pr = tps(pg, po, pc, r['tau'], r['B'], r, sabotage=sabotage)
        a = 1000.0 * r['tau'] / r['W']
        e = (pr - a) / a * 100
        loo[k] = e
        P("  %-18s actual=%7.3f pred=%7.3f  LOOerr=%+6.2f%%" % (k, a, pr, e))
    maxloo = max(abs(v) for v in loo.values())
    P("worst |LOO error| = %.2f%%   (limit 8%%)" % maxloo)

    passed = (maxe <= 5.0 and maxloo <= 8.0)
    P("\nPASS" if passed else "\nFAIL")
    if not passed:
        P("  reason: %s" % ("sabotage inflated cfit" if sabotage else
                           "in-sample %.2f>5 or LOO %.2f>8" % (maxe, maxloo)))

    # ---- what-ifs, all relative to shipped BASE (flag on), params held fixed ----
    b = CAL['t9_BASE']
    tau0, B0, srh0 = b['tau'], b['B'], b['srh']
    f0 = min(0.98, cfit_used * srh0)
    def scenario(name, tau, B, R, f):
        # build a synthetic row carrying f via a fake srh (flag on) so page_frac reproduces f
        row = dict(flag=1, srh=f / cfit_used) if cfit_used else dict(flag=1, srh=0)
        row['srh'] = min(1.0, f / cfit_used) if cfit_used else 0.0
        # protect against cfit scaling in sabotage path: compute f directly
        wall = g * tau + (1 - o) * (1 - f) * B / R
        p = 1000.0 * tau / wall
        P("  %-52s tau=%.3f B=%7.1f f=%.3f R=%.2f -> %6.2f tok/s" % (name, tau, B, f, R, p))
        return p

    P("\nWHAT-IFS (shipped BASE; g,o,cfit held; tok/s predicted):")
    base_p = scenario("BASE today (validation)", tau0, B0, R_SSD, f0)
    # (a) Belady hit 74.2% @2362 slots: reads/tok 409*(1-.742)=105.5; bytes/tok=105.5*2.405=253.7
    reads0 = 409 * (1 - 0.520)         # 196.5 (FACTS.md:14)
    reads_b = 409 * (1 - 0.742)        # 105.5 (FACTS.md:36)
    mbptok_b = b['B'] / tau0 * reads_b / reads0
    scenario("(a) Belady 74.2% hit -> 253.7 MB/tok", tau0, mbptok_b * tau0, R_SSD, f0)
    # (b) unused prefetch removed (-12.4% bytes, FACTS.md:13)
    scenario("(b) unused prefetch removed (-12.4% bytes)", tau0, B0 * 0.876, R_SSD, f0)
    # (c) SSD at 100% of 6.69 GB/s ceiling (FACTS.md:86)
    scenario("(c) SSD at 6.69 GB/s ceiling", tau0, B0, 6.69, f0)
    # (d) tau 2.055 -> 3.0 with bytes/cycle +30% / +60%
    scenario("(d1) tau=3.0, bytes/cycle +30%", 3.0, B0 * 1.30, R_SSD, f0)
    scenario("(d2) tau=3.0, bytes/cycle +60%", 3.0, B0 * 1.60, R_SSD, f0)
    # (e) bytes/token for 24.4 tok/s at tau0
    wall_t = 1000.0 * tau0 / 24.4
    Bneed = (wall_t - g * tau0) * R_SSD / ((1 - o) * (1 - f0))
    P("  (e) bytes/token giving 24.4 tok/s @tau=%.3f: %.1f MB/cycle = %.1f MB/tok" %
      (tau0, Bneed, Bneed / tau0))

    # save
    fn = 'sabotage.txt' if sabotage else 'calibration.txt'
    with open(fn, 'w') as fh:
        fh.write('\n'.join(out) + '\n')
    P("\n(saved to %s)" % fn)


if __name__ == '__main__':
    main()
