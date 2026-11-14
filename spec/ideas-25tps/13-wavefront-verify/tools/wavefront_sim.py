# Offline T1 simulation: early-abort wavefront verify. No model, no GPU.
# usage: python3 -I wavefront_sim.py [server-cycle-trace.log] [cycle_table.py]
# Step 1: reuse cycle_table.py (run as a subprocess) for the measured per-cycle buckets.
# Step 2: lane model. Block = 4 lanes: lane 0 = committed token, lanes 1..3 = guesses g1..g3.
#   Lane j trails lane j-1 by one layer (position j needs position j-1's KV at the same layer).
#   Guess k is decided when its own chain finishes (its logits need all 48 layers), so the first
#   rejected guess r cancels lanes r+1..3. Cycle ends at lane r's finish instead of lane 3's.
#   Spec bytes split evenly over the 3 guess lanes; reads just-in-time (no deep prefetch), so
#   lane j has (j-r)/48 of its reads left when lane r decides.
import sys, subprocess, os
HERE = os.path.dirname(os.path.abspath(__file__))
LOG = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
    '~/.kaplumba/dev/wt-gap20/spec/ideas-25tps/20-missing-33ms/evidence/server-cycle-trace.log')
TABLE = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser(
    '~/.kaplumba/dev/wt-gap20/spec/ideas-25tps/20-missing-33ms/evidence/cycle_table.py')
out = subprocess.run(['nice', '-n', '19', 'python3', '-I', TABLE, LOG], capture_output=True, text=True).stdout
vals = {}
for line in out.splitlines():
    if 'median' in line and 'ms' in line:
        vals[line.split()[0] + ('_' + line.split()[1] if line.startswith('SSD') or line.startswith('GPU') else '')] = line
kern = float([l for l in out.splitlines() if l.startswith('kernel')][0].split('median')[1].split()[0])
rd = float([l for l in out.splitlines() if l.startswith('SSD')][0].split('median')[1].split()[0])
T = float([l for l in out.splitlines() if 'measured cycle median' in l][0].split('measured cycle median')[1].split()[0])
LAYERS = 48
SPEC_MB_TOKEN = 149.2   # splash-ssd-stall-rootcause/evidence/c1-stack-summary.txt (spec side, one token cycle)
print(f'measured: cycle {T:.2f} ms  kernel {kern:.2f}  SSD read wait {rd:.2f}  (cycle_table.py)')
ALPHAS = {'90/61/35': (0.90, 0.61, 0.35), '72/53/40': (0.72, 0.53, 0.40)}
for name, a in ALPHAS.items():
    # P(first rejection at guess r), r=1..3 ; P(none)
    p = {}; surv = 1.0
    for k, ak in enumerate(a, start=1):
        p[k] = surv * (1 - ak); surv *= ak
    p_none = surv
    for lag_name, lag in (('upper: lag=full layer', T / LAYERS), ('lower: lag=kernel share', kern / LAYERS)):
        ms = 0.0; mb = 0.0
        for r, pr in p.items():
            ms += pr * (3 - r) * lag
            for j in range(r + 1, 4):
                mb += pr * (SPEC_MB_TOKEN / 3) * (j - r) / LAYERS
        ms_pct = 100 * ms / T
        print(f'{name} | {lag_name}: P(r)={p[1]:.3f},{p[2]:.3f},{p[3]:.3f} none={p_none:.3f} | '
              f'E[ms saved/cycle]={ms:.2f} ({ms_pct:.1f}% of cycle) | E[spec MB saved/cycle]={mb:.1f}')
