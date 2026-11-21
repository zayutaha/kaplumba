#!/usr/bin/env python3
import json
exec(open("proto4.py").read().split("def search")[0])  # rows
HEAD={'sweep_iso8300':15.13,'sweep_shared9200':13.99,'sweep_shared8100':12.60,'sweep_shared7000':10.96,
 'sweep_shared6000':9.68,'sweep_shared4950':9.59,'t9_BASE':12.19,'t9_TOK':11.91,'t4_A':9.14,'t4_B':10.855,
 'd23_A':11.29,'d23_B':11.68,'d30_A':9.095,'d30_B':9.055}
print("CAL = {")
for r in rows:
    print("  %-18s dict(tau=%.6f, B=%.6f, W=%.6f, srh=%.8f, flag=%d, headline=%.3f)," % (
        repr(r['c']), r['tau'], r['B'], r['W'], r['f_raw'], r['flag'], HEAD[r['c']]))
print("}")
