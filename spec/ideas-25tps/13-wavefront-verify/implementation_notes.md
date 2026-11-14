# implementation notes

## T1/T2 offline simulation (2026-11-14), no model run

Script: `tools/wavefront_sim.py` (python3 -I, run under nice -n 19). It calls the existing
`~/.kaplumba/dev/wt-gap20/spec/ideas-25tps/20-missing-33ms/evidence/cycle_table.py` for the buckets.

Measured inputs (server-cycle-trace.log, 244 cycles, cycle_table.py):
- cycle median 100.13 ms; kernel GPU busy 38.33 ms; SSD read wait 50.03 ms; signal 3.53; encode 1.30; other 7.48.
- Exactly one demand read wait per layer per cycle (RD block=0..47), so reads are shared across the block's lanes, not per lane.
  This is the key structural fact: a rejected guess does not remove the committed token's reads.

Model (assumptions, all stated in the script header):
- Block = lane 0 (committed) + guesses g1..g3. Lane j trails lane j-1 by one layer (KV dependency).
- Guess r decided at its own chain end; first rejection r cancels lanes r+1..3 -> saves (3-r) lag units.
- Lag bounds: upper = full layer (T/48 = 2.09 ms); lower = kernel share per layer (0.80 ms).
- Spec bytes: 149.2 MB (c1-stack-summary.txt, older 123 ms run) split over 3 lanes, just-in-time reads.

Results (E[saved] per cycle):
- 90/61/35: 1.15 ms (1.1%) upper, 0.44 ms (0.4%) lower; spec MB saved 0.7.
- 72/53/40: 1.87 ms (1.9%) upper, 0.72 ms (0.7%) lower; spec MB saved 1.2.
- Gate (>=15%): FAIL under both acceptance sets and both bounds.

Why it fails: the wavefront only lets lane 1 lead by one layer; no lane can be decided before its own last layer,
so there is nothing earlier to cancel. Ceiling check: even if all three trailing lanes vanished at zero cost,
the saving is at most 3 layers = 6.3 ms = 6.3% (upper-bound lag) — still below 15%.

Discrepancies noted: spec.md cites "40 MB/token speculative"; splash-ssd-stall-rootcause measured 149 MB spec / 109 MB demand per token.
The simulation uses 149 MB; with 40 MB the bytes result is ~4x smaller and still irrelevant to the gate.
