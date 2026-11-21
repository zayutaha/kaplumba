# W0b — calibrated speed model (3 independent helpers; math mode; write only in your job dir)

## M1
Build `speed_model.py` in your job directory (python3 stdlib, numpy optional). It predicts decode tok/s from a
small set of physical inputs, and it must reproduce the measured calibration points before anyone trusts it.

Inputs the model must take, per config: τ (committed tokens/cycle); expert bytes read per cycle; the fraction of
those bytes served from the OS page cache rather than the SSD (shipped READ_CACHE flags); SSD rate; fixed
GPU+host ms per cycle; and an overlap factor for how much SSD time hides behind compute. Use at most **3 fitted
parameters**. Everything else must come from FACTS.md or a cited measurement.

Calibration points: all MEASURED. Pull exact values from `FACTS.md` and `work/w0/w0-F4-{a,b,c}.md` (they cite the
result.json files; re-read those to get τ, bytes, wall and cached-file numbers where present):
1. The 6 spec-69 flags-OFF sweep arms (iso8300, shared9200, shared8100, shared7000, shared6000, shared4950).
2. t9 BASE flags-ON (472.6 MB/tok, 12.19 tok/s) and t9 TOK (460.5, 11.91).
3. 69 T4 cache A/B at 4950M: A flags off (454.9 MB/tok, 9.14) and B flags on (463.2, 10.855); Cached Files
   1.82–2.34 GB vs 3.72–3.85 GB.
4. 72 D23: A 11.29 @468.0 MB/tok, B 11.68 @426.0 MB/tok. The model must explain why −42 MB/tok gave only +0.39.
5. 72 D30: 9.095 vs 9.055 with flat MB/tok. Find out why its absolute level is ~9.1 and not ~12 (which binary and
   flags; cite).
Where τ or wall/token is missing for a point, derive it from the cited result.json counters
(`metrics.decode_cycle_ms`, `scheduler.decode_batches`, `model_timing.decode.total_wall_ms`,
`streamed_experts.decode.*`, `usage.completion_tokens`).

Required outputs (print them, and save them to `calibration.txt`):
- the fitted parameters;
- per point: predicted vs actual tok/s and % error;
- leave-one-out error for each point;
- PASS only if every point is within ±5% and every LOO error is within ±8%.
Then run the model on these what-ifs and print each: (a) Belady hit 74.2% at 2362 slots (reads/token = 409 ×
(1−hit)); (b) unused prefetch removed (−12.4% bytes); (c) SSD at 100% of the 6.69 GB/s ceiling; (d) τ 2.055 → 3.0
with bytes/cycle +30% and +60%; (e) what bytes/token gives 24.4 tok/s at τ 2.055.

**Sabotage (AGENTS §3):** add a `--sabotage` flag that multiplies one parameter by 1.5. Show that it makes the PASS
check fail, and save that output as `sabotage.txt`.

Report file sections: model equation; parameter values; calibration table; LOO table; PASS/FAIL; what-ifs;
sabotage result; caveats (≤8 lines). Label every number MEASURED/DERIVED/GUESS.
