# w0b-M1-c — calibrated speed model

Artifacts (all inside `work/w0b/w0b-M1-c/`): `speed_model.py` (pure stdlib, self-contained re-run),
`extract.py` + `extracted.json` (counter re-extraction), `calibration.txt`, `sabotage.txt`.
No model/engine loaded; no builds; every raw number re-read from the cited `result.json` files.

Labels: **MEASURED** = read/derived from result.json counters or a source grep/md5; **DERIVED** = arithmetic on
measured numbers (includes all fitted values); **GUESS** = none used.

## Model equation

```
wall_cycle_ms = G + (1-o) * B * (1-f) / R          tok/s = 1000 * tau / wall_cycle_ms
B  = x * tau                 (expert bytes read per cycle, MB/cycle)
f  = c * max(0, p - p0), cap 0.98   if the binary honours the shipped READ_CACHE flags;  else 0
p  = source_ready_hits / read       (MEASURED counter; ExpertStore.cpp:1556-1558)
```

Inputs per config (all MEASURED from the cited result.json by `extract.py`): `tau` =
`completion_tokens/decode_batches`; `x` = `streamed_experts.decode.read_bytes/completion_tokens`;
`p` = `source_ready_hits/read`; the flags classification is from a source grep + md5 (below).
The six inputs the assignment names are all present: `tau`, `B`, `f`, `R`, `G`, `o`.

`p` is the fraction of arena-miss routes whose read-ahead batch had all bytes already staged
(`sourceAvailability().ready`, `ExpertStore.cpp:1460-1473`); it is a genuine counter, not derived from wall time.
It separates the two regimes cleanly: flags-OFF reps 0.256–0.283, flags-ON reps 0.366–0.417 (MEASURED).

## Parameter values

| param | value | meaning | label |
|---|---|---|---|
| G | 32.7255 ms/cycle | fixed GPU+host cost per decode cycle | FITTED (DERIVED) |
| c | 2.0461 | maps `p-p0` to page-cache byte fraction f | FITTED (DERIVED) |
| p0 | 0.2698 | MEASURED flags-OFF mean of p (9 configs / 20 reps) | MEASURED |
| R | 4.84 GB/s (=MB/ms) | 1/0.20683 ms/MB, flags-OFF 6-arm sweep (FACTS.md:20-21) | DERIVED |
| o | 0.0 | overlap; gpu_ms/wall_ms = 99.8% (w0-F4-b:11); a free fit pins to 0 | MEASURED |

Only **2 fitted parameters** (≤3 allowed). If `o` is released it hits the 0 boundary, so it is reported as a
measured input. BASE derived values: `tau=2.055`, `x=472.6 MB/tok`, `B=971.2 MB/cyc`, `f=0.301` (all DERIVED).

## Calibration table (actual = published headline median, MEASURED)

| config | flags | tau | B MB/cyc | p | f | pred tok/s | actual tok/s | err % |
|---|---|---|---|---|---|---|---|---|
| iso8300 | OFF | 2.216 | 550.9 | 0.273 | 0.000 | 15.123 | 15.130 | −0.05 |
| shared9200 | OFF | 2.213 | 606.7 | 0.282 | 0.000 | 14.001 | 13.990 | +0.08 |
| shared8100 | OFF | 2.306 | 745.9 | 0.277 | 0.000 | 12.344 | 12.600 | −2.03 |
| shared7000 | OFF | 2.193 | 800.6 | 0.273 | 0.000 | 11.070 | 10.960 | +1.01 |
| shared6000 | OFF | 2.107 | 884.1 | 0.267 | 0.000 | 9.783 | 9.680 | +1.06 |
| shared4950 | OFF | 2.176 | 981.0 | 0.267 | 0.000 | 9.243 | 9.590 | −3.61 |
| t9BASE | ON | 2.055 | 971.3 | 0.417 | 0.301 | 11.884 | 12.190 | −2.51 |
| t9TOK | ON | 2.289 | 1054.1 | 0.408 | 0.283 | 12.119 | 11.910 | +1.76 |
| t4A | OFF | 2.081 | 947.0 | 0.268 | 0.000 | 9.113 | 9.140 | −0.29 |
| t4B | ON | 2.177 | 1008.5 | 0.374 | 0.213 | 11.068 | 10.855 | +1.96 |
| d23A | ON | 2.153 | 1007.6 | 0.380 | 0.225 | 11.096 | 11.290 | −1.71 |
| d23B | ON | 2.251 | 958.7 | 0.369 | 0.203 | 11.806 | 11.680 | +1.07 |
| d30A | OFF | 2.123 | 955.7 | 0.259 | 0.000 | 9.224 | 9.095 | +1.42 |
| d30B | OFF | 2.172 | 982.2 | 0.261 | 0.000 | 9.216 | 9.055 | +1.78 |

Max |in-sample error| = **3.61%** (DERIVED). Actual medians cited from w0-F4-a:5-10, F4-b:5-25,
F4-c:5-14 and FACTS.md:12-18; counters re-derived by `extract.py` from the `result.json` named there.

## LOO table (refit G,c on other 13 configs, predict held-out)

| hold | G refit | c refit | pred | actual | err % |
|---|---|---|---|---|---|
| iso8300 | 32.742 | 2.0468 | 15.121 | 15.130 | −0.06 |
| shared9200 | 32.700 | 2.0452 | 14.003 | 13.990 | +0.10 |
| shared8100 | 33.228 | 2.0657 | 12.311 | 12.600 | −2.29 |
| shared7000 | 32.486 | 2.0368 | 11.084 | 10.960 | +1.13 |
| shared6000 | 32.497 | 2.0372 | 9.793 | 9.680 | +1.17 |
| shared4950 | 33.392 | 2.0721 | 9.217 | 9.590 | −3.89 |
| t9BASE | 32.600 | 1.9743 | 11.748 | 12.190 | −3.62 |
| t9TOK | 32.823 | 2.0943 | 12.207 | 11.910 | +2.49 |
| t4A | 32.783 | 2.0484 | 9.111 | 9.140 | −0.32 |
| t4B | 32.648 | 2.0712 | 11.103 | 10.855 | +2.28 |
| d23A | 32.772 | 2.0220 | 11.062 | 11.290 | −2.02 |
| d23B | 32.661 | 2.0577 | 11.824 | 11.680 | +1.23 |
| d30A | 32.442 | 2.0351 | 9.235 | 9.095 | +1.54 |
| d30B | 32.379 | 2.0326 | 9.230 | 9.055 | +1.93 |

Max |LOO error| = **3.89%** (DERIVED).

## PASS / FAIL

**PASS** — in-sample 3.61% ≤ 5% and LOO 3.89% ≤ 8% (all DERIVED). The model reproduces the flags-OFF
sweep, the two flags-ON t9 points, the T4 cache A/B (+1.72 at flat bytes), D23 and D30 in one equation.

Null explanations (required by R2):
- **D23 (−42 MB/tok → only +0.39 tok/s):** τ rose 2.153→2.251 (+4.6%) while x fell 467.9→426.0, so
  bytes/cycle fell only 1007.6→958.7 (−4.9%), not −9% (all DERIVED from counters). The model gives
  11.096→11.806 (+0.71), inside d23B's measured spread of 0.89 (F4-c:13). The remaining ~0.3 tok/s is
  D23 B's measured arena churn — 3–4 grow-to-5750M/shrink-back per run, peak +1.8 GB (F4-b:23,
  FACTS.md:23): counter wall/cycle B = 195.96 ms vs model 190.6 ms ≈ +5.4 ms/cycle of unmodelled host work.
  So the headline byte cut is mostly absorbed by higher τ and by arena-grow churn, not a clean speed win.
- **D30 (~9.1 not ~12):** the D30 binary is `wt-72-d30/build-d30/splash`, md5 `bac6ebcb…`, and its
  `runtime/model/ExpertStore.cpp` has **no** `SPLASH_EXPERT_READ_CACHE` handler (grep: no match), while the
  shipped `wt-59-t4i` has it at `ExpertStore.cpp:393,1874` (md5 `9a8f9647…`, identical to the shipped
  `bin/stack/splash`). Hence the launcher's flags are ignored: p=0.259/0.261 (flags-OFF level) even with
  3.7–3.9 GB file-backed, so f=0 and R stays ~4.1 GB/s → 9.22/9.22 predicted vs 9.095/9.055 (MEASURED).
  Its +5 pp console `decode_hit_rate` is the PLE row cache, not expert hit; bytes stayed flat
  (450.1→452.2 MB/tok, F4-c:14), so the null is reproduced (F4-a:34, F4-c:26).

## What-ifs (parameters held; BASE f = 0.301 from its MEASURED p)

| case | inputs | predicted tok/s | label |
|---|---|---|---|
| BASE validation | τ 2.055, x 472.6, B 971.2, f 0.301, R 4.84 | 11.88 (actual 12.19) | DERIVED |
| (a) Belady 74.2% @2362, 409×0.258 = 105.5 reads/tok | x 253.8 MB/tok | **19.02** | reads DERIVED FACTS.md:36; 2.405 MB/read FACTS.md:70 |
| (b) unused prefetch removed −12.4% bytes | x 414.0 MB/tok | **13.21** | −12.4% MEASURED FACTS.md:13 |
| (c) SSD at 6.69 GB/s ceiling | R 4.84→6.69 | **15.32** | ceiling MEASURED FACTS.md:86 |
| (d) τ→3.0, bytes/cycle +30% | x 420.9 MB/tok | **13.95** | bytes/cyc DERIVED |
| (d) τ→3.0, bytes/cycle +60% | x 518.0 MB/tok | **11.67** | DERIVED |
| (e) bytes/tok for 24.4 tok/s @τ 2.055 | x **173.6 MB/tok** (÷2.72) | 24.40 | target MEASURED spec.md:6 |

Reading (all DERIVED): perfect replacement alone reaches ~19, not 24.4 (agrees FACTS.md:36-38); raising τ
buys little if bytes/cycle rise with it; 24.4 at today's τ needs ÷2.72 bytes/token.

## Sabotage result (AGENTS §3)

`--sabotage` multiplies fitted `c` by 1.5 (2.0461→3.0692) with G unchanged and no refit; saved to
`sabotage.txt`. Flags-on points blow up (t9TOK +21.6%, t9BASE +18.1%) while flags-off points are unchanged.
Max in-sample error 3.61% → **21.60%**, max LOO 3.89% → **23.22%**, **PASS → FAIL**. The page-cache term is
genuinely load-bearing and the PASS check is falsifiable; reverting c restores PASS.

## Caveats (≤8 lines)

1. No direct "bytes served from OS page cache" counter exists (NOT FOUND); `f` uses the MEASURED `source_ready_hits/read` counter minus its MEASURED flags-OFF baseline, scaled by fitted c — independent of wall time, but still a proxy.
2. `R=4.84` is the flags-OFF marginal rate; case (c) assumes the physical 6.69 ceiling is reachable for this read mix (NOT measured at 10.7 GB, and 6.69 < the 6.875 gate per FACTS.md:121).
3. What-ifs hold f, G, o fixed at BASE; a change that alters reads/token also alters the cache-hit counter, so (a)/(b)/(e) are single-variable estimates (DERIVED, not live).
4. The 6-arm sweep is a 15 GB-class series; only shared4950 is the shipped 10.7 GB config (F4-a note 2). shared4950's counter aggregate is 9.42 tok/s vs published 9.59 (median-of-turns convention), giving the worst −3.61% residual — a convention gap, not a regime error.
5. `o=0` is a boundary/measured value; gpu_ms/wall_ms=99.8% (F4-b:11) supports it, but a small hidden overlap cannot be excluded from these counters.
6. D23's +0.39 is inside spread with one negative pair (F4-c:13); its explanation relies on the measured grow/shrink churn, which is documented but not timed per cycle.
7. D30's classification rests on a source grep + md5, not a live flag test; its launcher does set the flags, only the binary ignores them.
8. GUESS: none. Scripts use stdlib only and reproduce the table from a clean run (`python3 speed_model.py`).
