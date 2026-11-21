# w0b-M1-a — calibrated speed model

Script: `work/w0b/w0b-M1-a/speed_model.py` (pure Python stdlib; self-contained; re-run with `python3 speed_model.py`).
Outputs saved: `work/w0b/w0b-M1-a/calibration.txt`, `work/w0b/w0b-M1-a/sabotage.txt`.

All calibration inputs were re-derived by me from the raw `result.json` files via `extract.py`/`extra.py`
in the same directory (counters: `usage.completion_tokens`, `scheduler.decode_batches`,
`model_timing.decode.total_wall_ms`, `streamed_experts.decode.read_bytes`,
`streamed_experts.decode.source_ready_hits`, `streamed_experts.decode.routed`). Labels: **MEASURED** =
read/derived from those files; **DERIVED** = arithmetic on measured numbers; **GUESS** = none used.

## Model equation

```
wall_cyc [ms] = G + (1-o)*(1-f)*B/R = g*tau + (1-o)*(1-f)*B/R
tok/s         = 1000*tau / wall_cyc
f             = min(0.98, cfit*srh)   if READ_CACHE on;  f = 0 if off
srh           = source_ready_hits / routed   (fraction of arena misses whose bytes were already
                ready from the source pipeline / OS cache; wt-59-t4i ExpertStore.cpp:1554-1558)
```

Per-config inputs (all MEASURED from result.json, except R which is a cited measurement):
`tau` (committed tok/cycle), `B` (expert read bytes/cycle, MB), `f` (page-cache byte fraction),
`R` (SSD rate, GB/s = MB/ms), `G=g*tau` (fixed GPU+host ms/cycle), `o` (overlap factor).

Exactly 3 fitted parameters: `g`, `o`, `cfit`. Fit = minimax on wall/cycle (Nelder-Mead, pure stdlib,
multi-start). `R = 4.2 GB/s` is MEASURED (flags-off achieved random-expert read rate: T2 sweep
effective 3.74–4.29 GB/s from extract.py; F4-b:10 shared4950 = 4.25; FACTS.md:16,86). It is NOT fitted.

## Parameter values

| param | value | meaning | label |
|---|---|---|---|
| g | 16.1374 ms/token | fixed GPU+host cost per token (G = g·tau per cycle; FACTS.md:20 flags-off intercept 14.76 ms/tok is the independent cross-check) | DERIVED (fitted) |
| o | 0.1159 | fraction of SSD read time hidden behind compute | DERIVED (fitted) |
| cfit | 1.5067 | maps measured cache-hit counter `srh` to page-cache byte fraction f | DERIVED (fitted) |
| R | 4.2 GB/s | SSD rate for this workload (physical rand2m ceiling 6.47–6.70 GB/s reserved for what-if c) | MEASURED |

## Calibration table (actual = counter-derived tok/s; published headline median shown for reference)

| config | tau | B (MB/cyc) | f | Wmeas ms | Wpred ms | actual tok/s | pred tok/s | err % | headline tgs |
|---|---|---|---|---|---|---|---|---|---|
| iso8300 | 2.216 | 550.8 | 0.000 | 146.71 | 151.70 | 15.105 | 14.608 | −3.29 | 15.13 |
| shared9200 | 2.213 | 606.7 | 0.000 | 157.83 | 163.43 | 14.023 | 13.543 | −3.43 | 13.99 |
| shared8100 | 2.306 | 745.9 | 0.000 | 185.76 | 194.23 | 12.416 | 11.874 | −4.36 | 12.60 |
| shared7000 | 2.193 | 800.3 | 0.000 | 200.41 | 203.86 | 10.941 | 10.756 | −1.69 | 10.96 |
| shared6000 | 2.107 | 884.0 | 0.000 | 217.87 | 220.10 | 9.671 | 9.573 | −1.01 | 9.68 |
| shared4950 | 2.176 | 980.8 | 0.000 | 231.04 | 241.58 | 9.417 | 9.006 | −4.36 | 9.59 |
| t9_BASE | 2.055 | 971.3 | 0.302 | 168.23 | 175.91 | 12.217 | 11.683 | −4.37 | 12.19 |
| t9_TOK | 2.289 | 1054.1 | 0.305 | 188.54 | 191.27 | 12.142 | 11.968 | −1.43 | 11.91 |
| t4_A | 2.081 | 947.0 | 0.000 | 225.91 | 232.93 | 9.213 | 8.935 | −3.01 | 9.14 |
| t4_B | 2.176 | 1007.8 | 0.272 | 198.71 | 189.64 | 10.949 | 11.473 | +4.79 | 10.855 |
| d23_A | 2.154 | 1008.3 | 0.277 | 193.21 | 188.24 | 11.150 | 11.444 | +2.64 | 11.29 |
| d30_A | 2.122 | 954.9 | 0.000 | 236.90 | 235.26 | 8.956 | 9.018 | +0.70 | 9.095 |
| d23_B | 2.249 | 958.0 | 0.245 | 195.82 | 188.59 | 11.485 | 11.925 | +3.83 | 11.68 |
| d30_B | 2.172 | 982.1 | 0.000 | 241.38 | 241.77 | 8.996 | 8.982 | −0.16 | 9.055 |

Max |in-sample tok/s error| = **4.79%** (limit 5%). All 14 points within ±5%.

## Leave-one-out table (fit on other 13, predict held-out)

| config | actual tok/s | pred tok/s | LOO err % |
|---|---|---|---|
| iso8300 | 15.105 | 14.608 | −3.29 |
| shared9200 | 14.023 | 13.543 | −3.43 |
| shared8100 | 12.416 | 11.807 | −4.90 |
| shared7000 | 10.941 | 10.756 | −1.69 |
| shared6000 | 9.671 | 9.573 | −1.01 |
| shared4950 | 9.417 | 8.888 | −5.62 |
| t9_BASE | 12.217 | 11.463 | −6.17 |
| t9_TOK | 12.142 | 11.968 | −1.43 |
| t4_A | 9.213 | 8.935 | −3.01 |
| t4_B | 10.949 | 11.538 | +5.39 |
| d23_A | 11.150 | 11.444 | +2.64 |
| d30_A | 8.956 | 9.018 | +0.70 |
| d23_B | 11.485 | 11.925 | +3.83 |
| d30_B | 8.996 | 8.982 | −0.16 |

Worst |LOO error| = **6.17%** (limit 8%).

## PASS / FAIL

**PASS** — in-sample 4.79% ≤ 5% and LOO 6.17% ≤ 8%. (Prediction checked against counter-derived
tok/s; the published headline medians differ from the counter aggregate by 0.2–1.8% because they
median per-turn rates rather than total-tokens/total-wall — see caveats.)

Null explanations (R2 requirement):
- **D23 (−42 MB/tok gave only +0.39):** MB/tok fell 1008→958 per cycle only −5% because τ rose
  2.154→2.249 (+4.4%); most of the headline −42 MB/tok was absorbed by more tokens/cycle, not fewer
  bytes/cycle. Model predicts +0.29 tok/s (11.150→11.444), close to the measured +0.39, versus the
  old bytes-only fit's +0.76. The remaining shortfall is the +1.8 GB peak-footprint instability that
  killed D23 (`FACTS.md:121`, F4-c:13).
- **D30 (~9.1 not ~12):** its binary is a custom build `wt-72-d30/build-d30/splash`, which has NO
  `expertReadsCacheable()` / `SPLASH_EXPERT_READ_CACHE` symbol in `runtime/model/ExpertStore.cpp`
  (grep: D30 tree has none; shipped `wt-59-t4i/...:393` does). So the flag is ignored → f=0 → ~4 GB/s
  → 9.1 tok/s. Model assigns f=0 and predicts 8.96/9.00 (err +0.7%/−0.2%).

## What-ifs (shipped BASE, params held; all DERIVED from model)

| scenario | tau | B MB/cyc | f | R GB/s | predicted tok/s |
|---|---|---|---|---|---|
| BASE today (validation) | 2.055 | 971.3 | 0.302 | 4.20 | 11.68 (actual 12.22, −4.4%) |
| (a) Belady 74.2% hit → 253.7 MB/tok (reads/tok 409·(1−0.742)=105.5) | 2.055 | 522.1 | 0.302 | 4.20 | 18.70 |
| (b) unused prefetch removed (−12.4% bytes) | 2.055 | 850.8 | 0.302 | 4.20 | 12.99 |
| (c) SSD at 6.69 GB/s ceiling | 2.055 | 971.3 | 0.302 | 6.69 | 16.74 |
| (d1) tau=3.0, bytes/cycle +30% | 3.000 | 1262.7 | 0.302 | 4.20 | 12.82 |
| (d2) tau=3.0, bytes/cycle +60% | 3.000 | 1554.1 | 0.302 | 4.20 | 10.84 |
| (e) bytes/token for 24.4 tok/s @tau=2.055 | 2.055 | 347.5 | 0.302 | 4.20 | 24.4 → needs 169.1 MB/tok |

Reading: perfect replacement alone (a) reaches ~18.7 — short of 24.4, matching FACTS.md:36-38;
removing wasted prefetch (b) ~+11%; maxing SSD (c) ~+43%; raising tau only helps if bytes/cycle do
not rise faster (d). To hit 24.4 at today's tau needs ~169 MB/tok, i.e. ÷2.8 bytes/token.

## Sabotage result (AGENTS §3)

`--sabotage` multiplies `cfit` by 1.5. Saved to `sabotage.txt`. Result: in-sample max error
**76.53%**, worst LOO **76.53%**, status **FAIL** (reason: sabotage inflated cfit). Flags-on points
(e.g. t9_TOK 12.14→21.43) blow up while flags-off points are unchanged — confirms the page-cache
term is genuinely load-bearing and the PASS check can fail.

## Caveats (≤8 lines)

1. No direct "bytes served from OS page cache" counter in result.json (NOT FOUND); `f` uses the MEASURED
   `source_ready_hits/routed` proxy times fitted `cfit`. It is an independent hit counter (not derived from wall time), so not circular.
2. `g` and `o` are partly degenerate with `R` (only `(1-o)/R` is pinned, ≈0.21 ms/MB); R fixed at the MEASURED 4.2 GB/s, so o is reported but its absolute value is soft.
3. "actual tok/s" is the counter aggregate 1000·tau/W; published headline medians (12.19 etc.) sit 0.2–1.8% higher — model error vs headline is ≤~6% for the two worst sweep arms, a convention gap not a regime error.
4. The 6-arm sweep is a 15 GB-class series (only shared4950 is the shipped 10.7 GB config); the fit is calibrated mostly off-config (F4-a note 2).
5. What-ifs hold `f`, `g`, `o` fixed at BASE; a policy that changes reads/token would also change page-cache hit rate, so (a)/(b) are conservative single-variable estimates.
6. D30's filecache is high (~3.8 GB) but its rate is ~4 GB/s because the expert READ_CACHE fd path is absent from its binary; the +5 pp PLE row-cache hit does not change global read bytes (F4-c:14).
7. Numpy/scipy were used only for development cross-checks; the delivered script is pure stdlib and reproduces g=16.14, o=0.116, cfit=1.51.
