# Spec 30 evidence: verify-rows sweep

Model: Qwen3.8-Flash-Next IQ3_S (MoE target), binary `~/.kaplumba/dev/wt-rc29/build/splash`,
production env from `rc29-harness/splash_rc29.ENGINE_ENV` (includes `SPLASH_VERIFY_ADAPTIVE_SAMPLED=1`).
Prompt: printing-press essay, 1200 max tokens, nothink sampling preset (T0.7 top_p 0.8 top_k 20 presence 1.5).
Traces on for every run (`SPLASH_TAIL_TRACE/BLOCK_TRACE/READ_TRACE=1`, ~1% cost, same for all arms).
Driver: `harness/rc30_run.py` (outside repo copy in `harness/`). Metrics: `harness/summarize.py`.
Per-run lines: `summary-per-run.txt`. Raw server logs and client streams are in `~/.kaplumba/dev/rc30-harness/runs/` (not committed; 15 MB each).

Metric definitions
- tg/s: client, completion tokens / send-to-last-chunk wall (same as spec 29).
- tau: mean tokens committed per decode cycle (CYC `committed=`, first decode cycle excluded). Equals 1 + accepted drafts.
- rows/cyc: mean CYC `verify_rows=` (target rows verified per cycle).
- cycle ms: median and mean of consecutive `finalize_end` stamp differences.
- demand MB/cyc: mean RD `demand_bytes` per decode cycle (SSD read demand, not footprint).

## T1: screen (one run per arm, sequential)

| arm | setting | client tg/s | tau | rows/cyc | cycle ms (median) | demand MB/cyc |
|---|---|---|---|---|---|---|
| s0 prod | `--verify-rows auto` | **14.63** | 1.93 | 2.28 | 112.4 | 179.8 |
| s1 cap3 | auto + `SPLASH_VERIFY_SAMPLED_MAX_ROWS=3` | 14.05 | 1.84 | 2.18 | 115.4 | 171.3 |
| s2 cap5 | auto + cap 5 | 14.31 | 1.88 | 2.26 | 110.9 | 174.6 |
| s3 cap6 | auto + cap 6 | 14.26 | 1.90 | 2.32 | 114.1 | 183.1 |
| s4 cap8 | auto + cap 8 | 14.10 | 1.88 | 2.28 | 110.5 | 187.6 |
| s5 all | `--verify-rows all` | 9.02 | 2.38 | 7.97 | 237.3 | 616.4 |
| s6 fixed2 | `--verify-rows fixed2` | not run | | | | |
| s7 fixed3 | `--verify-rows fixed3` | not run | | | | |
| s8 fixed_high | auto + `SPLASH_VERIFY_PRIOR=fixed_high` | 14.36 | 1.88 | 2.20 | 110.8 | 172.7 |

fixed2 and fixed3 are rejected by the server before any model load:
`server.py: error: argument --verify-rows: invalid choice: 'fixed2' (choose from auto, all)`.
The server's option (`server/serve_options.py`, `choices=("auto", "all")`) hides the binary's
`fixed1/2/3` (`runtime/engine/NativeArguments.cpp:84-86`). They are reachable only by running the
binary without the server. Not done: out of scope (settings-only spec, no server edits).
SPLASH_VERIFY_PRIOR `dflash` and `wide` were not run (only `fixed_high` was asked for in the spec's arm list).

Note: cap 3, 5, 6, 8 barely change the mean rows per cycle (2.18-2.32). The cap binds only on
the rare lanes where the budget wants more rows than the cap, so the budget's own choice sets the rows.

## T2: ABAB of the best non-production arm against production

Best non-production screen arm by tg/s was s8 fixed_high (s2 cap5 was next at 14.31). Three ABAB pairs:

| pair | prod tg/s | fixed_high tg/s |
|---|---|---|
| 1 | 14.00 | 14.42 |
| 2 | 14.19 | 14.54 |
| 3 | 14.40 | 14.00 |
| **median** | **14.19** (spread 14.00-14.40) | **14.42** (spread 14.00-14.54) |

Median difference: +1.6% for fixed_high. The spreads overlap, so this is noise, not a win.

Demand MB/cycle (SSD read demand, not memory footprint) was lower with fixed_high in all three pairs:
prod 177.2 / 179.1 / 192.3 vs fixed_high 168.9 / 176.9 / 171.6 (median about -6%).
Tau and rows/cyc did not move (prod 1.85-1.98, fixed_high 1.84-1.93; rows 2.16-2.31 vs 2.19-2.21).

## T3: why auto picks about 2.2 rows per cycle

Code path: `runtime/model/Runtime.cpp:2634-2670` and the Metal kernel `draft_verify_rows`
(`runtime/metal/kernels/decode/sampling.metal:1532-1610`).

1. Each proposal position i has a survival S_i = product of sigmoid(slope * logit(confidence_j) + intercept_j) over j <= i.
   The sampled model (SPLASH_VERIFY_ADAPTIVE_SAMPLED=1, which production sets) starts from
   `kSampledPrior = {slope 0.7, intercepts 0, -2, -3, -3.5, ...}` (`runtime/model/VerifyBudget.hpp`), so the second
   and later proposals start with a low acceptance, and it is refit online every 64 sampled cycles.
2. The kernel picks the row count that maximizes `(lanes + sum of the top survivals) / cost[total rows]`. Each extra row
   is taken only while its survival is worth more than the average cost-per-token so far.
3. The cost curve comes from `VerifyBudget::costs`: a seed for one lane of 0.60 / 0.69 / 0.85 / 1.00 at 1 / 2 / 4 / 8 rows
   per lane (`kSeed`), replaced by a line fit to measured cycles once they arrive. The fit is a per-row slope on top
   of a fixed cost, so each row is cheap at the bottom and dear at the top.
4. Result: mean verified rows of about 2.2 per cycle, so about 1.2 draft proposals are verified. Mean tau is 1.85-1.98.

Spec 29 estimated that three drafts would give tau about 2.6. The forced full-row run (`all`) measured tau 2.38 at
cycle 237 ms, twice the production cycle. Greedy-based acceptance overstates what sampled acceptance gives.
The fitted intercepts and costs are not logged (no instrumentation in a settings-only spec), so the explanation above
uses the seed and prior values; the measured rows/cyc match it.

## Verdict

Measured tg/s ordering (screen, single runs): prod 14.63 > fixed_high 14.36 > cap5 14.31 > cap6 14.26 > cap8 14.10
> cap3 14.05 >> all 9.02. Every auto arm sits within the 14.0-14.6 band that the ABAB pairs show as noise.
More verify rows cost more time than they gain in tau (`all`: about 2x cycle time for +0.45 tau, net -38% tg/s).
