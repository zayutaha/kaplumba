# Prefetch-limit A/B on cand16 (SPLASH_EXPERT_PREFETCH_LIMIT / READ_AHEAD)

Binary: `~/.kaplumba/bin/cand16/splash-engine`
Shared config (all runs): `SPLASH_DRAFT_MATCH_SAMPLER=1`, `SPLASH_VERIFY_SEQUENTIAL_SAMPLED=1`, `SPLASH_KEEP_LANE=1`, `SPLASH_IDLE_REPLAY=1`
Harness: `~/.kaplumba/scratch/bogus0/samp_run.sh` -> `probe3.py` (disk lock taken by the harness only). Sampling preset `nothink` (temp 0.7, top_p 0.8, top_k 20, presence 1.5), seed 42, 1024 output tokens, 127-token prompt.

## Arms and how they were applied

| arm | env actually set | `status-before.json` `read_ahead_policy` |
|---|---|---|
| P10 | `SPLASH_EXPERT_READ_AHEAD=baseline`, `SPLASH_EXPERT_PREFETCH_LIMIT=10` (harness BASE) | `mode=baseline, max_speculative_groups=null` |
| P6 | `SPLASH_EXPERT_READ_AHEAD=bounded:6`, `SPLASH_EXPERT_PREFETCH_LIMIT=6` | `mode=bounded, max_speculative_groups=6` |
| P4 | `SPLASH_EXPERT_READ_AHEAD=bounded:4`, `SPLASH_EXPERT_PREFETCH_LIMIT=4` | `mode=bounded, max_speculative_groups=4` |
| OFF | `SPLASH_EXPERT_READ_AHEAD=off` | `mode=off, max_speculative_groups=null` |

Override mechanics: `probe3.py` does `json.loads` on the argument, so a later duplicate key wins; the arm pairs are appended after the harness BASE and take effect (verified via the policy fields above).

**Finding that changed the design.** The engine only applies `SPLASH_EXPERT_PREFETCH_LIMIT` under a `bounded:N` policy. Under `baseline` the limit is parsed but `max_speculative_groups` stays null. A literal P10/P6/P4 sweep with READ_AHEAD=baseline would therefore have produced three identical arms. P6 and P4 were run as `bounded:N` so the limit is real. P10 was kept as the shipping `baseline` setting, as specified, so P10 is **not** a `bounded:10` arm. P10 vs P6/P4 therefore compares "baseline" against "bounded with limit N", not a pure limit sweep.

## Step 1: exactness (fixed2 verify rows, seed 42)

| run | output hash (sha256[:12] of streamed text) |
|---|---|
| pf-ex-P10 (baseline, LIMIT=10) | 96b1babdabe7 |
| pf-ex-OFF (off) | 96b1babdabe7 |

Identical. Prefetch did not change tokens in this pair. Only one pair was run, as specified; P6/P4 were not checked for exactness under fixed2.

## Step 2: speed, interleaved P10 P6 P4 OFF x3

Contamination: a run was flagged when `pgrep -x make` or `pgrep -x clang` was non-empty before or after it. Flagged runs were repeated (up to 3 attempts). Flagged, excluded results: `sp-P10-1` (make+clang pre), `sp-P6-1` (make post), `sp-P6-1-retry2` (make pre and post), `sp-P6-2` (make post), `sp-P6-2-retry2` (make pre and post). Results used are listed in the table.

| arm | runs used | tok/s median | min | max | tok/cycle (median) | decode ms per demand batch (median) | spec useful B/out-token | spec unused B/out-token |
|---|---|---|---|---|---|---|---|---|
| P10 (baseline) | 3: retry2, 2, 3 | **14.26** | 14.18 | 14.39 | 2.10 | 1.556 | 69.3 M | 76.7 M |
| P6 (bounded:6) | 3: retry3, 2-retry3, 3 | **14.30** | 14.19 | 14.52 | 2.20 | 1.586 | 68.0 M | 75.0 M |
| P4 (bounded:4) | 3: 1, 2, 3 | **14.52** | 14.40 | 14.74 | 2.20 | 1.591 | 64.4 M | 68.7 M |
| OFF | 3: 1, 2, 3 | **12.81** | 12.74 | 13.16 | 2.20 | 1.769 | 0 | 0 |

Per-run detail is in the analysis output and reproduces from `/tmp/kp-prefetch-ab/analyze.py` over `~/.kaplumba/scratch/bogus0/sp-*` and `driver.log`.

Definitions:
- tok/s = delta `decode_output_tokens` / delta `decode_wall_ms` (as `samp_run.sh` computes it).
- tok/cycle from the server `Done` line.
- decode ms per demand batch = delta `streamed_experts.decode.reader_timing.elapsed_ns` / delta `batches`.
- spec useful / unused bytes = delta `read_ahead_timing.speculative.{useful,unused}_bytes` / output tokens.

Speed-run output hashes are **not** an exactness signal. Even within one arm they differ (for example P10: edfc6c9e2077, 2a1d3bef281d, d24aa14c43e1). Speed runs used default verify rows (`auto`), not `fixed2`, and sampling is not bit-stable across runs. Exactness rests on the step 1 pair only.

## Verdict

- OFF is clearly slowest: about 10 to 11% below every prefetch arm (12.81 vs 14.26 to 14.52 medians, ranges do not overlap).
- P4 has the highest median (14.52, +1.8% over P10). Its range (14.40 to 14.74) does not overlap P10's (14.18 to 14.39), but n=3 and the gap is small, so treat it as a lean, not a result.
- P6 and P10 are indistinguishable (14.30 vs 14.26, overlapping ranges).
- Fastest arm: **P4 (bounded:4)**, marginally. Tighter speculative budgets moved wasted bytes down (unused 76.7 M to 68.7 M per output token) without losing throughput.
- Memory: no peak-memory measurement was taken in this A/B. Per the memory-must-decrease rule, P4 should be checked with `/usr/bin/time -l` before it is adopted.

## Caveats

- n=3 per arm. Spreads are small (under 4%), but the box has shown 3.7 to 6.4 tok/s drift across identical binaries, so this is a narrow read on one afternoon.
- P10 is the baseline policy, not `bounded:10`. A `bounded:10` arm was not run.
- The harness queue was shared with other testers; several runs were delayed by lock waits, not by my code.
