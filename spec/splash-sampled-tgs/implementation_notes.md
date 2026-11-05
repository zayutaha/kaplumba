# Implementation notes — splash-sampled-tgs

## Harness (2026-11-06)

- `bench/probe3.py` is `~/.kaplumba/scratch/bogus0/probe2.py` plus a sampled request. Extra JSON keys:
  `_SAMPLING` = nothink|think|greedy, `_SEED` (default 42), `_BIN` (default `~/.kaplumba/bin/splash-engine`,
  a clean build of wt-packed 943a1eb; `splash.metallib` must sit next to the binary).
- Run: `~/.kaplumba/scratch/bogus0/samp_run.sh <tag> '<extra json pairs>' 1024`.
- User report: chat CLI, nothink preset, 199-token paragraph → 7.7 tok/s; greedy prose bench → ~15 tok/s.

## Gotcha: `~/.kaplumba/bin` needs `host-step.metallib` (2026-11-06)

The snapshot engine at `~/.kaplumba/bin/splash-engine` loads `splash.metallib` **and** `host-step.metallib`
from its own directory. The first CLI setup copied only `splash.metallib`. The engine then logs
"Metal host steps run without keeping the GPU awake (unable to read metallib …host-step.metallib…)" and runs
without the awake GPU spin. **The user's 7.7 tok/s chat measurement ran in that degraded state.** It was
fixed at 04:12 by copying `~/.kaplumba/dev/wt-chat/build/host-step.metallib`. The first sampled baseline
(sN_1) was aborted for the same reason.

## Sampled verify path (code read, Haiku)

The full report is at `~/.kaplumba/scratch/research/sampled-verify.md`. Key point: a sampled batch disables
adaptive verify rows, so all 8 rows are verified. fixedN still caps them. The draft's q ignores top_k, top_p,
min_p and penalties.

## T1.3a — sampled verify rows A/B (2026-11-06, 04:13–04:40)

Engine: `~/.kaplumba/bin/splash-engine` (wt-chat 943a1eb, with all three engine files present). 16 GB config,
LRFU, packed experts. Nothink preset, seed 42, PROSE prompt, 1,024 tokens, interleaved A 3 2 A 3 2.

| arm | tg/s | MB/tok | drafted | accepted | tok/cycle | hit | hash |
|---|---|---|---|---|---|---|---|
| auto (sampled → all 8 rows) | 8.91, 8.52 | 480, 482 | 3095 | 581 | 2.3 | .798 | 20acacdb7097 ×2 |
| fixed3 | 12.48, 13.01 | 299, 297 | 1052 | 497 | 1.9 | .807 | c555ae6358e9 ×2 |
| fixed2 | **13.44, 13.36** | 281, 281 | 613 | 410 | 1.7 | .797 | 1e2e744df6f4 ×2 |

- Seeded sampled output is deterministic per config: identical hashes across interleaved repeats.
- Verifying all 8 rows costs +70% expert bytes per token for +0.4–0.6 tok/cycle. That is a net loss on an
  SSD-bound box. fixed2 wins: +53% over auto.
- Exactness: verifying a prefix of the draft block is standard speculative sampling, so the output
  distribution is unchanged.
- `splash-chat` was switched to `--verify-rows fixed2`.

## T1.4b — draft q matches sampler (fb369fe, SPLASH_DRAFT_MATCH_SAMPLER=1) A/B (2026-11-06)

Binary `~/.kaplumba/bin/cand/` (fb369fe = f68d28a growth retry + draft filter). Nothink preset, seed 42, 1,024 tokens, ×2 interleaved.

| arm | tg/s | tok/cycle | drafted/accepted | MB/tok | hash |
|---|---|---|---|---|---|
| fixed2, flag off | 13.54, 13.37 | 1.7 | 613/410 | 281 | 1e2e744df6f4 (= old binary s2 → flag-off identical) |
| fixed2 + match | 13.44, 13.76 | 1.7 | 619/404 | 278 | 96b1babdabe7 ×2 |
| fixed3 + match | **13.62, 13.72** | 2.1 | 974/536 | 289 | de4aa4b81b87 ×2 |
| fixed1 (target only) | 11.10 | 1.0 | 0 | 296 | 5d38d53b78af |

Matching lifts fixed3 acceptance (497/1052 → 536/974; 1.9 → 2.1 tok/cycle). At fixed2 it makes no difference.

## Sampled cycle breakdown (Haiku; evidence/sampled-cycle-breakdown.md)

fixed2: 125 ms/cycle, GPU compute ~6.8 ms, host-wait window ~79 ms, ~39 ms unattributed (spin past host-step
windows, ~0.8 ms × 48 steps). SSD 3.76 GB/s (82% of 4.6). Per cycle: demand 198 MB, ahead 272 MB, of which 146 MB
unused (31% of all bytes). 28% of misses are correct-but-late predictions. Perfect-overlap ceiling 16.4 tok/s at 281 MB/tok.

## T1.4c — adaptive verify rows for sampled batches (42aefd4) and growth retry live (2026-11-06)

Binary `~/.kaplumba/bin/cand2/` (42aefd4). All arms use SPLASH_DRAFT_MATCH_SAMPLER=1. Nothink, seed 42, 1,024 tokens.

| arm | tg/s | tok/cycle | drafted/accepted | MB/tok | hash |
|---|---|---|---|---|---|
| fixed3 | 13.12, 13.77 | 2.1 | 974/536 | 287–289 | de4aa4b81b87 ×2 |
| auto + SPLASH_VERIFY_ADAPTIVE_SAMPLED=1 | **14.24, 14.90** | 2.0–2.1 | 614/452, 635/463 | 262, 251 | differs per run (timing-fitted rows) |
| fixed3 + grow 10.6e9 | engine failure | | | | |
| adaptive + grow 10.6e9 | engine failure | | | | |

- The adaptive row count depends on measured cycle cost, so seeded hashes vary between runs. Each row choice
  verifies a prefix of the draft block, so the output distribution is unchanged.
- Growth retry (f68d28a) works: refused at prompt completion, admitted at decode step 16. Then the reallocation
  of the new arena (after release) and the fallback restore were both refused with HostPressure, and the engine
  stopped with "unable to restore the expert arena: host memory reserve protected". **Fatal bug.** Fix is in
  progress (Sonnet): the reallocation and restore are admitted as in-service memory after the net-growth policy check.
- `splash-chat` now uses `~/.kaplumba/bin/best/` (42aefd4), MATCH_SAMPLER=1, ADAPTIVE_SAMPLED=1, `--verify-rows auto`.

## Adaptive replicates + prefetch-limit sweep (cand2 42aefd4, match + adaptive)

| arm | tg/s | MB/tok | hit |
|---|---|---|---|
| prefetch limit 10 (default) | 14.77, 14.65 (plus earlier 14.24, 14.90 → 4-run median 14.71, range 14.24–14.90) | 249, 250 | .81 |
| limit 6 | 14.57, 14.37 | 251, 262 | .80 |
| limit 3 | 14.58, 14.78 | 240, 232 | .81 |

Lowering the prefetch limit saves bytes but loses timeliness, for a net change within noise. Keep 10.

## T1.5 — decode arena growth live, with crash fix 52ef145 (cand3)

Match + adaptive. Growth: SPLASH_EXPERT_DECODE_BYTES=10600000000, SPLASH_HOST_SPARE_RESERVE_BYTES=256M.

| arm | tg/s | hit | MB/tok | arena / slots | peak / decode current |
|---|---|---|---|---|---|
| control | 15.20, 14.93 | .813, .815 | 246, 248 | 9.375e9 / 4,464 | 16.996e9 / 15.0e9 |
| grow | 15.59, 14.64 | .828, .803 | 228, 252 | 10,281,467,904 / 4,896 (102/block) | 16,995,942,400 / 15,914,188,800 |

- Growth is refused at prompt completion, retried and admitted at decode step 16, and reallocated with in-service
  admission. No crash. Peak is unchanged.
- Net effect is noise-level, because the rebuild discards every resident expert (cold refill at step 16).
  Next: non-destructive growth (Sonnet).
- Adaptive control median over 6 runs (cand2 + cand3): 14.24, 14.65, 14.77, 14.90, 14.93, 15.20 → **14.84**.

## MoEShift comparison (evidence/moeshift-vs-splash.md)

On the same box, MoEShift reports Flash Next IQ3_XXS at 10.44 tok/s: no speculation, 3.3 GB expert cache, q8 KV.
Splash sampled is at ~14.8. None of its remaining ideas is large.
