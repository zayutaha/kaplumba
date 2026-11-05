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
