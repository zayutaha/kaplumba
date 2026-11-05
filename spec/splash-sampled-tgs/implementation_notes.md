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
