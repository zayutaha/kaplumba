# Implementation notes — splash-sampled-tgs

## Harness (2026-11-06)

- `bench/probe3.py` is `~/.kaplumba/scratch/bogus0/probe2.py` plus a sampled request. Extra JSON keys:
  `_SAMPLING` = nothink|think|greedy, `_SEED` (default 42), `_BIN` (default `~/.kaplumba/bin/splash-engine`,
  a clean build of wt-packed 943a1eb; `splash.metallib` must sit next to the binary).
- Run: `~/.kaplumba/scratch/bogus0/samp_run.sh <tag> '<extra json pairs>' 1024`.
- User report: chat CLI, nothink preset, 199-token paragraph → 7.7 tok/s; greedy prose bench → ~15 tok/s.
