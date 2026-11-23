# Spec 85 — Implementation notes

## 2026-11-23 setup
- Deployed engine `~/.kaplumba/bin/stack/splash` sha1 `f6f2c240f1da…` == `wt-77-draft/build-wt77/splash`
  (branch `agent/84-max-exact` @ `9315894`). `wt-stack` (`build-wt-59-t4i`) is NOT the deployed engine
  any more; splash-chat still runs the Python server from `wt-stack` (`ROOT`).
- splash-chat gained `--guesses N` (1-8) the same day: sets `SPLASH_VERIFY_SAMPLED_MAX_ROWS=N`, and for
  N ≤ 3 `SPLASH_VERIFY_ROWS=fixedN` via env (the Python server's `--verify-rows` only accepts auto|all;
  the native child inherits env, `runtime/engine/NativeArguments.cpp:123`). Backup:
  `~/.kaplumba/bin/splash-chat.bak-pre-guesses`.
- Bench: `69-ten-gb-no-loss/bench/run69.py OUTDIR REPS --bin PATH --expert-memory 4950M --scen tg4 NAME:K=V`
  under `bench_common/gpujob.py`; guard `72-sixteen-live-tests/assert_config.sh <server.log>`;
  identity `75-integrate-p10-p29/test_integration.py`.

## 2026-11-23 T0
- Worktree `~/.kaplumba/dev/wt-85-ssd`, branch `agent/85-ssd` @ `9315894`; `make BUILD=build-wt85 -j10` 33 s, EXIT 0.
- MEASURED: `build-wt85/splash` sha1 `f6f2c240f1da22e6…` == deployed `~/.kaplumba/bin/stack/splash` (bit-identical).
- MEASURED mismatch: deployed `~/.kaplumba/bin/stack/splash.metallib` is 111,948,595 B (20 Nov 14:02), but
  `build-wt77` and `build-wt85` metallibs are 100,196,237 B (identical to each other). The 05:01 install copied
  the binary only. splash-chat therefore runs wt77 host code + an older kernel library. T1 must baseline
  BOTH the deployed dir and build-wt85 (trace off) and report whether tok/s or tokens differ.

## 2026-11-23 T2a/T2b (agy, reports in ~/.kaplumba/dev/wt-85-ssd/out/t2{a,b}/report.md)
- MEASURED baseline today ≈ 11.3 tok/s tg4 median (not spec 84's 12.11): same binary, day-to-day box noise.
- Metallib mismatch is harmless: deployed dir 11.66/11.04/11.31 vs build-wt85 11.21/11.34/11.20 (ABAB 3).
- Peak footprint 11.49–11.61 GB during turns (steady 10.69–10.70) in both arms — pre-existing, not a regression.
- T2a `SPLASH_L0_SPEC_OFF=1`: +0.04 tok/s (KILL). T2b `SPLASH_KMAJOR_EMIT=1`: −0.04 (KILL). Both stay default-off.

## 2026-11-23 T2c (agy, `wt-85-ssd/out/t2c/report.md`)
- MEASURED (slot trace, 60 cycles): wall 248 ms/cycle, SSD busy 200 ms (80.8%), idle 47.6 ms = seam 11.7 +
  in-block 35.9 (≤1.8 ms per block); GPU/host compute 5.65 ms, overlap with reads 0.74 ms. Spec 73's 33 ms GPU
  term is wrong for decode. 1456 MB/cycle read incl. 390 MB speculative (26.8%).
- `SPLASH_INBLOCK_FILL=1`: 11.30 vs 11.35 tok/s (KILL), identity PASS, sabotage md5 mismatch caught.
- Spec 85 status: every SSD-side lever measured ≈ 0 (T2a/b/c) or killed at design (T2d). Remaining gap to 18
  tok/s needs τ (drafter) — a user decision (spec 80 paused). Spec 85 code stays default-off in wt-85-ssd.

## 2026-11-23 T3r (Haiku, `research/t3r-bytes.md`)
- Lossless recode of expert bytes: zstd -1 ratio 0.9906 (MEASURED, 33 MB sample), entropy bound 0.995; zstd decode 4.8 GB/s/core. Net ≈ +0.1 tok/s at best — NO-GO. Agrees with spec 64 x1 (1.009x); spec 47 3.9% not reproduced.
