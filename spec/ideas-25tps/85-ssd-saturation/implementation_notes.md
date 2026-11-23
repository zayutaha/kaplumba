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
