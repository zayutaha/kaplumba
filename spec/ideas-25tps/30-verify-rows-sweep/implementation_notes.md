# Implementation notes

## Handover
- Engine: `~/.kaplumba/dev/wt-rc29/build/splash` (commit 2eed4b6, spec 29). Not rebuilt. Server: wt-rc29 `server/`.
- Driver: `~/.kaplumba/dev/rc30-harness/rc30_run.py <label> <port> <auto|all> [KEY=VAL...]`. It reuses
  `rc29-harness/splash_rc29.py` (ENGINE_ENV, PRESETS, LOG, lock) and only changes `--verify-rows` and extra env.
  It retries on lock exit 75 every 30 s (max 60 tries). Copies in `evidence/harness/`.
- Screen: `rc30-harness/screen.sh`; ABAB: `rc30-harness/abab.sh`. Port 18932. Each run ~2.2 min incl. load (load ~31 s).
- Summary: `python3 rc30-harness/summarize.py <label>...` (uses `rc29-harness/analysis/cmds.awk`).
- Lock: the model process uses `/usr/bin/lockf -k -t 0 /private/tmp/claude-501/kaplumba-disk.lock`. Only one ran at a time.
  No process was killed; no other model runs were touched.

## Findings
- `--verify-rows` choices in the server are only `auto` and `all` (`wt-rc29/server/serve_options.py`, the `--verify-rows` option).
  The binary accepts `fixed1/2/3` (`runtime/engine/NativeArguments.cpp:84-86`), but the server rejects them before loading.
  To measure fixed2/fixed3 one needs a direct binary run (no server) or a server option change. Not done: settings-only spec.
- Sampled cap (`SPLASH_VERIFY_SAMPLED_MAX_ROWS` 3-8) is non-binding: rows/cyc stays 2.18-2.32. The budget's own choice sets rows.
- `all` is 2.0x cycle time for +0.45 tau (cycle 237 ms vs 112 ms; tau 2.38 vs 1.93). tg/s 9.02 vs 14.63.
- The spec 29 tau projection (~2.6 at 3 drafts) overstated sampled acceptance: rows 8 measured tau 2.38.
- Run-to-run spread on the same prod config: 14.00-14.63 (n=4). A difference under ~0.5 tok/s is noise.
- Demand MB/cyc for fixed_high was lower than prod in 3/3 ABAB pairs (median about -6%), with tg/s +1.6%: a weak signal,
  not enough to change the default. A 5-pair ABAB would be the next step if the user wants it.
- Trace flags on for every run (same overhead for all arms, ~1% per spec 29).

## Dead ends
- fixed2 and fixed3 through the server: rejected at argument parsing (no model load, no GPU use).
- No instrumentation added (settings-only spec); fitted cost and intercept values are not logged.
