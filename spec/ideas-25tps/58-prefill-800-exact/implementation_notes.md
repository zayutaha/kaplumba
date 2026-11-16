# Implementation notes — spec/ideas-25tps/58

## Coordinator facts (2026-11-16)
- Read first: spec 50 notes ("Floor analysis", M64/KS64 negative, 7.7 TFLOPS practical peak), spec 52 notes (T0/T6
  profiles, harness, op_trace.diff), spec 57 notes (correction: baseline 12.55 s, T4 13.85 s single run).
- Engine repo: `~/.kaplumba/dev/wt-gpufloor` branch agent/gpufloor head e67ec88 (spec 57 T4). Build:
  `make -j8 build/splash build/splash.metallib` (~25 s warm; grep `error:`).
- Exact GPU-only floor for paste5k ≈ 9.9 s (≈485 tok/s). 800 tok/s = 5.99 s for 4,788 tokens; needs extra
  compute (ANE, T5) on top of a GPU at its floor.
- Harness port 19058 (spec 52 = 19052, spec 49/51 = 19049). modellock serializes model processes.

## T0 (2026-11-16, Haiku agent) — BLOCKED at identity gate, no product change
- Worktree: `~/.kaplumba/dev/wt-58`, branch `agent/prefill-58` at e67ec88 (no commits; engine tree clean).
  Build: `make -j8 build/splash build/splash.metallib` in wt-58 = 27.9 s, no errors. `build-ref/` = splash,
  splash.metallib, host-step.metallib and their `.config` files, copied from that build (build-*/ is gitignored).
- Identity run on build-ref (`bench/ident.py evidence/t0/ident build-ref`) did NOT load the model:
  `error: runtime bootstrap failed [resource_assembly/memory_planning]: the floors of the memory plan require
  18263645192 bytes but the Metal memory budget is 17995923456 bytes`. Engine exited in <1 s; no model process left.
  Log: `evidence/t0/ident-build-ref-server.log`.
- Root cause: the engine's hard budget is `recommendedMaxWorkingSetSize - max(1 GiB, 2%)`. That value is now
  19069665280 B (was 24117248000 B in every earlier evidence file, 207 files across specs 24-57). Metal query
  reproduced 3 times (`evidence/t0/recommended-working-set.txt`). Floors at `--max-context 16384` need
  18.26 GB, so the plan does not fit. Harness flags were not changed.
- Probable cause, unverified: the Virtualization.framework VM XPC (pid 9409, started 6:16 PM) on this box; the
  drop is 4.70 GiB. Stopping it would test that; the agent did not touch it.
- Not run: op-trace profile (needs a model load), ABAB, sabotage. Nothing was judged, so no accept/reject.
- Options for the user: (a) free the 4.7 GiB (stop the VM or other large process) and re-run T0; or (b) approve a
  harness-wide `--max-context` change (16384 → lower, paste8k must still fit) used by both arms, which would be a
  spec amendment because it changes the measured configuration. The agent has not chosen (b).
- Model lock and harness were used exactly as written (ident.py via modellock). Only one model process was started
  and it exited at load.

## Coordinator: T0 blocker root cause (2026-11-16 22:25)
- NOT the VM. `recommendedMaxWorkingSetSize` = 24117248000 B in old evidence = exactly `iogpu.wired_limit_mb=23000`
  (23000 MiB; see spec/4bpw-hardware-decode-feasibility notes:360,416). `sysctl iogpu.wired_limit_mb` is now 0 (reset;
  box up since 15:19), so Metal falls back to the default 19.07 GB. Fix: `sudo sysctl iogpu.wired_limit_mb=23000`
  (needs the user's password; not persistent across reboot). Docker VM (pid 9409, 2 GB guest, 780 MB RSS) left alone.
