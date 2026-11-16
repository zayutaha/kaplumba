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

## T0 update (2026-11-16, after coordinator fix: iogpu.wired_limit_mb = 23000)
- Metal recommendedMaxWorkingSetSize back to 24117248000 (scratch Metal query). Blocker cleared; the earlier
  19069665280 reading was the reset of `iogpu.wired_limit_mb` to 0 after reboot (coordinator, notes 1610a198), not
  the VM. Lesson: check `sysctl -n iogpu.wired_limit_mb` before any load.
- Identity, build-ref, `evidence/t0/ident/build-ref.json`: short 6da908628e8e94c681eeb7d13b395863, chat4
  c351f25aec70024bfccf3b8a4b4fe762, mid f9ffc9b414f9eae148f9dff3ea6fa8a1, paste5k 47452f3071195907d4b76af5ab70ec7e.
  All four match the spec's reference md5s.
- Profile: `build-prof/` = e67ec88 + bench/op_trace.diff (`make BUILD=build-prof`, patch reverted in wt-58 after
  build; build-*/ is gitignored). One paste5k request, `SPLASH_GPU_OP_TIMES=1 SPLASH_GPU_OP_TRACE=...`. Trace:
  `evidence/t0/op-trace.txt` (13,001 lines). Run TTFT 13.6 s with the profiler on (not a timing result).
  GPU window 11,984 ms span, 11,969 ms busy (99.9%), idle 473 ms in 6,009 gaps; 349 ms of
  it in 72 gaps over 1 ms, 328 ms of it before `moe_expert_load`.
- Refreshed time table (window busy, ms; spec 52 T6n figure in brackets):
  - dense gguf_prefill, all formats: 2088 q80 + 1369 q6k + 588 q5k + 367 iq4xs + 331 q4k + 46 bf16 + 38 af4g64
    = 4,827 [4,830] (matches).
  - hc-down = q80 grid 13x5x1 (N=320, 65 threadgroups): 408 ms over 194 dispatches [spec: ~560 ms]. The
    other q80 shapes: 13x40 746, 13x160 307, 12x40 332, 13x160 q6k 354, 13x256 q6k 321.
  - MoE gate_up + down: m32l_gate_up_mixed 1961 + m32l_a 1373 + gate_up 1014 = 4,348 [4,340] (matches).
  - moe_expert_load 486 [470]; moe_gather_rows_list 107 [470]: R3's 0.47 s was mis-attributed; the gather is
    107 ms here (1149 dispatches, 93 us each). Expect T3 to save at most ~0.1 s.
  - attention (sparse kv2 g12 557 + qkv 24 + reduce 21 + gate 9 + store 3) = 614 [560].
  - gdn (scan 413 + gate 28 + prepare 38) = 479 [420].
  - indexer (score 342 + select 24 + project 2) = 368 [360].
  - router (gguf_float_bf16_f32 171 + route 49 + group 9) = 229 [170].
  - hyper_connection (combine 153 + norm_loaded 146 + mix 86 + low/stream/init 5) = 390 [360].
  - moe_combine 83, embed/ngram/draft misc ~20.
- Divergence from spec table: hc-down is 0.41 s not 0.56 s; the gather is 0.11 s not 0.47 s. R1's ceiling is
  therefore smaller than planned (~0.2-0.3 s if it reaches full-core speed, not 0.5 s).
- Lookahead: the server log prints `depth=1`, and that is the default. `lookaheadDepth()`
  (runtime/model/ExpertLookahead.hpp:63) returns 1 unless `SPLASH_LOOKAHEAD_DEPTH` is set. So spec 57 T4 "2-layer
  ahead" is an opt-in env setting, not the default, and the harness does not set it. Open question for the
  coordinator: is depth 2 wanted as default (it is a spec 57 claim; it changes SSD reads, memory and identity must
  be re-checked).
- Status of the rest: T1-T4 not started in this session. T1 risk: split-K changes fp32 reduction order, which
  can flip bf16 outputs, so the md5 gate may reject it even when correct. Its partials need scratch, and fp_peak may not rise.
