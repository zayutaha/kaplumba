# T2: warmup and launch remainder breakdown

All model/server runs used `build-62/splash`, the launcher’s `ENGINE_ENV` and `start_server()` from `~/.kaplumba/bin/splash-chat`, the same sky-color prompt, and its deterministic `greedy` preset (`temperature=0`). Warm ABAB order was OFF, ON, OFF, ON, OFF, ON. `SPLASH_LOAD_TRACE=1` was enabled. The candidate flag was `SPLASH_SKIP_COMPOSITE_WARMUP=1`; absent by default.

## Warmup sub-steps

Times are outer bootstrap wall time from the new trace phases (milliseconds). OFF is the three-run median; ON is the candidate’s three-run median. The composite internals ran only with the flag OFF. `policy_pipeline_prepare` occurs immediately before Bootstrap warmups, so it is listed separately from the 8.9 s warmup aggregate.

| Sub-step and source | Measured time | Purpose and dependency |
|---|---:|---|
| Policy pipeline prep — [Runtime.cpp:888](/Users/zayaantaha/.kaplumba/dev/wt-62/runtime/model/Runtime.cpp:888) | OFF 3.595 ms; ON 4.948 ms | Builds sampled/greedy initial, draft-thinking, and verify policy pipelines. First decode depends on these kernels; deferring would put compilation before the first visible token. Not part of `warmups`. |
| Maximum prefill — [Bootstrap.mm:207](/Users/zayaantaha/.kaplumba/dev/wt-62/runtime/engine/Bootstrap.mm:207), [Runtime.cpp:4311](/Users/zayaantaha/.kaplumba/dev/wt-62/runtime/model/Runtime.cpp:4311) | OFF 6,500.468 ms (6,422.345–6,545.793); ON 6,471.438 ms (6,417.680–6,498.397) | Real 2,048-row target+draft KV prefill. Warms the production prefill path and supplies observed prefill/memory high-water data to the memory audit. First-prefill speed and memory audit depend on it; skipping is not a viable candidate here. |
| Decode B1 — [Bootstrap.mm:225](/Users/zayaantaha/.kaplumba/dev/wt-62/runtime/engine/Bootstrap.mm:225), [Runtime.cpp:4361](/Users/zayaantaha/.kaplumba/dev/wt-62/runtime/model/Runtime.cpp:4361), lane order [RuntimeArenas.hpp:50](/Users/zayaantaha/.kaplumba/dev/wt-62/runtime/model/RuntimeArenas.hpp:50) | OFF 706.498 ms (690.980–732.051); ON 728.048 ms (726.260–731.784) | One-token synthetic prefill then real target-only/speculative decode and commit. First visible token depends on decode/verify kernels. B2–B4 did not run: this launcher config admits one decode lane. |
| Composite prefix prefill — [Runtime.cpp:4481–4512](/Users/zayaantaha/.kaplumba/dev/wt-62/runtime/model/Runtime.cpp:4481) | OFF median 1,380.067 ms (1,357.155–1,412.071) | Builds a 64-token, two-page cached prefix. Exercises the restore fixture; not needed for an ordinary first prompt, whose prefill is covered by maximum prefill. |
| Snapshot and lane restore — [Runtime.cpp:4513–4530](/Users/zayaantaha/.kaplumba/dev/wt-62/runtime/model/Runtime.cpp:4513) | OFF median 21.264 ms (16.274–21.410) | Snapshots prefix state, restores it (moving lanes when available), then checks restored lengths/draft window. Validates exactness of the state-restore path; only requests using cached state depend on this path. |
| Composite suffix prefill — [Runtime.cpp:4535–4548](/Users/zayaantaha/.kaplumba/dev/wt-62/runtime/model/Runtime.cpp:4535) | OFF median 211.189 ms (183.025–214.016) | Continues the restored prefix with an 8-row prefill. No first-prompt dependency. |
| Composite decode continuation — [Runtime.cpp:4549–4560](/Users/zayaantaha/.kaplumba/dev/wt-62/runtime/model/Runtime.cpp:4549) | OFF median 109.826 ms (101.522–115.361) | Runs a real decode after restore and validates committed KV length. Restore-continuation validation only; B1 already warms the first-token decode path. |
| Composite state-restore warmup total — [Bootstrap.mm:237](/Users/zayaantaha/.kaplumba/dev/wt-62/runtime/engine/Bootstrap.mm:237), [Runtime.cpp:4481](/Users/zayaantaha/.kaplumba/dev/wt-62/runtime/model/Runtime.cpp:4481) | OFF median 1,705.210 ms (1,680.985–1,757.295); ON skipped | Optional restore/continuation scenario. No dependency from a normal first answer. This is the sole warmup sub-step measured as skippable. |
| Warmups aggregate — [Bootstrap.mm:168](/Users/zayaantaha/.kaplumba/dev/wt-62/runtime/engine/Bootstrap.mm:168) | OFF median 8,904.626 ms (8,769.530–8,943.035); ON 7,160.103 ms (7,098.096–7,187.554) | OFF is close to T1’s 8,855.8 ms. The aggregate subtracts separately counted Metal pipeline compilation. |

`warmupKvPages` is the 2,048-row startup runway ([Model.hpp:594–598](/Users/zayaantaha/.kaplumba/dev/wt-62/runtime/model/Model.hpp:594), allocated at [RuntimeResources.mm:1159](/Users/zayaantaha/.kaplumba/dev/wt-62/runtime/engine/RuntimeResources.mm:1159)); it is a resource prerequisite rather than a separately timed operation. `WarmupLaneResult` ([Model.hpp:720–740](/Users/zayaantaha/.kaplumba/dev/wt-62/runtime/model/Model.hpp:720)) captures step output, pending token, and committed count for checks; its time is inside the enclosing prefill/decode phase. The per-step phases and composite internal phases are emitted through the existing `SPLASH_LOAD_TRACE=1` mechanism. `server.server` now also emits `python_server_entry` at module entry when tracing is enabled.

## ABAB x3 and exactness

Launch-to-first-token includes loading, readiness wait, request prefill, and first streamed data. Spread is max minus min. Each result row links its runner log; server trace and MD5 are in matching evidence files.

| Order | Flag | Launch → first token (ms) | First-answer MD5 | Evidence |
|---:|---|---:|---|---|
| A1 | OFF | 20,949.607 | `3d132a817bfaa48eb0e58087ca070120` | [gpujob](evidence/t2/off-1.gpujob.log), [md5](evidence/t2/off-1.md5), [server trace](evidence/t2/off-1.server.log) |
| B1 | ON | 15,930.548 | `3d132a817bfaa48eb0e58087ca070120` | [gpujob](evidence/t2/on-1.gpujob.log), [md5](evidence/t2/on-1.md5), [server trace](evidence/t2/on-1.server.log) |
| A2 | OFF | 18,954.268 | `3d132a817bfaa48eb0e58087ca070120` | [gpujob](evidence/t2/off-2.gpujob.log), [md5](evidence/t2/off-2.md5), [server trace](evidence/t2/off-2.server.log) |
| B2 | ON | 15,962.198 | `3d132a817bfaa48eb0e58087ca070120` | [gpujob](evidence/t2/on-2.gpujob.log), [md5](evidence/t2/on-2.md5), [server trace](evidence/t2/on-2.server.log) |
| A3 | OFF | 18,952.680 | `3d132a817bfaa48eb0e58087ca070120` | [gpujob](evidence/t2/off-3.gpujob.log), [md5](evidence/t2/off-3.md5), [server trace](evidence/t2/off-3.server.log) |
| B3 | ON | 16,030.799 | `3d132a817bfaa48eb0e58087ca070120` | [gpujob](evidence/t2/on-3.gpujob.log), [md5](evidence/t2/on-3.md5), [server trace](evidence/t2/on-3.server.log) |
| **Median / spread** | **OFF** | **18,954.268 / 1,996.927** | same across all three | above |
| **Median / spread** | **ON** | **15,962.198 / 100.250** | same across all three | above |

Measured median difference (OFF minus ON) is **2,992.070 ms**. Pairwise differences are 5,019.059, 2,992.070, and 2,921.881 ms. The unusually slow first OFF run makes the median reduction larger than the isolated composite warmup’s ~1.7 s; treat the full TTFT difference as measured for this ABAB sequence, with material OFF run variance. All six full answers had 243 characters and the same MD5. No cold comparison was attempted.

## Direct launcher / process remainder timing

Measured in the `execbreakdown` run using the launcher’s own `start_server()` and `ENGINE_ENV`; harness timer starts before importing the launcher module. Popen and entry boundaries are measured directly. Python import/setup durations come from the server trace. The readiness loop overlaps Python imports, server setup, engine load, and warmups, so those rows are concurrent timeline components and must not be added to port-wait wall time.

| Piece | Measured ms | Notes |
|---|---:|---|
| Harness/splash-chat-equivalent start → server spawn call | 1.962 | [runner log](evidence/t2/execbreakdown.gpujob.log) |
| Popen spawn call → return | 1.908 | Same runner log. |
| Popen return → first `python_server_entry` line | 24.563 | Direct watcher timing: first server line at 28.433 ms from start; spawn call at 1.962 ms and Popen returned 1.908 ms later. |
| Python server entry → imports complete | 863.093 | `python_server_imports`, [server log](evidence/t2/execbreakdown.server.log). |
| Python setup after imports | 562.659 | `server_setup`, same server log. |
| First readiness poll after spawn return | 0.189 | Launcher begins polling immediately. |
| Readiness loop to ready | 16,036.789 | Four `/status` calls: 5.991, 5,002.615, 5,003.182, and 12.209 ms; three launcher sleeps: 2,005.314, 2,003.336, and 2,002.598 ms. Same runner log. |
| Ready → first streamed token | 2,991.467 | Same runner log; this is first prefill/stream work, not process exec. |

The T1 **2,470 ms** row was a residual from phase reconciliation, not a directly observed interval. This run measures the launcher/process boundaries and the polling behavior directly; its **16,036.789 ms** readiness loop includes all model startup and therefore is not a replacement value for that residual. The engine/server traces allocate most of that wait to import/setup, weights, warmups, and first prefill. The launcher’s 2 s sleep cadence also makes readiness detection depend on poll timing.

## Ranked options

1. **Skip composite state-restore warmup** — `SPLASH_SKIP_COMPOSITE_WARMUP=1`, default OFF. **MEASURED:** 1,705.210 ms median warmup work removed; 2,992.070 ms median launch-to-token reduction in this ABAB x3. **Exactness:** all three ON MD5s match all three OFF MD5s (`3d132a817bfaa48eb0e58087ca070120`). **Memory:** no OS/footprint comparison was measured; this bypasses temporary prefill/state/decode work and introduces no allocation, so startup peak should be no higher, while serving uses the same arenas. **Safe to keep:** yes as a default-OFF experimental flag; no default behavior changed. The flag reports the step under `skipped_steps` in status.
2. **Skip/defer maximum prefill** — not recommended and not implemented: it provides first-prefill warmup and startup memory-audit high-water data. Any saving is **GUESS**; first-prefill speed/audit would be affected.
3. **Skip/defer decode B1 or policy pipeline prep** — not recommended and not implemented: these prepare work on the first visible token’s decode path. Any saving is **GUESS** and would move compilation/decode warmup into first-answer latency.

## Build and evidence

Build passed through `gpujob`; [build runner log](evidence/t2/build.gpujob.log). Run logs, server traces, and MD5 files are under [`evidence/t2/`](/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/62-faster-model-load/evidence/t2/). No optimization is enabled by default.
