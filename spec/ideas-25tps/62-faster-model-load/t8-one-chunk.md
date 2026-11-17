# T8 — One-chunk warmup

Run date: 2026-11-18. The required verification stopped the gate before timing, footprint, and identity comparisons. No T8 engine change is retained because the specified variant is already the OFF behavior in this worktree.

## Verification

**v1 — ready time differs: PASS as a difference check.** The trace harness measured launch-to-ready at 17,142.678 ms OFF and 16,079.169 ms with `SPLASH_WARMUP_ONE_CHUNK=1`. This establishes a timing difference in these two startup samples, but does not establish that the flag changed the warmup. Values are in [`verify-off.result.json`](evidence/t8/verify-off.result.json) and [`verify-onechunk.result.json`](evidence/t8/verify-onechunk.result.json); raw gpujob logs: [`verify-off.gpujob.log`](evidence/t8/verify-off.gpujob.log) and [`verify-onechunk.gpujob.log`](evidence/t8/verify-onechunk.gpujob.log).

**v2 — trace confirms a changed one-chunk path: FAIL.** The required lines are:

```text
OFF:       SPLASH_LOAD_TRACE phase=warmup_prefill_buffer_growth ts_ms=3669.705 ms=314.274
OFF:       SPLASH_LOAD_TRACE phase=warmup_maximum_prefill ts_ms=9817.997 ms=6469.659
ONECHUNK:  SPLASH_LOAD_TRACE phase=warmup_prefill_buffer_growth ts_ms=3507.738 ms=285.275
ONECHUNK:  SPLASH_LOAD_TRACE phase=warmup_maximum_prefill ts_ms=9636.859 ms=6435.835
```

The status detail in both trace results is `real 2048-row KV target+draft prefill [M32]`. The trace lines are in [`verify-off.server.log`](evidence/t8/verify-off.server.log) and [`verify-onechunk.server.log`](evidence/t8/verify-onechunk.server.log); the status details are in their corresponding result JSONs.

Source inspection explains the identical behavior: [`Model.hpp`](/Users/zayaantaha/.kaplumba/dev/wt-62/runtime/model/Model.hpp:595) defines `ExecutionLimits::prefillTokenBudget` as 2048, and the existing OFF branch in [`Bootstrap.mm`](/Users/zayaantaha/.kaplumba/dev/wt-62/runtime/engine/Bootstrap.mm:207) already calls `warmupPrefill(model::ExecutionLimits::prefillTokenBudget)`. [`Runtime.cpp`](/Users/zayaantaha/.kaplumba/dev/wt-62/runtime/model/Runtime.cpp:4365) receives 2048 rows and traces the 2048-row prefill. Thus `SPLASH_WARMUP_ONE_CHUNK=1` as specified selects the same `warmupPrefill(2048)` call as OFF. I removed the tentative redundant flag branch and retained no engine source change.

Because v2 failed, I did not read or use any ONECHUNK gate result and did not run the ABAB timing gates, footprint comparison, or identity runs. T8 needs a clarified OFF maximum size / chunk definition before those comparisons can measure a distinct variant.

## Trade table

The requested comparison is not measurable under the current source definition. N/R means the gate was not run after verification failed.

| Arm | Launch → first token (median, spread) | First paste5k TTFT (median, spread) | First paste8k TTFT (median, spread) | Paste-first session total paste8k / paste5k (median) | Peak `phys_footprint` median | Identity |
|---|---|---|---|---|---|---|
| OFF | N/R | N/R | N/R | N/R / N/R | N/R | N/R |
| ALLOC | N/R | N/R | N/R | N/R / N/R | N/R | N/R (optional gate not run) |
| ONECHUNK | N/R | N/R | N/R | N/R / N/R | N/R | N/R; v2 failed before identity |

The verification-only ready-time samples above are not the requested launch-to-first-token ABAB gate. No T8 identity result is claimed; existing T6d/T7 results use other gates/variants and are not substituted here.

## Evidence and build

The required `make -j8 BUILD=build-62 build-62/splash build-62/splash.metallib` command completed through `gpujob`; the metallib was already up to date. Build output: [`build.gpujob.log`](evidence/t8/build.gpujob.log), gpujob source path pointer: [`build.gpujob-path.txt`](evidence/t8/build.gpujob-path.txt).

After removing the redundant branch, I reran the same build through `gpujob` so `build-62` matches the final source. See [`build-final.gpujob.log`](evidence/t8/build-final.gpujob.log) and [`build-final.gpujob-path.txt`](evidence/t8/build-final.gpujob-path.txt).

Verification raw output, server logs, status/result JSON, MD5, footprint, and gpujob path pointers are under [`evidence/t8/`](evidence/t8/). Harness and submit command copies are [`harness.py`](evidence/t8/harness.py), [`submit.py`](evidence/t8/submit.py), and [`time-splash.sh`](evidence/t8/time-splash.sh). The harness loads `ENGINE_ENV` from the existing `~/.kaplumba/bin/splash-chat`; no launcher file was edited.

## Recommendation and limits

Do not keep ONECHUNK as an experiment until its behavior is made distinct from OFF. The requested default-off flag is currently redundant because OFF already warms exactly 2048 rows. No timing tradeoff, memory comparison, or identity result was measured for T8. T4 and T5 remain untouched.
