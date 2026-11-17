# T6b combined gate rerun — stopped at identity sampling

Run date: 2026-11-18. All model launches were submitted serially through `gpujob.py l62`. No build was needed; both arms used the existing `build-62`. No T4/T5 work was done and no old `evidence/t6` file or `~/.kaplumba/bin/splash-chat` was changed.

## Validity checks

| Check | OFF | Both flags ON | Result | Evidence |
|---|---:|---:|---|---|
| Harness environment | `ALLOC_ONLY=null`, `SKIP_COMPOSITE=null`, `DEFERRED=null` | `ALLOC_ONLY=1`, `SKIP_COMPOSITE=1`, `DEFERRED=null` | PASS; values printed by harness and stored in each result JSON | [verify-off.gpujob.log](evidence/t6b/verify-off.gpujob.log), [verify-on.gpujob.log](evidence/t6b/verify-on.gpujob.log) |
| Launch → ready | 16,088.956 ms | 9,053.198 ms | PASS; ON is 7,035.758 ms earlier | Same logs and [result JSONs](evidence/t6b/) |
| Warmup path | normal maximum prefill 6,399.316 ms; composite restore 1,663.563 ms | maximum-prefill trace 291.598 ms (buffer growth only); composite restore explicitly skipped, 0 ms | PASS; ON changed warmup path confirmed | [verify-off.server.log](evidence/t6b/verify-off.server.log#L32), [verify-on.server.log](evidence/t6b/verify-on.server.log#L26), [verify-on.server.log](evidence/t6b/verify-on.server.log#L29) |

The trace-enabled checks ran with `SPLASH_LOAD_TRACE=1` inside the queued command. The OFF server reports `phase=warmup_maximum_prefill ... ms=6399.316` and `phase=warmup_composite_state_restore ... ms=1663.563`. The ON server reports `phase=warmup_maximum_prefill ... ms=291.598` following only `warmup_prefill_buffer_growth`, plus `phase=warmup_composite_state_restore_skipped ... ms=0.000`. The ON harness environment confirms both requested flags reached the runner process.

## OFF paste5k repeatability check — stop condition reached

The identity sampler follows spec 58's greedy preset (`temperature=0`, `top_p=1`) and fixed seed 4 for paste5k. Generation was allowed to end naturally with `max_tokens=8192`; each answer ended with `finish_reason=stop`. The three OFF outputs were **not identical**, so per the task instructions I stopped before any ON identity comparison or performance/memory gates.

| Repeat | MD5 (raw UTF-8 answer) | Chars / tokens | gpujob log | Original runner log |
|---:|---|---:|---|---|
| 1 | `8a4df0eebcb0609ca50a654cf4d324a2` | 480 / 84 | [sample-full-off-1.gpujob.log](evidence/t6b/sample-full-off-1.gpujob.log) | [runner log](</Users/zayaantaha/.kaplumba/gpujobs/logs/1794946904273-24365-l62.log>) |
| 2 | `db8a28d6f18151eca7f57b12f7359885` | 489 / 85 | [sample-full-off-2.gpujob.log](evidence/t6b/sample-full-off-2.gpujob.log) | [runner log](</Users/zayaantaha/.kaplumba/gpujobs/logs/1794946953151-24634-l62.log>) |
| 3 | `8a4df0eebcb0609ca50a654cf4d324a2` | 480 / 84 | [sample-full-off-3.gpujob.log](evidence/t6b/sample-full-off-3.gpujob.log) | [runner log](</Users/zayaantaha/.kaplumba/gpujobs/logs/1794947007845-24984-l62.log>) |

This is a repeatability failure under greedy sampling and a fixed seed, consistent with an engine nondeterminism bug. Do not interpret any later arm comparison until this is diagnosed. For reference, three earlier 48-token exploratory probes were repeatable at raw MD5 `3b7122a3912d2895acbe898b6955e20a`, but those were truncated and are not the required full-answer sampling check.

The observed OFF MD5s do not equal the spec 58 reference `47452f3071195907d4b76af5ab70ec7e`. This is not a direct apples-to-apples comparison: spec 58's `ident.py` hashes `json.dumps(answer)` while this existing T6 harness hashes raw UTF-8 answer bytes; in addition, this required natural-generation check allowed up to 8,192 tokens while spec 58's default identity length was 48. Thus this run cannot establish equality or explain the underlying answer difference relative to that serialized 48-token reference. A comparable check must use the same hash convention and generation length after the engine sampling issue is resolved.

## Gate results

| Gate | Result | Measurements |
|---|---|---|
| 1. Identity, six prompts ×3 per arm | NOT RUN | Stopped because OFF paste5k was not repeatable; no ON identity comparison made. |
| 2. Launch → first token ABAB ×3 | NOT RUN | No gate samples. The two launch-ready values above are validity checks only. |
| 3. First-request paste5k/paste8k TTFT ABAB ×3 | NOT RUN | No gate samples. |
| 4. Follow-up TTFT turns 2–3 ×3 | NOT RUN | No gate samples. |
| 5. Peak `/usr/bin/time -l` `phys_footprint` median ×3 | NOT RUN | No gate samples. No `peak_resident_pages_bytes` or `ru_maxrss` used. |

No deferred-warmup variant was attempted. There are no gate PASS/FAIL verdicts, and the combined flags cannot be recommended as defaults based on this stopped run. Required next step: investigate and eliminate the baseline greedy/fixed-seed paste5k output variation, then rerun OFF repeatability and only proceed if it passes.

## Evidence files

All new run evidence is under [`evidence/t6b/`](evidence/t6b/): harness and submission scripts, environment/result JSONs, answer MD5 files, concise `/usr/bin/time -l` footprint extracts, server logs, gpujob output copies, and original runner-log path pointers. The directory is 244 KB. No other worktree was modified.
