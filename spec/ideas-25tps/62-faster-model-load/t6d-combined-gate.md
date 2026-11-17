# T6d combined gate — identity and timing

Run date: 2026-11-18. All model/server runs were queued serially through `gpujob.py l62`; the existing `build-62/splash` and its metallib were used, so no build was needed. New evidence is append-only under [`evidence/t6d/`](evidence/t6d/). No T4, T5, or Part 3 work was done.

## 1. Flag reach and identity

### Flag reach

The spec 58 harness imports `run.py` as `R`; `R.sc` loads `~/.kaplumba/bin/splash-chat`, whose `ROOT` is `~/.kaplumba/dev/wt-stack`. Thus the Python server package came from wt-stack, not wt-62. `ident.py` builds its server environment from `R.sc.ENGINE_ENV`, applies trailing `K=V` arguments with `env.update(e_)`, and passes that `env` to `Popen`; it puts its `--bin` argument in the server's `--binary` option. The server's native command starts with `args.binary`, and its engine `Popen` does not replace the inherited environment. The selected binary was `/Users/zayaantaha/.kaplumba/dev/wt-62/build-62/splash`. The two tested flags are C++ `getenv` reads in wt-62 `runtime/engine/Bootstrap.mm`, so the wt-stack Python import does not prevent them reaching the engine.

Evidence: [ident.py](</Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/58-prefill-800-exact/evidence/p2-r9b/model/ident.py>) lines 31–37; [wt-stack server command](</Users/zayaantaha/.kaplumba/dev/wt-stack/server/server.py:1661>); [wt-stack engine spawn](</Users/zayaantaha/.kaplumba/dev/wt-stack/server/runtime.py:518>); [wt-62 allocation flag read](</Users/zayaantaha/.kaplumba/dev/wt-62/runtime/engine/Bootstrap.mm:207>) and [composite flag read](</Users/zayaantaha/.kaplumba/dev/wt-62/runtime/engine/Bootstrap.mm:249>).

In the ON trace run, the harness result records `SPLASH_WARMUP_ALLOC_ONLY=1`, `SPLASH_SKIP_COMPOSITE_WARMUP=1`, and no `SPLASH_WARMUP_DEFERRED`. The engine reports `warmup_prefill_buffer_growth ms=286.227`, `warmup_maximum_prefill ms=286.264` (the allocation-only path), and `warmup_composite_state_restore_skipped ms=0.000`. This confirms the C++ engine path changed. See [trace server log](evidence/t6d/timing/verify-on-trace.server.log) and [trace result](evidence/t6d/timing/verify-on-trace.result.json).

### OFF vs spec 58 reference

Hashes use ident.py's own `md5(json.dumps(answer).encode())` convention. The OFF run matched all six reference values, so the ON comparisons proceeded.

| Prompt | Reference md5 | OFF md5 | Result |
|---|---|---|---|
| short | `6da908628e8e94c681eeb7d13b395863` | `6da908628e8e94c681eeb7d13b395863` | PASS |
| chat4 | `c351f25aec70024bfccf3b8a4b4fe762` | `c351f25aec70024bfccf3b8a4b4fe762` | PASS |
| mid | `f9ffc9b414f9eae148f9dff3ea6fa8a1` | `f9ffc9b414f9eae148f9dff3ea6fa8a1` | PASS |
| paste5k | `47452f3071195907d4b76af5ab70ec7e` | `47452f3071195907d4b76af5ab70ec7e` | PASS |
| paste8k | `8b3c0854a2df352fc430ac78fe9479fb` | `8b3c0854a2df352fc430ac78fe9479fb` | PASS |
| followup | `a81769ce2c0b1d2788c0544f9f969510` | `a81769ce2c0b1d2788c0544f9f969510` | PASS |

Reference: [spec 58 OFFL identity JSON](</Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/58-prefill-800-exact/evidence/p2-r9b/model/identity/OFFL.json>). Exact commands, JSONs, and per-run md5 files: [identity evidence](evidence/t6d/identity/), including [OFF runner log](evidence/t6d/runner-logs/identity-off-ref.log).

### ON x3 identity

Every prompt matched OFF and the reference in all three fresh ON server runs. Verdict: **PASS**.

| Prompt | ON-1 md5 | ON-2 md5 | ON-3 md5 |
|---|---|---|---|
| short | `6da908628e8e94c681eeb7d13b395863` | same | same |
| chat4 | `c351f25aec70024bfccf3b8a4b4fe762` | same | same |
| mid | `f9ffc9b414f9eae148f9dff3ea6fa8a1` | same | same |
| paste5k | `47452f3071195907d4b76af5ab70ec7e` | same | same |
| paste8k | `8b3c0854a2df352fc430ac78fe9479fb` | same | same |
| followup | `a81769ce2c0b1d2788c0544f9f969510` | same | same |

Raw samples: [ON-1](evidence/t6d/runner-logs/identity-on-1.log), [ON-2](evidence/t6d/runner-logs/identity-on-2.log), [ON-3](evidence/t6d/runner-logs/identity-on-3.log); JSON and md5 files are beside them in `evidence/t6d/identity/`.

## 2. Timing and footprint

The T6d harness loads the same `~/.kaplumba/bin/splash-chat` `ENGINE_ENV` used by the T6 harness, overrides only the wt-62 root/binary and T6d log paths, and records all four warmup/trace flags in each result JSON. The flag assignments are inside each queued command. The ON validity check was ready in **9,066.743 ms** versus OFF **16,077.979 ms** (7,011.236 ms sooner). See [OFF gpujob log](evidence/t6d/runner-logs/verify-off.log) and [ON gpujob log](evidence/t6d/runner-logs/verify-on-trace.log). The ON trace evidence above confirms the engine warmup change before the gate runs.

Gate values below are medians of three fresh-server samples; spread is min–max. Each raw gpujob log is linked in the source column; matching `.result.json`, `.server.log`, `.md5`, `.footprint.txt`, and original runner-log path pointer files are under [`evidence/t6d/timing/`](evidence/t6d/timing/). Launch/paste/follow-up run values are in those result JSONs. Footprint is `/usr/bin/time -l` **peak memory footprint** from the same first-request paste8k runs, not RSS.

| Gate | OFF median [min–max] | Both ON median [min–max] | Difference | Verdict and spread overlap | gpujob logs |
|---|---:|---:|---:|---|---|
| Launch → first token | 17,625.230 ms [17,615.855–17,692.832] | 10,951.003 ms [10,948.835–10,955.629] | −6,674.228 ms | **PASS**; no overlap, ON faster in all samples | [OFF 1](evidence/t6d/runner-logs/launch-off-1.log), [2](evidence/t6d/runner-logs/launch-off-2.log), [3](evidence/t6d/runner-logs/launch-off-3.log); [ON 1](evidence/t6d/runner-logs/launch-on-1.log), [2](evidence/t6d/runner-logs/launch-on-2.log), [3](evidence/t6d/runner-logs/launch-on-3.log) |
| First request paste5k TTFT | 11,967.482 ms [11,899.068–12,053.713] | 12,140.975 ms [12,140.382–12,158.633] | +173.494 ms (+1.45%) | **FAIL**; no overlap, ON slower in all samples | [OFF 1](evidence/t6d/runner-logs/paste5k-off-1.log), [2](evidence/t6d/runner-logs/paste5k-off-2.log), [3](evidence/t6d/runner-logs/paste5k-off-3.log); [ON 1](evidence/t6d/runner-logs/paste5k-on-1.log), [2](evidence/t6d/runner-logs/paste5k-on-2.log), [3](evidence/t6d/runner-logs/paste5k-on-3.log) |
| First request paste8k TTFT | 21,027.417 ms [21,024.509–21,120.000] | 21,928.296 ms [21,783.514–22,065.279] | +900.879 ms (+4.29%) | **FAIL**; no overlap, ON slower in all samples | [OFF 1](evidence/t6d/runner-logs/paste8k-off-1.log), [2](evidence/t6d/runner-logs/paste8k-off-2.log), [3](evidence/t6d/runner-logs/paste8k-off-3.log); [ON 1](evidence/t6d/runner-logs/paste8k-on-1.log), [2](evidence/t6d/runner-logs/paste8k-on-2.log), [3](evidence/t6d/runner-logs/paste8k-on-3.log) |
| Follow-up turn 2 TTFT | 2,308.248 ms [2,298.924–2,323.170] | 2,256.528 ms [2,197.911–2,289.119] | −51.720 ms | **PASS**; no overlap, ON faster by 9.805 ms or more | [OFF 1](evidence/t6d/runner-logs/followup-off-1.log), [2](evidence/t6d/runner-logs/followup-off-2.log), [3](evidence/t6d/runner-logs/followup-off-3.log); [ON 1](evidence/t6d/runner-logs/followup-on-1.log), [2](evidence/t6d/runner-logs/followup-on-2.log), [3](evidence/t6d/runner-logs/followup-on-3.log) |
| Follow-up turn 3 TTFT | 2,084.522 ms [2,036.899–2,092.011] | 2,033.691 ms [1,985.837–2,082.631] | −50.831 ms | **PASS**; spreads overlap from 2,036.899 to 2,082.631 ms | Same six follow-up logs above; both turns are recorded in each result |
| Peak phys_footprint on paste8k run | 15,095,615,688 B [15,072,334,024–15,098,368,200] | 15,029,637,656 B [15,026,344,424–15,035,437,616] | −65,978,032 B (−0.44%) | **PASS**; no overlap, ON lower in all samples | [OFF 1](evidence/t6d/runner-logs/paste8k-off-1.log), [2](evidence/t6d/runner-logs/paste8k-off-2.log), [3](evidence/t6d/runner-logs/paste8k-off-3.log); [ON 1](evidence/t6d/runner-logs/paste8k-on-1.log), [2](evidence/t6d/runner-logs/paste8k-on-2.log), [3](evidence/t6d/runner-logs/paste8k-on-3.log) |

### Deferred variant (conditional paste check)

Because both paste TTFT gates were slower beyond the OFF spread, I also ran `SPLASH_WARMUP_DEFERRED=1` with both combined flags. It did not restore OFF paste TTFT:

| Prompt | Deferred median [min–max] | Versus OFF median | Result |
|---|---:|---:|---|
| paste5k | 12,146.893 ms [12,141.402–12,247.460] | +179.412 ms | Still slower; no overlap with OFF range |
| paste8k | 21,523.402 ms [21,425.457–22,198.463] | +495.985 ms | Still slower; no overlap with OFF range |

Samples: [paste5k deferred 1](evidence/t6d/runner-logs/paste5k-deferred-1.log), [2](evidence/t6d/runner-logs/paste5k-deferred-2.log), [3](evidence/t6d/runner-logs/paste5k-deferred-3.log); [paste8k deferred 1](evidence/t6d/runner-logs/paste8k-deferred-1.log), [2](evidence/t6d/runner-logs/paste8k-deferred-2.log), [3](evidence/t6d/runner-logs/paste8k-deferred-3.log). Deferred-run flags and footprint outputs are recorded alongside each run.

## Recommendation and limits

The combined flags are **not safe to make default based on T6d**: identity, launch, follow-up, and footprint pass, but first-request paste5k/paste8k TTFT regress beyond the OFF spreads, and deferred warmup does not remove that regression. T6d measured the six specified greedy identity prompts and the listed warm timing paths. Cold-load behavior, other request mixes, T4/T5, and Part 3 were not measured; Part 3 was intentionally skipped because its variation cause is already known to be adaptive verify rows in the splash-chat environment.
