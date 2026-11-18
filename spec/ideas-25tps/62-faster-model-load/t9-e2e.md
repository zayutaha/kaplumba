# T9 installed launcher end-to-end check

Run date: 2026-11-18. All model/server runs were serialized through `gpujob.py l62`; each timing run imported the installed launcher and called its unmodified `start_server()`. Evidence is append-only in [`evidence/t9e2e/`](evidence/t9e2e/). No launcher or `~/.kaplumba/bin/stack` files were edited.

## Installed launcher verification

Verified directly from `~/.kaplumba/bin/splash-chat` and from the timing harness's imported configuration:

| Setting | Observed value |
|---|---|
| `ENGINE_ENV.SPLASH_WARMUP_ALLOC_ONLY` | `1` |
| `ENGINE_ENV.SPLASH_SKIP_COMPOSITE_WARMUP` | `1` |
| `ROOT` | `/Users/zayaantaha/.kaplumba/dev/wt-stack` |
| `BIN` | `/Users/zayaantaha/.kaplumba/bin/stack/splash` |
| readiness sleep | `0.1` seconds |

The imported launcher starts the server with `--verify-rows auto`. Installed artifact hashes match the T9 build record: `splash` `cfb422bf1d2829956ed6259b40c87eed65ec1668bd05d9212be6fd9f05d269c6`, `splash.metallib` `6f842b8c8adb37166fb79c43cfd66f3327474e0b0e928f266c58747b7ba49181`, and `host-step.metallib` `9f94af73a1a7ab440d381268281989cb80698b3921ebec95772e2b889fc54ffb`.

Harness: [harness.py](evidence/t9e2e/harness.py). It does not override `ROOT` or `BIN`. Environment is placed inside each gpujob command because gpujob does not forward caller environment values.

## Check 1 — timing ×3

Request used the T1 sky prompt verbatim, `nothink` preset, `max_tokens=64`, and streaming. Launch-to-ready is measured from harness start until the launcher's readiness loop returns; launch-to-first-token ends at the first visible streamed token.

| Run | Launch → ready (ms) | Launch → first token (ms) | Ready → first token (ms) | Sky answer md5 | gpujob output log |
|---|---:|---:|---:|---|---|
| 1 | 8,120.228 | 11,416.538 | 3,296.310 | `e7b601f5f9fec51ff5b825844cb4aa95` | [timing-1.gpujob.log](evidence/t9e2e/timing-1.gpujob.log) |
| 2 | 7,136.690 | 10,520.156 | 3,383.465 | `87ecd7e176bd05236b3c554cd22fb008` | [timing-2.gpujob.log](evidence/t9e2e/timing-2.gpujob.log) |
| 3 | 7,185.135 | 10,423.704 | 3,238.569 | `8a289e4050fcdb9e9a179c32a674f539` | [timing-3.gpujob.log](evidence/t9e2e/timing-3.gpujob.log) |
| **Median / spread** | **7,185.135 / 983.538** | **10,520.156 / 992.835** | **3,296.310 / 144.896** | — | spread = max − min |

Raw server logs and result JSONs are [timing-1](evidence/t9e2e/timing-1.server.log), [timing-2](evidence/t9e2e/timing-2.server.log), [timing-3](evidence/t9e2e/timing-3.server.log), and their corresponding `.result.json` files. Each gpujob log reports queue status and the emitted result JSON. Against the earlier ~11 s ON measure, the measured median is about 0.48 s lower. The automatic verify setting can vary run to run; the sky answer md5 values are informational and differ across these runs.

**Verdict: PASS** — all three fresh-server production-path requests completed and the required median/spread and ready times were recorded.

## Check 2 — warmup trace reaches installed binary

Ran the same harness once with `SPLASH_LOAD_TRACE=1` in the command environment. The launcher's server log contains:

```text
SPLASH_LOAD_TRACE phase=warmup_maximum_prefill ts_ms=3502.482 ms=278.274
SPLASH_LOAD_TRACE phase=warmup_composite_state_restore_skipped ts_ms=4606.909 ms=0.000
```

Sources: [trace.server.log](evidence/t9e2e/trace.server.log), [trace.gpujob.log](evidence/t9e2e/trace.gpujob.log), [trace.result.json](evidence/t9e2e/trace.result.json). Both required trace lines are present; flags reached the installed binary through the launcher.

**Verdict: PASS** — allocate-only maximum prefill was about 278 ms and composite state-restore warmup was skipped.

## Check 3 — fixed-verify greedy identity

Ran `ident.py` for `short` with `--verify all --ntok 48`, using the installed splash binary and no K=V flag overrides. `ident.py` constructs its server environment from `R.sc.ENGINE_ENV` (the installed launcher's environment) before starting the server. The relevant implementation is [ident.py line 31](</Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/58-prefill-800-exact/evidence/p2-r9b/model/ident.py:31>); observed launcher keys are recorded in the timing gpujob output logs.

| Prompt | ON identity reference (`evidence/t9/on-1`) | Installed-path result | Verdict |
|---|---|---|---|
| short | `6da908628e8e94c681eeb7d13b395863` | `6da908628e8e94c681eeb7d13b395863` | PASS |

Raw files: [identity/e2e-short.json](evidence/t9e2e/identity/e2e-short.json), [identity server.log](evidence/t9e2e/identity/e2e-short/server.log), and [identity/e2e-short.gpujob.log](evidence/t9e2e/identity/e2e-short.gpujob.log). This uses ident.py's JSON-answer MD5 convention. It is separate from the three informational sky-prompt text MD5 values in Check 1.

**Verdict: PASS** — short-prompt md5 matches the fixed-verify ON identity reference.

## Overall

**PASS — all three T9 E2E checks.** The installed launch path uses the expected launcher configuration, its log verifies both warmup changes, and fixed-verify greedy short identity matches the ON reference. Launch-to-first-token median is **10,520.156 ms** (range **10,423.704–11,416.538 ms**), compared with the earlier approximately 11 s ON measure.
