# T3c exploratory screening — 2026-10-31

These 256-token screens identify promising or harmful directions. They are not AC1 acceptance runs: there is only one run per arm, timings include service/trace instrumentation, and the workload matrix/repeated untraced medians are incomplete.

## Fixed conditions and provenance

- Target: `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ2_XS`, resolved root `/Users/zayaantaha/Library/Application Support/Splash/models/.resolved/aeb411f12c35583f451f5413aec5a6f941bd538c35863e9a579e237312303511`; its `model.json` SHA-256 is the same `aeb411f12c35583f451f5413aec5a6f941bd538c35863e9a579e237312303511`.
- Splash checkout: `/private/tmp/splash-50tps-control`, HEAD `3a037c7a0effa475acadfdfb11e214b7f5c5862d`, with pre-existing user modifications. No source files in that checkout were changed during these screens.
- Binary SHA-256: `9e436c54581dab246c6ca7c87178010aad8d054299abd97d0b9a9fa5ce4f62ab`; metallib SHA-256: `b6f7d9dddf8986d74d2eef0ad58c9708364ed3c5ae445a70eda07b8b82630e1d`.
- Common server flags: `--port 18766 --max-memory 16G --max-context 8192 --expert-memory 8G --verify-rows all --no-webui`; `SPLASH_EXPERT_SERVICE_TIMING=1`; single guarded server process; no `gpuq` wrapper.
- Prompt: fixed water-systems technical overview, 56 input tokens. Both requests generated 256 tokens. Greedy: temperature 0, top-p 1, seed 424242. Sampled: temperature 0.7, top-k 20, top-p 0.8, seed 424242. Both used reasoning effort `none` and `enable_thinking=false`.
- Raw baseline artifacts: `/tmp/splash-t3c-ab-full2-{before,after-greedy,after-sampled}.json`, `/tmp/splash-t3c-ab-full2-{greedy,sampled}-response.json`, `/tmp/splash-50tps-{token,batch,decode}-t3c-ab-full2.jsonl`.
- Raw treatment artifacts: `/private/tmp/splash-t3c-predictor1-{before,after,greedy-response,sampled-response,footprint,swap-before,swap-after}.*` and `/private/tmp/splash-50tps-{token,batch,decode}-t3c-predictor1.jsonl`; overlap artifacts use `predictor-overlap1` in the same prefixes.

Reproduction shape (the `SPLASH_*_TRACE` destinations must be unique per run):

```sh
env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  PYTHONPATH=/private/tmp/splash-50tps-control \
  SPLASH_EXPERT_SERVICE_TIMING=1 \
  SPLASH_TOKEN_TRACE=/private/tmp/splash-50tps-token-t3c-predictor1.jsonl \
  SPLASH_BATCH_TRACE=/private/tmp/splash-50tps-batch-t3c-predictor1.jsonl \
  SPLASH_DECODE_TRACE=/private/tmp/splash-50tps-decode-t3c-predictor1.jsonl \
  SPLASH_EXPERT_PREDICTOR_ADMISSION=1 \
  SPLASH_EXPERT_PREDICTOR_ADMISSION_EXPERTS=8 \
  SPLASH_EXPERT_PREDICTOR_ADMISSION_BYTES=268435456 \
  SPLASH_EXPERT_PREDICTOR_SHADOW_DIR=/Users/zayaantaha/.kaplumba/experiments/splash-expert-predictor/pilot-20261031/candidates-iq2xs-rank8-rw10-serving-v2 \
  SPLASH_EXPERT_PREDICTOR_SHADOW_IDENTITY=109f7f92a5eae6836794d27cfbb46d9e49c950cdffc34a0587e070462725bfe6 \
  SPLASH_EXPERT_PREDICTOR_SHADOW_QUANT=IQ2_XS \
  /private/tmp/splash-t10c-build/server-venv/bin/python -u -m server.server \
  '/Users/zayaantaha/Library/Application Support/Splash/models/.resolved/aeb411f12c35583f451f5413aec5a6f941bd538c35863e9a579e237312303511' \
  --model 'ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ2_XS' \
  --port 18766 --binary /private/tmp/splash-50tps-control/build/splash \
  --max-memory 16G --max-context 8192 --expert-memory 8G \
  --verify-rows all --no-webui

curl --fail-with-body -sS -X POST http://127.0.0.1:18766/v1/chat/completions \
  -H 'Content-Type: application/json' \
  --data-binary @/tmp/splash-t3c-greedy-256.json \
  -o /private/tmp/splash-t3c-predictor1-greedy-response.json
curl --fail-with-body -sS -X POST http://127.0.0.1:18766/v1/chat/completions \
  -H 'Content-Type: application/json' \
  --data-binary @/tmp/splash-t3c-sampled-256.json \
  -o /private/tmp/splash-t3c-predictor1-sampled-response.json
```

## Results

| Arm | Greedy tok/s | Sampled tok/s | Compute-ready hits | Decode reads | Exact IDs vs full2 |
|---|---:|---:|---:|---:|---|
| Full2, LRU/default read-ahead | 13.825 | 15.766 | 83.40% / 83.02% | 60.68 / 55.92 GB | Reference |
| Predictor admission, full | 12.111 | 12.852 | 81.57% combined | 143.61 GB combined | Yes |
| Predictor admission, overlap | 12.789 | 13.799 | 81.14% combined | 133.55 GB combined | Yes |

Full2 read-ahead status deltas were 4,540 speculative batches / 52,247 groups for greedy and 4,069 / 48,050 for sampled. These are the actual `read_ahead_timing.speculative` status deltas with service timing enabled; each batch is counted when `retireAhead()` records it. This counter does not mean one measured GPU synchronization per batch.

### Verify-row and read-ahead screens

Each arm below served one 256-token greedy request and one 256-token sampled request with the same prompt/settings above. The Ruby native-trace analyzer compared both emitted ID sequences against full2 and returned `exact_id_match: true` for every row except `auto`. These are single instrumented screens, not interleaved estimates.

| Arm | Greedy tok/s | Sampled tok/s | Ready hits, greedy / sampled | Decode reads, greedy / sampled | Finding |
|---|---:|---:|---:|---:|---|
| Full2, default read-ahead, LRU | 13.825 | 15.766 | 83.40% / 83.02% | 60.68 / 55.92 GB | Reference |
| Read-ahead off | 13.380 | 14.669 | 83.40% / 83.02% | 48.55 / 44.59 GB | Fewer bytes, lower rate; all reads were demand reads |
| ARC | 14.303 | 15.373 | 83.42% / 82.57% | Not retained in this summary | Mixed result; no demonstrated benefit |
| Bounded read-ahead, 64 groups | 14.168 | 15.344 | 83.40% / 83.02% | Not retained in this summary | Group cap barely bound; no rate improvement |
| Bounded read-ahead, 8 groups | 14.478 | 15.453 | 83.40% / 83.02% | Not retained in this summary | Fewer groups, but similar prefetch volume and no rate improvement |
| No-predictor overlap2 | 14.384 | 15.785 | N/A | Not retained in this summary | Small screen only; overlaps baseline within observed variability |
| `verify-rows auto` | 22.767 | 21.974 | N/A | N/A | Rejected: greedy first diverged from full2 at token 108; repeated auto greedy diverged from its first run at token 34 |

The read-ahead-off, ARC, bounded:64, bounded:8, and overlap2 native token traces are `/tmp/splash-50tps-token-t3c-ab-{read-off1,arc1,bounded64-1,bounded8-1,overlap2}.jsonl`; their cycle traces use the matching names under `decode`. Corresponding cache status snapshots and response bodies are `/private/tmp/splash-t3c-ab-read-off1-*`, `...arc1-*`, `...bounded64-*`, and `...bounded8-*`. The auto traces and snapshots use `auto1`. The identity check for one arm can be reproduced with:

```sh
ruby spec/splash-dflash-50tps-100cache/tools/analyze_native_trace.rb \
  --tokens /tmp/splash-50tps-token-t3c-ab-read-off1.jsonl \
  --compare-tokens /tmp/splash-50tps-token-t3c-ab-full2.jsonl
```

Bounded:64 recorded 52,243 / 48,050 groups and 23.146 / 20.676 GB of prefetch for greedy / sampled. Bounded:8 recorded 31,330 / 28,488 groups but still 23.397 / 20.804 GB of prefetch. Reducing the request-level group count did not materially reduce bytes or improve throughput in this screen. Read-ahead-off bytes were 48.545 / 44.593 GB, all demand reads. No raw model artifacts were copied into the repository.

### Predictor admission, full mode

- The correct target-bound artifact directory is `/Users/zayaantaha/.kaplumba/experiments/splash-expert-predictor/pilot-20261031/candidates-iq2xs-rank8-rw10-serving-v2/`; all 47 checkpoints bind to training identity `109f7f92a5eae6836794d27cfbb46d9e49c950cdffc34a0587e070462725bfe6` and target source identity `aeb411f12c35583f451f5413aec5a6f941bd538c35863e9a579e237312303511`.
- Settings: `SPLASH_EXPERT_PREDICTOR_ADMISSION=1`, admission expert cap 8, byte cap 268,435,456, explicit training identity and `IQ2_XS`. The adjacent `…serving` directory is unbound and correctly failed startup before model load; the `/private/tmp/…targetbound…` set targets an older model and was not used.
- Across the two requests: 378,148 routed, 308,458 compute-ready hits (81.57%), 143,607,824,384 total read bytes, 88,819,974,144 demand bytes, 54,787,850,240 prefetch bytes, 41,229,205,504 useful prefetch bytes, and 13,558,644,736 unused prefetch bytes. There were 2,475,500 scored candidates, 17,664 admitted/published, 52,272 late, and 25,699,385,344 admission bytes. The `late` counter does not prove a demand fallback.
- Greedy: 12.1112 tok/s, 2,772.97 ms TTFT, 256 output tokens. Sampled: 12.8518 tok/s, 1,081.13 ms TTFT, 256 output tokens. OS `phys_footprint_peak` was 16,525,674,824 bytes (15.39 GiB). System swap used fell from 2,842.81 MiB to 2,810.81 MiB.

### Predictor admission with overlap mode

- Only change from predictor-full was `SPLASH_EXPERT_EXECUTION=overlap`.
- Across two requests: 372,908 routed, 302,584 compute-ready hits (81.14%), 133,554,814,976 total read bytes, 88,649,105,408 demand bytes, 44,905,709,568 prefetch bytes, 32,912,244,736 useful prefetch bytes, and 11,993,464,832 unused prefetch bytes. There were 11,324 admitted/published candidates and 57,860 late groups.
- Greedy: 12.7887 tok/s, 2,609.44 ms TTFT, 256 output tokens. Sampled: 13.7993 tok/s, 1,037.80 ms TTFT, 256 output tokens. OS `phys_footprint_peak` was 15,726,743,680 bytes (14.65 GiB). System swap used fell from 2,704 MiB to 2,466.62 MiB.

## Timing interpretation

- Full2 per-cycle means from `SPLASH_DECODE_TRACE`: greedy 189.46 ms command wall / 189.21 ms GPU command span / 127.73 ms host wait, with 2.64 output tokens per cycle; sampled 185.21 / 184.96 / 122.86 ms, with 2.94 output tokens per cycle.
- Predictor-full means: 216.31 / 216.06 / 151.08 ms greedy and 227.27 / 227.02 / 161.52 ms sampled.
- Predictor-overlap means: 204.75 / 204.49 / 154.99 ms greedy and 211.60 / 211.36 / 160.86 ms sampled.
- `host_wait_ns` is a subset of `gpu_command_span_ns`, not an additive phase (`CommandTiming::hostSeconds` is explicitly “of gpuSeconds”). Full2 `gpu_command_span_ns - host_wait_ns` is 61.48 ms/cycle greedy and 62.10 ms sampled. This is time outside the measured host-step gaps; it may still include non-host driver/event gaps, so it is not a measured shader-busy duration. Removing all host waits alone would conditionally project about 43 tok/s greedy (61.48 ms / 2.64 outputs) and 47 tok/s sampled (62.10 ms / 2.94 outputs), if emitted tokens per cycle and all remaining work stayed unchanged. This projection is not an impossibility proof. Full2 summed host-step `work_ms` averaged 121.98 ms/cycle greedy and 117.46 ms/cycle sampled. `work_ms` is wall time inside host graph steps, including blocking reader/slot work, not CPU-only time. `SsdReaders` service-task nanoseconds sum concurrent task service and are not request wall time.

## Failed external profiler attempt

- A `Metal System Trace` was attached to the guarded native process for one greedy 256-token request. It completed at 11.5 tok/s, but the trace bundle grew to 990 MiB, `xctrace` exited 137, and export failed with `Document Missing Template Error`. Swap used increased from 2,633.31 MiB to 5,376 MiB (and was still 4,815.94 MiB after the server stopped). The request footprint peak was 16,281,192,656 bytes. The incomplete trace bundle was removed. This is not a performance result and this external tracing path must not be repeated on the live model.

## Conclusions and next gate

- Predictor admission reduces unused prefetch but increases total/demand reads and lowers hit rate and throughput on this screen. Predictor+overlap recovers part of its slowdown but remains below no-predictor full2.
- Do not assert a hardware ceiling from these runs. Do not treat `verify-rows auto` as target-exact: it differed from all-row, and a target-alone reference is still pending.
- T3b1 is the next correctness prerequisite. A verified target-only path must bypass DFlash and commit one target state step per emitted token before row-budget sweeps can be judged against the actual target.
