# T3 — Maximum prefill warmup

T3 only. Build and runs used `build-62`; all build/server/model jobs were submitted through `gpujob.py l62`. `SPLASH_LOAD_TRACE=1` was enabled for measurements. The variants remain default-off. Per-job gpujob logs are under `~/.kaplumba/gpujobs/logs/*-l62.log`; detailed run output, hashes, and time-footprint files are under `spec/ideas-25tps/62-faster-model-load/evidence/t3/`.

## Default maximum-prefill breakdown

Reference is `off-ab-time.server.log`, default flags, one 2048-row warmup. Total maximum-prefill wall time was **6436.735 ms**. Component times overlap and are not additive.

| Sub-part | Source path:line | Measured | What the first answer needs |
|---|---|---:|---|
| KV runway | `runtime/engine/RuntimeResources.mm:1156-1159`; checked by `runtime/model/Runtime.cpp:4299-4307,4350-4353` | **No allocation/growth in this step**; the 64 warmup KV pages are allocated with the runtime pool before warmup. `requireRunwayPages` only verifies them, so there is no runway allocation duration to attribute to this step. | The short first answer uses its own prompt KV pages. It does not need the 64-page maximum-prompt runway. Long prompts do. |
| Prefill scratch and expert-slot sizing | `runtime/model/Runtime.cpp:669-706,724-735,3695-3700` | **280.041 ms** (`warmup_prefill_buffer_growth`). This brackets `sizePrefill` plus shared prefill-arena creation; any scratch-driven expert-slot lending is included in this aggregate. | Its own prefill scratch, sized to the short prompt. It does not need the 2048-row scratch capacity. |
| Weight prefetch / first-touch probe | `runtime/model/Runtime.cpp:3681-3692`; dispatch to `runtime/model/Qwen4Steps.cpp:319-329` | **0.215 ms** in `prefetchPrefill`. The warmup interval also incurred **75,639 minor / 572 major** process page faults (`runtime/model/Runtime.cpp:4390-4395`). | Pages for weights actually touched by its prompt and routed experts; a short answer does not require every weight/expert page touched by a maximum prefill. Fault totals are process-wide, not per-file. Further mmap and expert page-ins overlap compute and host waits, so 0.215 ms is the prefetch call cost, not total physical I/O time. |
| Metal pipeline creation | `runtime/model/Runtime.cpp:4364-4372` | **28.185 ms** first-use pipeline compilation during the step. | The pipelines used by its own prefill/decode shapes. It does not require every long-prefill pipeline to be compiled before serving; alloc-only compiled needed pipelines on first answer. |
| GPU compute | `runtime/model/Runtime.cpp:4365-4369,4388` | **6104.030 ms** GPU-side ticket time. | No computed values from the synthetic warmup are reused by the answer; the answer computes its own forward pass. |
| Host/expert wait (overlaps GPU time) | `runtime/model/Runtime.cpp:4365-4369,4388-4389` | **1824.765 ms** ticket host/expert wait. | Only the weight/expert work needed by the answer’s own forward pass. |

The trace reports `warmup_prefill_weight_page_in`, `warmup_prefill_buffer_growth`, `warmup_prefill_pipeline_compile`, `warmup_prefill_gpu_compute`, `warmup_prefill_expert_wait`, and minor/major fault samples. The runway check has no allocation/growth to time; it verifies preallocated pages. The first answer's actual needs are its own KV pages, prompt-sized scratch, the pipelines its shape uses, and the mmap/expert pages its tokens route to. It does not consume the dummy warmup's KV contents or computed activations.

## Variant A — `SPLASH_WARMUP_ALLOC_ONLY=1`

Allocates/sizes prefill scratch and checks the same KV runway without a forward pass. The measured 2048-row allocation phase was **289.225 ms** (`alloc-on1r-time.server.log`); it did not precompile maximum-prefill pipelines or touch maximum-prefill weights. On the first answer, needed pipelines/pages were loaded by the real request and the answer remained bitwise identical.

| Gate | OFF | ON | Result |
|---|---:|---:|---|
| First answer MD5, 3 ABAB pairs | `3d132a817bfaa48eb0e58087ca070120` on all runs | Same on all runs | Pass |
| Paste5k MD5 | `bafd7322c6e97d25b6299b5d6fe8920b` | Same | Pass |
| Paste8k MD5 | `bafd7322c6e97d25b6299b5d6fe8920b` | Same | Pass |
| Launch → first streamed token, ABAB ×3, median (range) | **18,964.071 ms** (18,933.956–18,987.200; **53.244 ms** spread) | **12,140.269 ms** (12,077.625–12,319.240; **241.615 ms** spread) | Pass; 6,823.802 ms median reduction |
| Paste5k ready → first token | **11,863.430 ms** | **12,099.197 ms** (**1.020×**) | Pass; below 2× |
| Peak `phys_footprint` (`/usr/bin/time -l`, max across first-answer and paste runs) | **15,136,575,712 bytes** | **15,071,973,840 bytes** | Pass; ON is 64,601,872 bytes lower |

Verdict: **kept as default-off**. Evidence: `alloc-on1r-time`, `alloc-off2-time`, `alloc-on2-time`, `alloc-off3-time`, `alloc-on3-time`, `alloc-paste5-off-time`, `alloc-paste5-on-time`, `alloc-paste8-off-time`, and `alloc-paste8-on-time` (`.server.log`, `.runner.log`, `.result.json`, `.md5`, `.footprint.txt`).

## Variant B — `SPLASH_WARMUP_DEFERRED=1`

Skips maximum prefill before Ready and schedules it after the first request completes. Requests serialize behind the execution gate only while that background warmup is running. The completed warmup took **5536.977–5573.093 ms** in the three supplemental first-answer runs, and completed without a warmup failure.

| Gate | OFF | ON | Result |
|---|---:|---:|---|
| First answer MD5, 3 ABAB pairs | `3d132a817bfaa48eb0e58087ca070120` on all runs | Same on all runs | Pass |
| Paste5k MD5 | `bafd7322c6e97d25b6299b5d6fe8920b` | Same | Pass |
| Paste8k MD5 | `bafd7322c6e97d25b6299b5d6fe8920b` | Same | Pass |
| Launch → first streamed token, ABAB ×3, median (range) | **19,026.354 ms** (18,996.985–19,042.986; **46.001 ms** spread) | **12,054.709 ms** (12,047.976–12,089.069; **41.094 ms** spread) | Pass; 6,971.645 ms median reduction |
| Paste5k ready → first token | **11,863.430 ms** | **11,925.792 ms** (**1.005×**) | Pass; below 2× |
| Peak `phys_footprint` (`/usr/bin/time -l`, max across OFF first-answer/paste references and completed ON first-answer/paste runs) | **15,136,575,712 bytes** | **15,051,854,288 bytes** | Pass; ON is 84,721,424 bytes lower |

Verdict: **kept as default-off**. Evidence: `defer-off1-time`, `defer-on1-time`, `defer-off2-time`, `defer-on2-time`, `defer-off3-time`, `defer-on3-time` are the interleaved ABAB timing sequence. Their first-token timings and output hashes were recorded before shutdown; the first three ON runs were interrupted during shutdown before background completion, so their footprints are not used. Completed-warmup ON footprints and completion traces are from `defer-on1-complete-time`, `defer-on2-complete-time`, and `defer-on3-complete-time`. Paste5k/8k are `defer-paste5-on-time` and `defer-paste8-on-time`; OFF prompt references are the corresponding `alloc-paste*-off-time` runs with the same binary, prompt, and default flags. Each evidence tag has the raw runner/server log, result JSON, MD5, and time output under `evidence/t3/`.

## Prompt and measurement notes

Paste prompts are the existing `paste(5000, 101)` and `paste(8000, 201)` prompts from `spec/ideas-25tps/58-prefill-800-exact/bench/run.py` (rep 1), using the same max-token/seed settings for ON and OFF. `/usr/bin/time -l` peak **memory footprint** was used; resident-set output in the same files is not used as the footprint gate.

A malformed status JSON closing bracket in `runtime/engine/Status.cpp` prevented the launcher from recognizing Ready during initial diagnostics; the serializer was corrected before the measured gates. No quantization or model weights changed. No T4/T5 work was performed.
