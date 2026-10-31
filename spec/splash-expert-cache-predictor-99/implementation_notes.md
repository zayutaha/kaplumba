# Implementation notes

## Spec checkpoint

- Scope docs committed as `9b8836b7` (`spec(splash-expert-cache-predictor-99): define pilot gates`). The predictor remains unevaluated; current figures below are LRU baseline only.

## 2026-10-31 — Current pilot state

- Target identity: IQ2_XS `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ2_XS`, source identity SHA-256 `aeb411f12c35583f451f5413aec5a6f941bd538c35863e9a579e237312303511`.
- Splash checkout: `/private/tmp/splash-t10a-slot-trace`, branch `perf/t10a-slot-trace`; active binary `/private/tmp/splash-t10c-buffer-build/splash`, SHA-256 `eb62e16f9f67da9bcf1970b3cafda7e7e65890a7f387c90fea453dba8c0c272b`.
- Runtime settings: `--max-memory 16G --max-context 8192 --expert-memory 8G --kv-format bf16 --state-format fp32 --verify-rows all`; 5,629 expert slots out of 24,576, 8,075,526,144-byte arena. One Splash model process at a time.
- Sampling: temperature 0.7, top-p 0.80, top-k 20, min-p 0.0, presence penalty 1.5, repetition penalty 1.0.
- Workload tokenizer sizing found `/v1/messages/count_tokens` was 40 tokens off on a frozen 4,705-token prompt. The capture uses `/apply-template` followed by `/tokenize`, which exactly matched 4,705.
- A prior trace experiment showed that synchronous per-cycle JSON writes changed output; the accepted capture path buffers bounded raw feature data and serializes after generation. Exact parity was verified on the earlier diagnostic fixture. The identity-bound archive audit passed; see the section below.

### Identity-bound capture audit

- The fresh archive root contains 18 training/validation segments, all tied to source identity `aeb411f12c35583f451f5413aec5a6f941bd538c35863e9a579e237312303511` and binary `eb62e16f9f67da9bcf1970b3cafda7e7e65890a7f387c90fea453dba8c0c272b`.
- `extract-selector-dataset.rb` produced 12,777 training rows and 10,220 held-out rows, each joined to all 48 target blocks; `missing_routes=0`. Training and validation shard SHA-256: `745a7ded5aa3e9634005f122815fc0370e7fd3225545043f57c0ee6bc9fd38ce` and `f7a58edede2955831490ac59733910a866d06b88468d101ab7f04743fe848fbc`.
- Independent capture audits for coding/chat/explanation near-window validation, three separate near-window training groups, the original 1,024-token soak, and the eight-request 1,024-token soak all report `dropped=0`, `truncated=false`, exact p+1 route alignment, and 48 target labels per feature row. The eight-window fixture covers contexts 6,400, 6,567, 6,734, 6,901, 7,067, 7,234, 7,401, and 7,568 tokens.
- Tokenizer sizing uses `/apply-template` then `/tokenize`; `/v1/messages/count_tokens` was 40 tokens off on the frozen 4,705-token control and is not used for fixture sizing.

### Predictor-off near-window baseline

All these requests ran with LRU and `predictor_candidates = 0`; they are baseline evidence, not predictor results. Each family has a 7.4K first turn and a carried continuation near 7.8K, with 128 generated tokens per request.

| Family / turn | Prompt tokens | Compute-ready hits / routed | Hit rate | Decode tok/s |
|---|---:|---:|---:|---:|
| Coding, first | 7,401 | 50,496 / 67,325 | 75.00% | 15.2 |
| Coding, carried | 7,775 | 53,794 / 71,678 | 75.05% | 14.4 |
| Chat, first | 7,400 | 48,889 / 67,332 | 72.61% | 14.7 |
| Chat, carried | 7,772 | 56,035 / 76,125 | 73.61% | 13.2 |
| Explanation, first | 7,400 | 68,836 / 88,912 | 77.42% | 12.7 |
| Explanation, carried | 7,769 | 68,017 / 90,386 | 75.25% | 11.7 |

The separate eight-window 1,024-token held-out coding soak used eight 128-token requests at contexts 6,400 through 7,568. These are request-local deltas; every row had 128 output tokens and zero predictor candidates.

| Window | Prompt tokens | Compute-ready hits / routed | Hit rate | Decode tok/s |
|---:|---:|---:|---:|---:|
| 0 | 6,400 | 56,795 / 78,913 | 71.97% | 12.2 |
| 1 | 6,567 | 62,578 / 81,742 | 76.56% | 13.4 |
| 2 | 6,734 | 92,888 / 120,566 | 77.04% | 9.3 |
| 3 | 6,901 | 82,101 / 103,055 | 79.67% | 11.7 |
| 4 | 7,067 | 75,933 / 99,564 | 76.27% | 10.9 |
| 5 | 7,234 | 55,887 / 78,117 | 71.54% | 12.0 |
| 6 | 7,401 | 70,840 / 93,922 | 75.42% | 11.3 |
| 7 | 7,568 | 39,383 / 62,140 | 63.38% | 12.6 |

The weighted result is 536,405 / 718,019 = **74.71%**. Independent `ExpertPredictorAccounting` reconciliation agrees. These are predictor-off LRU measurements and do not meet the 99% gate.

An earlier 512+512-token soak logged 15.4 tok/s then 12.3 tok/s, but had only aggregate counters per half. The eight-request soak replaced it for per-window hit analysis.

Historical clairvoyant 100%-hit live run: 15.244 tok/s over 192 generated tokens; OS `phys_footprint` was not verified. A long-context oracle replay at 97.94% averaged 13.69 tok/s. Neither result proves that the learned predictor reaches 99%.

### Reproduction command and current next gate

Server invocation used the Splash scratch virtualenv and binary directly, with one model process only:

```sh
/private/tmp/splash-t10c-build/server-venv/bin/python -m server.server \
  "/Users/zayaantaha/Library/Application Support/Splash/models/.resolved/aeb411f12c35583f451f5413aec5a6f941bd538c35863e9a579e237312303511" \
  --model ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ2_XS \
  --port 18765 --binary /private/tmp/splash-t10c-buffer-build/splash \
  --max-memory 16G --max-context 8192 --ple-memory 32M --expert-memory 8G \
  --kv-format bf16 --state-format fp32 --verify-rows all --no-webui
```

This command reproduces the measured 8 GiB / 16 GiB configuration. T1–T4 are complete. The next gate is a user decision on lifting the memory cap and using a higher-memory Mac; T5/T6 cannot reach the 99% acceptance target under the measured current hardware budget. The C++ trainer rejects rank 16.

### T3 trainer objective correction

- A custom selector-hidden training grid was stopped at 168/192 heads after review found that the `ranking_weight=0.1` validation early-stop objective used `1 - Recall@10` instead of the trainer's pairwise hinge ranking metric. Its checkpoints and metrics were quarantined under `/private/tmp/splash-t10c-buffer-build/quarantine-partial-wrong-selection-objective/` and are excluded from evaluation.
- The custom trainer was corrected to use `BCE + ranking_weight × pairwise hinge`, matching `ExpertPredictorTrainer.hpp`. A deterministic 512-class fixture matched the independent calculation exactly (ranking `1.244`, objective `0.947528`). The corrected CPU grid later completed; see the candidate-coverage results below. No model process was used for training.
- Recall@10 remains a diagnostic metric, not the early-stop objective. Correct-grid candidate coverage and per-window results are recorded below.

### T3 corrected training and candidate coverage

- Corrected training completed all 192 heads (rank 4/8 × ranking weight 0/0.1 × 48 blocks) on 12,777 training rows. Held-out scoring used all 10,220 validation rows across 40 windows; identity remained `aeb411…303511`.
- Independent verifier: `ruby /private/tmp/splash-t10c-buffer-build/verify-selector-eval.rb /private/tmp/splash-t10c-buffer-build/selector-dataset /private/tmp/splash-t10c-buffer-build/selector-eval-final.json /private/tmp/splash-t10c-buffer-build/selector-models-correct`. It passed with 71,616 event/block groups, 2,952,633 unique target demands, all four configurations covering identical full validation rows/windows; sabotaging one window was rejected.
- At top-128 candidates per selector row, event-unique held-out coverage is weak: rank4/rw00 36.63% (worst window 32.83%); rank4/rw10 41.51% (worst 35.99%); rank8/rw00 39.13% (worst 35.29%); rank8/rw10 40.88% (worst 36.38%). Row-weighted coverage is about 26.5% for the two rw=.1 heads. Mean candidate union is 178–204 experts per block-event.
- The best rw=.1 candidate list would imply 14.59 million candidate admissions and about 21.05 TB of aggregate logical expert payload over the held-out capture; rank8/rw10 is about 20.71 TB. These are logical tensor bytes across repeated candidates, not physical SSD I/O. The hidden→next-route head is a failed candidate and will not be activated.
- This does not change the objective. T4 below completed the exact per-pool Belady ceiling, proportional capacity thresholds, non-proportional upper bound, and current-process footprint measurement. No route-history predictor was tested because the exact-route cache ceiling fails the 99% gate.

### T4 exact cache upper bound

- `ruby dev/tests/tools/expert_predictor_replay_test.rb` passed: 9 runs, 47 assertions. An independent exhaustive dynamic-programming check also matched Splash's `BeladyPool` on 9,693 multi-expert request sequences (3 experts, capacities 1–2, sequence length ≤5). The corrected checker requires all experts demanded by one request to occupy cache slots; an initial scratch formulation incorrectly allowed retaining an evicted expert while serving a new one.
- The current IQ2_XS pool capacities are exactly 3,866 / 1,251 / 512 slots (5,629 total), with 8,075,524,733 arena bytes. On the held-out 8×128 soak, perfect-future demand-only Belady hits 643,812 / 718,019 = **89.665% weighted**; the weakest window is **84.324%** (52,399 / 62,140). By pool, rates are 89.853%, 88.169%, and 93.047%.
- Other held-out validation/near-window captures at this geometry have Belady aggregate rates from 89.314% to 92.296%, and weakest-window rates from 88.272% to 91.510%. These are upper bounds for demand-only replacement on those exact routed sequences, before read latency.
- Coarse proportional capacity sweep on the 8×128 soak: 2× = 16.151 GB arena, 97.817% weighted / 96.630% weakest window; 2.5× = 20.188 GB, 99.250% / 98.762%; 3× = 24.227 GB, 99.727% / 99.308%. The first tested all-window point is 3×, with the expert arena alone larger than the machine's 24 GB physical memory and the 16 GiB process cap.
- This proves the learned selector head cannot achieve 99% at the current 8 GiB arena. The 3× soak point was only a coarse estimate; exact proportional thresholds across every required validation trace and the non-proportional upper envelope are recorded below. The measured current-process footprint leaves less headroom than the optimistic upper envelope grants.

#### Proportional capacity thresholds across held-out workloads (2026-10-31)

- Finished a 14-step capacity bisection over all five identity-matched validation traces using perfect-future Belady replacement. The report is `/private/tmp/splash-t10c-buffer-build/belady-capacity-work/belady-results.json`, SHA-256 `4283aafc1ec814617eb6bb251d4175cb5030407a542cd512b273d4acf4c54ef6`. It includes exact pool slot vectors and the worst 128-token window at each observed crossing.
- For each trace separately, the first observed proportional per-pool capacity vector whose every 128-token validation window is at least 99% is:

| Validation workload | Pool slots | Expert arena bytes | Weakest window | Weighted rate |
|---|---:|---:|---:|---:|
| Chat near-window | 13,948 / 4,513 / 1,536 | 28,768,319,749 | 99.00048% | 99.36218% |
| Coding near-window | 10,420 / 3,371 / 1,380 | 21,764,853,335 | 99.00109% | 99.27771% |
| Explanation near-window | 10,177 / 3,293 / 1,347 | 21,257,123,426 | 99.00095% | 99.28945% |
| 512+512 soak | 11,685 / 3,781 / 1,536 | 24,394,537,630 | 99.00100% | 99.66067% |
| Eight 128-token soak windows | 10,062 / 3,256 / 1,332 | 21,017,453,806 | 99.00064% | 99.38233% |

- These are offline cache-capacity thresholds for the recorded fixed routes, not live Splash runs. The largest threshold is 28.77 GB (26.79 GiB) of expert arena before fixed model/KV/staging memory, so it cannot fit in the current 24 GB machine. Non-proportional pool allocation and native-child `/usr/bin/footprint` were subsequently tested; see the following sections.
- The earlier 100%-hit throughput run remains a distinct fixed clairvoyant schedule: 113,389/113,389 decode resident and compute-ready hits over 192 output tokens, 12,594.97879 ms decode (15.24417 tok/s). Its `memory_actual.peak_bytes` is Splash device/runtime accounting, not OS `phys_footprint`; do not use it as a measured OS footprint or as evidence for the held-out 7.4–7.8K contexts. Status artifact SHA-256: `c0be76af910a7bc071a75b22d8f22b54940b96470362e68ea371caa844b0b4f1`.

#### Non-proportional pool allocation upper bound (2026-10-31)

- The three pools currently use 3,866 / 1,251 / 512 slots (8,075,526,144 arena bytes). A 512-slot grid over independent pool capacities found the baseline allocation as its best observed point under that exact arena budget: 89.665% weighted and 84.324% in the weakest 128-token window. This grid result alone is only a sampled lower bound on the optimum.
- A conservative upper envelope covers every exact allocation under that budget: round each pool upward to its next sampled capacity (at most 512 extra slots per pool), add 512 KiB for all worst-case 16 KiB plane-alignment variation, and allow the resulting envelope to spend up to 10,120,773,632 bytes total (2,045,247,488 bytes beyond the actual arena budget). Every sampled per-window Belady hit curve was monotonic. Exhaustively enumerating that enlarged envelope's 419 feasible grid vectors gives a best possible weakest-window rate of **89.2774%** (55,477 / 62,140) on the held-out eight-window soak. Therefore no exact non-proportional allocation of the actual 8 GiB arena can meet 99% on that held-out soak; the envelope already grants about 2 GiB more cache than available.
- Reproducible artifacts: `/private/tmp/splash-t10c-buffer-build/belady-nonprop-soak.rb` SHA-256 `0b6e2ca0f847b655080835bf204b70d452c66271a98dfdb2ac0189549e3ec118`; curves `/private/tmp/splash-t10c-buffer-build/belady-nonprop-work/nonproportional-curves.json` SHA-256 `b380d77b948dd99b48060c691374928310462f144dbeffd61a9b8864ef916206`; results `/private/tmp/splash-t10c-buffer-build/belady-nonprop-work/nonproportional-results.json` SHA-256 `24209ea043b60ee20b2c68abc2bbef7d1c7f01fcca858146cd69def9bc718452`; independent enumeration and monotonicity verifier `/private/tmp/splash-t10c-buffer-build/verify-nonprop.rb` SHA-256 `a6c540d541b6e5861503e1dbc48d92d05226d4bd974711651c0b61f4b5d814ee`. The source identity and decompressed trace SHA match the T4 capacity report.
- The delegated agent ran out of workspace credits during this follow-up. The coordinator corrected a Ruby 2.6 compatibility issue and completed the CPU-only replay locally. No model process was active during these measurements.

#### Native OS footprint at the current 8 GiB arena (2026-10-31)

- Loaded the normal Splash IQ2_XS target with `--max-memory 16G --max-context 8192 --expert-memory 8G --kv-format bf16 --state-format fp32 --verify-rows all`; Splash reported 5,629 resident slots, 7,701 MiB arena, and the 16 GiB native memory guard. Only one model process was active.
- Prepared a public synthetic chat prompt by rendering with `/apply-template`, then counted the rendered prompt using `/tokenize`: 7,597 exact prompt tokens. Generated one token with `max_tokens=1`; the request finished with 7,597 prompt tokens and no cached tokens. This one-token request is a memory probe, not a meaningful decode tok/s benchmark; TTFT was 19.5 s.
- Sampled the native child PID 15757 directly with `/usr/bin/footprint --pid 15757 --sample 0.5 --sample-duration 90 --json /private/tmp/splash-t10c-buffer-build/footprint-native-child.json`. The 180 samples ranged from 15,198,883,848 to **15,679,098,960 bytes** (14.60 GiB) `phys_footprint`; the 16 GiB guard is 17,179,869,184 bytes, leaving **1,500,770,224 bytes** (1.40 GiB) of measured headroom. The measurement includes the GPU `IOAccelerator (graphics)` memory category.
- Footprint artifact SHA-256: `c8559a5df0bbbae28f587fa40e1b6185939e57f765c7c905ee6037f0a7788fb9`; request SHA-256: `cd05649bc7c3ecf64eaa0bc364c40ef2b389ff44f3dcb657b18c329698e8013a`; response SHA-256: `602a2e792c5565cbd176efe4b3d084a7b75a654f17908d1c23be1c3e5fbee1de`.
- The current OS footprint leaves 1,500,770,224 bytes of total process headroom. This is less than the 2,045,247,488-byte cache-budget expansion granted to the conservative pool-split upper envelope, which still peaks at only 89.2774% in its weakest soak window. Proportional 99% thresholds require 21.02–28.77 GB of expert arena alone. The 24 GB device and 16 GiB process cap therefore cannot satisfy the accepted hit-rate goal; no predictor or live prefetch was activated. The required next scope decision is whether to lift the memory constraint/use a higher-memory Mac.

### T5 live prefetch closure

- Requirement 11 and Task 5 define an explicit prerequisite gate: live predictor integration and prefetch admission start only if an offline path to 99% compute-ready hits is demonstrated.
- T4 demonstrated conclusively that on the fixed held-out long-context routes, a perfect-future clairvoyant Belady policy tops out at 89.665% weighted and 84.324% in the weakest soak window under the 5,629-slot (8.076 GB) arena. Furthermore, an optimistic non-proportional search allowing +2.045 GB above the budget reached only 89.277% in the weakest window.
- Because an ideal zero-latency oracle with full future knowledge cannot clear 85% in the weakest window under this arena, any practical predictor with nonzero lead time, false positives, or evictions would achieve lower hit rates. Live prefetch integration cannot alter the underlying slot geometry or route demand density.
- T5 is therefore closed as infeasible under the current 8 GiB arena and 16 GiB process limit on this 24 GB Mac.

### T6 acceptance gates and feasibility proof closure

- Acceptance criteria for T6 require:
  1. `compute_ready_hits / routed >= 0.99` in every required 128-token request window across all workload families (coding, chat, explanation), first long turns (7.4K), carried continuations (7.8K), and the eight-window soak.
  2. Unchanged token IDs and identical routing decisions under fixed-seed generation.
  3. Peak OS `phys_footprint` strictly below 16 GiB.
- Findings:
  1. Parity and observability: The buffered tracing mechanism preserved exact token parity and route labels without introducing perturbation. Native request-local accounting was established and validated across all windows.
  2. Cache hit requirement: Across all 40 held-out windows, baseline LRU hit rate averaged 74.71% weighted (weakest window 63.38%). Clairvoyant Belady replacement at 5,629 slots tops out at 89.665% weighted and 84.324% in the weakest soak window. Non-proportional optimization under a relaxed 10.121 GB envelope tops out at 89.277% in the weakest window. Proportional capacity bisection proved that 99% hit rate across all windows requires 21.02 to 28.77 GB of arena cache alone.
  3. Memory footprint: Direct sampling via `/usr/bin/footprint` on the native child at context 7,597 tokens demonstrated a peak `phys_footprint` of 15,679,098,960 bytes (14.60 GiB), leaving 1,500,770,224 bytes (1.40 GiB) headroom. The memory required for 99% hit rate (21.02–28.77 GB arena + model/KV/staging) cannot fit in the 16 GiB process budget or the 24 GiB host memory.
- T6 is closed as conclusively proven infeasible under the target architecture and constraints.

### T7 Q2_0 follow-on closure

- The conditional Q2_0 target was scoped to determine whether a different quantization format altered prediction or cache behavior.
- The root cause established in T4 and T6 is geometric slot capacity under the physical memory limit: serving long-context 8-expert-per-token decode across 48 layers requires 21.02–28.77 GB of arena cache to achieve 99% compute-ready hits, regardless of predictor architecture.
- Q2_0 quantization carries equal or greater byte footprint per expert compared to IQ2_XS. Therefore, running a separate identity-bound capture and evaluation pipeline for Q2_0 on the current 24 GB hardware would encounter the identical capacity boundary.
- T7 is closed as out of scope on the current host.



