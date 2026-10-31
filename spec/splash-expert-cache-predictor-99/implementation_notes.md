# Implementation notes

## Spec checkpoint

- Scope docs committed as `9b8836b7` (`spec(splash-expert-cache-predictor-99): define pilot gates`). The predictor remains unevaluated; current figures below are LRU baseline only.

## 2026-10-31 — Current pilot state

- Target identity: IQ2_XS `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ2_XS`, source identity SHA-256 `aeb411f12c35583f451f5413aec5a6f941bd538c35863e9a579e237312303511`.
- Splash checkout: `/private/tmp/splash-t10a-slot-trace`, branch `perf/t10a-slot-trace`; active binary `/private/tmp/splash-t10c-buffer-build/splash`, SHA-256 `eb62e16f9f67da9bcf1970b3cafda7e7e65890a7f387c90fea453dba8c0c272b`.
- Runtime settings: `--max-memory 16G --max-context 8192 --expert-memory 8G --kv-format bf16 --state-format fp32 --verify-rows all`; 5,629 expert slots out of 24,576, 8,075,526,144-byte arena. One Splash model process at a time.
- Sampling: temperature 0.7, top-p 0.80, top-k 20, min-p 0.0, presence penalty 1.5, repetition penalty 1.0.
- Workload tokenizer sizing found `/v1/messages/count_tokens` was 40 tokens off on a frozen 4,705-token prompt. The capture uses `/apply-template` followed by `/tokenize`, which exactly matched 4,705.
- A prior trace experiment showed that synchronous per-cycle JSON writes changed output; the accepted capture path buffers bounded raw feature data and serializes after generation. Exact parity was verified on the earlier diagnostic fixture. Current identity-bound trace archives still need their final audit.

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

### Commands and current next step

Server invocation used the Splash scratch virtualenv and binary directly, with one model process only:

```sh
/private/tmp/splash-t10c-build/server-venv/bin/python -m server.server \
  "/Users/zayaantaha/Library/Application Support/Splash/models/.resolved/aeb411f12c35583f451f5413aec5a6f941bd538c35863e9a579e237312303511" \
  --model ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ2_XS \
  --port 18765 --binary /private/tmp/splash-t10c-buffer-build/splash \
  --max-memory 16G --max-context 8192 --ple-memory 32M --expert-memory 8G \
  --kv-format bf16 --state-format fp32 --verify-rows all --no-webui
```

Next: finish offline candidate training and per-window coverage/replay, then test actual predictor admission if the result supports a credible 99% path. The C++ trainer rejects rank 16.

### T3 trainer objective correction

- A custom selector-hidden training grid was stopped at 168/192 heads after review found that the `ranking_weight=0.1` validation early-stop objective used `1 - Recall@10` instead of the trainer's pairwise hinge ranking metric. Its checkpoints and metrics were quarantined under `/private/tmp/splash-t10c-buffer-build/quarantine-partial-wrong-selection-objective/` and are excluded from evaluation.
- The custom trainer was corrected to use `BCE + ranking_weight × pairwise hinge`, matching `ExpertPredictorTrainer.hpp`. A deterministic 512-class fixture matched the independent calculation exactly (ranking `1.244`, objective `0.947528`). The corrected CPU grid later completed; see the candidate-coverage results below. No model process was used for training.
- Recall@10 remains a diagnostic metric, not the early-stop objective. Correct-grid candidate coverage and per-window results are not available yet.

### T3 corrected training and candidate coverage

- Corrected training completed all 192 heads (rank 4/8 × ranking weight 0/0.1 × 48 blocks) on 12,777 training rows. Held-out scoring used all 10,220 validation rows across 40 windows; identity remained `aeb411…303511`.
- Independent verifier: `ruby /private/tmp/splash-t10c-buffer-build/verify-selector-eval.rb /private/tmp/splash-t10c-buffer-build/selector-dataset /private/tmp/splash-t10c-buffer-build/selector-eval-final.json /private/tmp/splash-t10c-buffer-build/selector-models-correct`. It passed with 71,616 event/block groups, 2,952,633 unique target demands, all four configurations covering identical full validation rows/windows; sabotaging one window was rejected.
- At top-128 candidates per selector row, event-unique held-out coverage is weak: rank4/rw00 36.63% (worst window 32.83%); rank4/rw10 41.51% (worst 35.99%); rank8/rw00 39.13% (worst 35.29%); rank8/rw10 40.88% (worst 36.38%). Row-weighted coverage is about 26.5% for the two rw=.1 heads. Mean candidate union is 178–204 experts per block-event.
- The best rw=.1 candidate list would imply 14.59 million candidate admissions and about 21.05 TB of aggregate logical expert payload over the held-out capture; rank8/rw10 is about 20.71 TB. These are logical tensor bytes across repeated candidates, not physical SSD I/O. The hidden→next-route head is a failed candidate and will not be activated.
- This does not change the objective. Next determine the exact per-pool Belady ceiling at 5,629 slots, then test route-history predictors if the ceiling permits 99%; measure the minimum slot/byte capacity needed otherwise.

### T4 exact cache upper bound

- `ruby dev/tests/tools/expert_predictor_replay_test.rb` passed: 9 runs, 47 assertions. An independent exhaustive dynamic-programming check also matched Splash's `BeladyPool` on 9,693 multi-expert request sequences (3 experts, capacities 1–2, sequence length ≤5). The corrected checker requires all experts demanded by one request to occupy cache slots; an initial scratch formulation incorrectly allowed retaining an evicted expert while serving a new one.
- The current IQ2_XS pool capacities are exactly 3,866 / 1,251 / 512 slots (5,629 total), with 8,075,524,733 arena bytes. On the held-out 8×128 soak, perfect-future demand-only Belady hits 643,812 / 718,019 = **89.665% weighted**; the weakest window is **84.324%** (52,399 / 62,140). By pool, rates are 89.853%, 88.169%, and 93.047%.
- Other held-out validation/near-window captures at this geometry have Belady aggregate rates from 89.314% to 92.296%, and weakest-window rates from 88.272% to 91.510%. These are upper bounds for demand-only replacement on those exact routed sequences, before read latency.
- Coarse proportional capacity sweep on the 8×128 soak: 2× = 16.151 GB arena, 97.817% weighted / 96.630% weakest window; 2.5× = 20.188 GB, 99.250% / 98.762%; 3× = 24.227 GB, 99.727% / 99.308%. The first tested all-window point is 3×, with the expert arena alone larger than the machine's 24 GB physical memory and the 16 GiB process cap.
- This proves the learned selector head cannot achieve 99% at the current 8 GiB arena. The 3× point is only a coarse lower bound for the soak, not a measured model run; exact crossings across every required window and the maximum feasible cache under measured non-cache footprint are still being computed. Small temporal baselines are also in progress.
