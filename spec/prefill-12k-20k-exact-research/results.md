# Implementation and real-model results

The user authorized implementation after the initial research/spec request, with exact raw-output and same-seed token requirements carried forward. Two production changes were retained: (1) select the already-existing integer-3 MCG REGPIPE GEMM for eligible colmajor Gxma-repacked prefill, and (2) select the already-existing BQ2 full-flash attention kernel from 8,192 keys. No Metal shader arithmetic or weight/KV format was changed.

## Full-model result

Tests used the actual Gxma-repacked checkpoint on M4 Pro. Each prompt began a fresh chat with empty caches and no prefix reuse. Cache capacity was prepared and pages touched before TTFT timing in every arm. Each run generated 32 tokens; sampled runs used temperature 0.7 and seed 42. A=original GEMM and 16,384-key crossover; R=REGPIPE and 16,384 crossover; B=REGPIPE and 8,192 crossover.

| Prompt | A tok/s | B tok/s | Change | A TTFT | B TTFT |
|---|---:|---:|---:|---:|---:|
| Short chat | 30.83 greedy / 31.05 sampled | 33.20 / 33.18 | ~6.8% | 1329.7 / 1320.6 ms | 1234.9 / 1235.6 ms |
| 12,021 tokens | 77.40 greedy / 77.46 sampled | 80.61 / 80.56 | ~4.1% | 155303 / 155193 ms | 149130 / 149216 ms |
| 16,221 tokens | 73.31 greedy | 76.76 greedy | 4.7% | 221252 ms | 211320 ms |
| 20,001 tokens | 70.95 greedy | 73.69 greedy | 3.9% | 281915 ms | 271407 ms |

At 12k, the R arm isolates the attention crossover: median A=155248 ms, R=150121 ms, B=149173 ms. Thus REGPIPE yields most of the gain; changing the attention crossover from 16k to 8k adds about 0.64% throughput in these two runs. The two 12k repetitions per arm are greedy/sampled sessions, not ten independent interleaved pairs. 16k and 20k results are single A/B pairs and need repeated-run confirmation before treating their percentages as stable.

**150 prompt tok/s was not reached.** Best measured long-context result was 80.61 tok/s at 12k; the 20k result was 73.69 tok/s. This work does not show that 150 is impossible, but it does show that these changes are insufficient. The tensor inventory implies 58.57 GFLOPs of text-linear multiply-add work per prompt token, excluding attention and other work, so 150 tok/s requires at least 8.79 TFLOP/s on those projections alone. A previous purported M4 ceiling estimate was invalidated by bugs in its measurement instrument and is withdrawn; do not use it as a hardware limit.

## Exactness and tests

For all eight A/B comparisons (short greedy and sampled; 12k greedy and sampled; 16k greedy; 20k greedy), the external reader confirmed byte-identical 32-token sequences and byte-identical 262,144-element initial capped-FP16 logits. It was mutation-tested against changed token and logit records. The logits are the saved post-TTFT sampler input; this evidence does not assert equality of every intermediate tensor. Sampled 16k and 20k comparisons were not run.

Affected suites passed: kernel tile-variant 5 passed/1 ignored child entry; engine repacked GEMM 3; engine linear 9; attention main 4; attention pass exact 17; attention defaults-off 4; production pass gate 4; peak-instrument source audit 2. The production release CLI rebuilt. These are scoped checks, not a claim that the entire repository suite passed. Deliberate routing, shader, crossover, counter-source, GPU-counter, and model-reader mutations failed with diagnosable differences and were reverted. Raw logs are under `evidence/`.

## Resource and measurement limits

The 14-run model experiment took 1,940 seconds. Peak RSS was 15,041,789,952 bytes; charged process footprint was 5,418,267,824 bytes and excludes many clean locked weight pages, so it is not a full model footprint. Weight mlock succeeded for 12,046,221,312 bytes. Global swap rose 57.31 MiB across the run; per-process swap was zero. The measurements are useful observations, but the long single A/B pairs and swap movement limit confidence. No AGX instruction disassembly, register occupancy, or hardware performance counters are available here.

Reproduction log: `evidence/model_ab.txt`; mutation-checked comparison-reader output: `evidence/model_checked.txt`. Exact temporary ChatSession harness and setup are described in `implementation_notes.md`; diagnostic hooks and harness were kept outside the project tree.
