# Chat decode profiling

User authorized actual-chat profiling and a controlled baseline after reporting no speedup. No model was loaded in this pass: `scripts/gpuq status` reported 0.9 GiB unused, then 0.3 GiB, with no live model lock. Both are below the repository's 14 GiB gate. Asked user to free memory; do not kill their processes or bypass the gate.

The user subsequently explicitly instructed “just force load it”, authorizing this run despite the memory warning. Retained single-model locking and recorded swap before/after. The first model run loaded in 2166 ms with all eligible pages locked; memory warning alone did not predict a load failure. Completed results follow below.

## Source findings

- `crates/engine/src/chat.rs:408`: default temperature 1, top-k 64, top-p 0.95 selects device sampling and pipelined decode unless `KAPLUMBA_NO_PIPELINE` is present. No missing GPU sampling implementation was found in the ordinary chat branch.
- `crates/engine/src/model.rs:4454`: GPU decode profiling and either decode-profile mode force synchronization and disable deferred sparse embedding. Profiled throughput is not production throughput, even in `step` mode.
- `crates/engine/src/model.rs:4467` overrides the general decode dispatch limit for deferred sparse steps. `crates/kernels/src/encoder.rs:228` currently defines this limit as **100**, not the 350 asserted by the earlier spec. Changing `KAPLUMBA_DECODE_MAX_DISPATCHES_PER_BUFFER` does not change this steady-state path. No inference that 100 is slower is supported yet.
- `crates/engine/src/chat.rs:509` exposes existing `KAPLUMBA_TOKEN_TIMING` encode/wait observations without enabling the synchronized GPU profiler. It still adds logging overhead; bracket it with uninstrumented runs. Encode and wait overlap with other work and must not simply be added as independent GPU costs.
- `crates/cli/src/paste.rs`: piped lines are separate turns, so redirected input exercises real ChatSession routing reproducibly.

## Frozen workload and commands

Use `chat-profile-input.txt`, three turns capped at 256 output tokens each. Record early EOS and actual counts; compare identical output/token sequences, not only equal caps. Defaults are explicitly fixed below. Run greedy separately with temperature 0 if sampling outputs diverge. This short-context workload does not satisfy long-context acceptance.

Before **each** invocation: `scripts/gpuq status`; only proceed with at least 14 GiB unused and no competing model. Exit 75 means defer. Build once before measurements; hash the resulting binary and checkpoint shards before accepting a baseline. Keep the same binary for all instrumentation comparisons.

```sh
cargo build --release -p kaplumba-cli
scripts/gpuq status
scripts/gpuq try -- /usr/bin/time -l ./target/release/kaplumba \
  --model "$HOME/.kaplumba/models/Gxma-repacked" --chat \
  --seed 7 --temperature 1 --top-k 64 --top-p 0.95 --max-new-tokens 256 \
  < spec/decode-five-paths/evidence/chat-profile-input.txt > /tmp/kaplumba-chat-A1.log 2>&1
```

Interleave A1, token-timing T, A2, kernel attribution K, A3. T uses `env KAPLUMBA_TOKEN_TIMING=1` before the binary. K uses **both** `KAPLUMBA_GPU_PROFILE=1 KAPLUMBA_GPU_PROFILE_DECODE=1`, first fixture line only and a 32-token cap to bound profiler overhead. Source audit corrected the initial proposed `KAPLUMBA_DECODE_PROFILE=kernel` command: that accumulator instruments the nonpipelined forward entry, while ordinary chat calls `forward_step_pipelined`; the two GPU flags enable its actual profiler. Keep profiler flags absent from A; record inherited `KAPLUMBA_*` overrides before running. Automatic chat additionally requires a terminal stdin (`main.rs`); simply dropping `--chat` with redirected input would measure one-shot generation, not automatic chat. Record per-turn/session tok/s, TTFT, generated count, physical footprint from time, and swap before/after. Report medians and min/max across replicates; qualify runs affected by paging or changed output lengths.

Only after attribution, choose one intervention and interleave reference/candidate runs. The synchronized kernel table supplies relative attribution hypotheses; require production-path timing to confirm any gain. The following measurements establish the current baseline and attribution, not an optimization gain.

## Preparation fingerprints

- Source HEAD: `8de196f`; existing release binary SHA-256: `df5da2f1d0d157caf1b6d0855a2db8d6c35ffcfbaf567d15b9b81a62b6b26fe9`. Rebuild/hash before baseline to establish source correspondence.
- Checkpoint config SHA-256: `2c1166d457ce92b770217f0dc3ac0e4f5f163dbcafa8b2d7831ed847871e9627`.
- Generation config SHA-256: `ac8409fab7a6b0cfbbaad252ac672c1e543f1ffe51093b1fceafc50826efc607`.
- Full shard/config/tokenizer and rebuilt binary hashes are saved in `chat-profile-runs/sha256.txt`. Hashing was performed after inference runs to avoid bandwidth interference. No inherited `KAPLUMBA_*` variables were present. No runtime source changed.

## Completed measurements

Raw stdout/stderr, swap snapshots and aggregation are retained in `chat-profile-runs/`. Execution order: A1 → T → A2 → K → A3 → automatic-chat smoke. All exited successfully; only one model ran at a time.

| Run | Generated tokens | Turn 1 / 2 / 3 tok/s | Session tok/s |
|---|---:|---|---:|
| A1, uninstrumented | 768 | 14.45 / 14.26 / 14.17 | 14.29 |
| T, token timing | 768 | 14.50 / 14.38 / 14.27 | 14.38 |
| A2, uninstrumented | 768 | 14.53 / 14.37 / 14.29 | 14.40 |
| K, synchronized kernel profile | 32 | 13.11 | 13.11 |
| A3, uninstrumented | 768 | 14.64 / 14.43 / 14.36 | 14.47 |

Uninstrumented session median **14.40 tok/s**, min/max **14.29–14.47** (1.25% range relative to median). All three sessions produced identical normalized generated text (SHA-256 `58e851339e3d814b718fe902fb42f75fca4bfc8d8ad9baa0c6c811b8f5857bd8`), 93 prefill and 768 generated tokens, ending at 858 context tokens. This checks output text reproducibility, not token-level or distributional equivalence of an optimization. Per-turn TTFT was 591–644 ms. No new performance gain is established by the small upward drift.

T had 741 observations after excluding steps 1–8 per turn. Median host encoding **1.89 ms**, subsequent wait **66.96 ms**. Encoding overlaps prior GPU execution; the wait is the remaining time, not an independent GPU-cost sum. Logging rate (14.38) lies inside the baseline range. These observations point away from host encoding as the dominant cost.

K produced 31 decode tables after load warmup and prefill. Excluding its first eight decode tables leaves 23 samples; mean summed GPU own time **68.893 ms/token**, mean GPU span **76.679 ms/token**. All measured decode tables report 606 boundaries and 606 ingested stamps. The additional boundaries and synchronous sparse embedding distort execution; treat shares as attribution, not exact production costs.

| Operation group | Mean GPU own ms/token | Share |
|---|---:|---:|
| Fused MLP gate/up/GELU | 26.287 | 38.16% |
| MLP down projection | 13.475 | 19.56% |
| Fused QKV projection | 9.237 | 13.41% |
| Attention output projection | 7.086 | 10.29% |
| Vocabulary projection | 4.056 | 5.89% |
| Attention | 2.247 | 3.26% |
| Other QK projection group | 2.087 | 3.03% |
| Device sampling | 0.305 | 0.44% |

MLP gate/up + down totals **39.762 ms / 57.72%** of profiled GPU own time. Prioritize exact MLP projection scheduling/data access for T2b, starting with gate/up (5376 input, 21504 output, 60 layers). Inspect existing candidate selectors before adding code. Sampling and host encoding are too small to plausibly supply the required gain alone. These timings do not distinguish ALU limits from memory bandwidth limits; occupancy/counters and an A/B candidate are still needed.

At 14.40 tok/s, mean session time is about 69.44 ms/token. A 22 tok/s target allows 45.45 ms/token: roughly 24 ms/token must be removed. The profile does not establish a way to achieve that saving; no forecast of 22 tok/s is justified.

Automatic chat was separately exercised with a PTY stdin and no `--chat`, one first-fixture turn capped at 32 tokens: entered the same chat interface, generated 32 tokens, exited normally. Its 15.10 tok/s is a short smoke result, excluded from baseline statistics.

## Memory observations and limits

System swap usage was 1892.88 MiB before A1 and remained unchanged through T, then decreased to 1860.88 MiB by the end of A2 and remained there through A3. No swap growth was observed. The process `time -l` reports zero swaps; its page-fault totals include loading and cannot isolate decode faults.

Baseline maximum resident set sizes were 13,354,123,264 / 13,355,663,360 / 13,362,282,496 bytes. The same `time -l` reports peak memory footprints of only 1,244,245,512 / 1,241,312,872 / 1,244,130,920 bytes. Preserve both raw fields: this unexpectedly small footprint is inconsistent with using it as a total weight-residency measure here. Do not claim a 1.2 GB model or memory-budget acceptance from it; accounting requires separate investigation.

No paired pre-T4d build was measured, so residency benefit remains unknown. The initial attribution pass had not yet run a candidate kernel or long-context workload; T0 full acceptance, T4c and T6 remain open. T2b measurements follow.

## T2b indexed quad MLP load A/B

Integrated candidate A/B used the frozen three-turn `--chat` input above (93 prefill and 768 generated tokens, three 256-token caps), seed 7, temperature 1, top-k 64, top-p 0.95. Runs alternated A1/B1 through A5/B5. A is the pre-change release binary (SHA-256 in `indexed-quad-runs/sha256.txt`); B is the release binary containing only the indexed quad load source change. Checkpoint and input were unchanged. All ten runs exited successfully and locked all eligible model pages. Top-unused memory was 1.0–1.7 GiB; system swap was 1773 MiB before and 1765 MiB after, with no growth during the series. Model-load time was excluded from decode tok/s.

| Pair | A baseline tok/s | B candidate tok/s | B gain |
|---|---:|---:|---:|
| 1 | 14.24 | 14.58 | 2.39% |
| 2 | 14.37 | 14.59 | 1.53% |
| 3 | 14.34 | 14.50 | 1.12% |
| 4 | 14.21 | 14.49 | 1.97% |
| 5 | 14.36 | 14.55 | 1.32% |

Baseline median was **14.34 tok/s** (14.21–14.37); candidate median was **14.55 tok/s** (14.49–14.59), a **1.46% median-to-median increase**. Candidate won all five pairs; median paired gain was 1.53%. Each corresponding pair produced identical visible generated text and token counts. The focused live-kernel test separately found bitwise-identical raw FP32 gate/up projections at K=16/256/592; it failed with a deliberately incorrect neighbor lane. These measurements support a small decode improvement, not the 22 tok/s target. Low available memory and the short-context fixture limit generalization; this is not long-context acceptance. Full stdout/time logs are retained in `indexed-quad-runs/`.
