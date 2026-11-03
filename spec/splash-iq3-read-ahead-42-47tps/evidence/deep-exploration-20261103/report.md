# Deeper exploration of read reduction and draft feasibility

2026-11-03. This is diagnostic research under the user's instruction to explore without seeking separate approval. It uses the existing pinned IQ3_S target and T3 traces. No product/runtime behavior was changed, no speedup is claimed, and the 50 tok/s target remains unproven. Results on request 2 are held-out by prompt but share the original capture process and cache history.

## Cache-capacity sweep with perfect future knowledge

`oracle-capacity-sweep.rb` replays request 1's exact routed access order and the original five streamed per-layout pools. It scales the capacities of those pools equally, leaves the two 512-slot singleton pools fixed, uses exact aligned arena bytes (`IQ3LayoutBytes::Calculator`) and exact native expert payload bytes, gives free initial fills and uses farthest-next-use replacement with perfect future knowledge. It ignores leases, extra holding buffers, prefetch pollution, scheduler timing, device amplification and changes to token/routing sequence. Implied tok/s assumes every modeled payload byte must be read from SSD at the separately measured 3.35 GB/s and is not a live or universal upper bound.

| Streamed-pool scale | Exact arena GB | Oracle payload GB / 1,024 outputs | MB/output | Conditional SSD-only tok/s |
|---:|---:|---:|---:|---:|
| 1.0 | 9.426 | 123.310 | 120.420 | 27.82 |
| 1.1 | 10.124 | 109.048 | 106.492 | 31.46 |
| 1.2 | 10.820 | 96.777 | 94.509 | 35.45 |
| 1.3 | 11.518 | 85.891 | 83.878 | 39.94 |
| 1.4 | 12.215 | 76.704 | 74.907 | 44.72 |
| 1.5 | 12.916 | 68.572 | 66.965 | 50.03 |

At 1.5x, arena growth is 3.490 GB before any new staging, metadata or transient cost. The model's guard and 8k footprint gate have not admitted this allocation; the conditional 50.03 leaves no time or byte margin for any other cost. At 1.4x, the 2.789 GB arena growth is still not physically approved. The old phase-peak run does not establish the decode-only available memory; do not add inferred transient releases or treat status headroom as proven admission.

The same geometry shows 4,385 slots contain 9,131,648,000 bytes of native GGUF payload versus 9,425,928,192 bytes of repacked arena, a theoretical 294,280,192 B (3.12%) difference. A source-format cache or on-demand repack would need new kernels, correct leases and a live speed/footprint test; this arithmetic is not measured reclaim.

## Held-out router predictors

Input is the validated `../t3-traces/run1/pairs.jsonl.gz`: 52,800 active training/development rows from request 1 and 14,344 held-out active rows from request 2, over 44 demand blocks. `extract-router-training.rb` records causal previous-block scores and target route labels. First-request cycles below 400 train; later cycles select settings; request 2 is never used for fitting or hyperparameter selection. The target model and routing are unchanged.

`router-ridge.cpp` fits 512x512 regularized linear maps with training-only mean/variance and development-only regularization choice. `router-prior.cpp` tunes a per-expert historical route-frequency prior on the development split. `router-residual.cpp` uses the existing Splash rank-8 residual trainer with fixed seed, ranking weight 0.1 and five epochs. Compared with raw earlier-router scores, the first 10 ranked experts match 66.04% of held-out target routes for the raw scorer, 56.99% for ridge, 68.72% for the simple prior and 70.24% for the residual. These are row-wise routed experts, including hits; they are not cache-miss recall or speed.

`cold-byte-full-snapshot.rb` then replays held-out paired scores with slot/in-flight snapshots at feature timestamps and uses the pinned per-pool native quantized payload sizes. It pre-indexes eventual miss keys for **measurement only** to ensure the snapshot covers all candidate and noncandidate misses; no future label is supplied to a predictor. It excludes resident and inflight keys at the feature timestamp. This is an optimistic source-payload replay: no scheduler, new cache evictions, read deadlines, I/O amplification, model overhead or physical-device throughput is simulated. The target-payload denominator is 58.727 GB for each scorer.

| Predictor | Per-row top k | Actionable cold-payload recall | Candidate payload precision | Proposed / matched GB |
|---|---:|---:|---:|---:|
| Raw | 4 | 28.55% | 70.51% | 23.781 / 16.769 |
| Prior | 4 | 25.60% | 81.92% | 18.352 / 15.035 |
| Residual rank 8 | 4 | 28.69% | 79.51% | 21.187 / 16.846 |
| Raw | 10 | 61.44% | 46.72% | 77.238 / 36.083 |
| Prior | 10 | 58.03% | 57.31% | 59.466 / 34.079 |
| Residual rank 8 | 10 | 63.53% | 54.07% | 69.009 / 37.312 |

The rank-8 candidate's top-four recall is approximately unchanged with 10.9% fewer candidate source bytes on this held-out prompt. Its top-ten matched payload is higher with 10.7% fewer candidate bytes. This is a useful offline signal, not a live gain; it is far short of the approximately 76% total physical-byte reduction needed at 50 tok/s if the observed SSD rate and bytes/output persist. The original per-layout candidate source-size derivation from `iq3_cold_byte_transfer.rb` left 34–45% of candidate keys without a size on this capture; results in the table instead use exact native payload by pool, not unknown-as-zero or physical bytes. Lead time between predictor feature and demand route in heavily instrumented request 2: 6,116 paired events, p10 2.751 ms, p50 6.714 ms, p90 15.911 ms; these are not production-ready deadlines.

### Replay issue discovered and sensitivity probe

The original `spec/splash-iq3-expert-prefetch-50tps/tools/iq3_cold_byte_transfer.rb` snapshots residency/in-flight state only for predicted or history candidates, then also uses that partial snapshot to classify all later miss keys. A miss not in the candidate list that was resident at feature time and evicted before demand is counted as actionable, overstating its denominator. The diagnostic copy pre-indexes miss keys solely to measure their *prior* residency and includes them in the snapshot. The predictor still sees only past features and trained weights. `test-cold-snapshot.rb` creates a noncandidate expert resident at feature time and evicted before demand; it reports one actionable miss. Removing the added future-miss snapshot failed with `expected one actionable miss, got 2`; restored copy passed. This confirms the fixture's sensitivity to that failure, not exhaustive replay correctness. The old tool is not modified here; do not use its actionable-denominator claims unqualified.

## Draft alternatives and local MoE weight mass

`dflash-tree-counterfactual.rb` learns draft-candidate rank frequencies from request 1 cycles <400, then selects prefix trees without reading evaluation target tokens. At original anchors in held-out request 2, average ground-truth path length was 2.441 tokens for the recorded full single draft path and 2.515 / 2.794 / 3.000 / 3.235 for 8 / 16 / 32 / 64 total tree nodes. This teacher-forces the true continuation for scoring and uses a per-position independent-rank approximation. It is not executable tree verification and does not model GDN branch state, changes to future draft contexts, scratch memory, additional routed experts, SSD bytes, sampled exactness, or live speed.

`cached-draft-mass.rb` reconstructs per-block ready expert bitmaps from slot claims/publications at the target's original route-begin events. Blocks 21 and 47 are fully resident singleton pools and are initialized resident. For active verified rows in requests 1/2, resident routed experts carried on average 75.21% / 78.00% of the normalized routed router weight; median 82.46% / 85.45%, p10 38.41% / 42.70%, with the highest-weight routed expert resident in 80.30% / 82.73% of rows. Router weight mass is not output-vector error, token agreement, end-to-end draft quality or speed; missing experts can have disproportionately large or canceling outputs. The snapshot reconstruction is exploratory, does not model source-ready staging, and has not been checked against a live cached-only draft. This motivates a draft-only local-output-error probe; exact target computation and all emitted tokens would remain unchanged.

Simple bit-plane shuffle followed by zlib on eight sampled expert tensors retained 96.2–100.1% of the original bytes, not a useful 4x compression in this small nonrepresentative sample. See `gguf-bitplane-sample.rb`; it cannot rule out specialized lossless compression.

## Reproduction and retained artifacts

- Inputs: T3's validated `pairs.jsonl.gz`, `slots.jsonl.gz`, `routes.jsonl.gz`, `decode.jsonl.gz` and `baseline-no-trace/status-after-1.json`; do not use traces from a different quantization or model.
- `extract-router-training.rb PAIRS_GZ NEW_TEMP_DIR` creates bounded per-head training binaries. Compile `router-prior.cpp` with `clang++ -O3 -std=c++17`; compile `router-ridge.cpp` with `-framework Accelerate`; compile `router-residual.cpp` with `-I /private/tmp/splash-read-ahead-42-47/dev`. Run each executable with the temporary directory. Train/selection logs and corrected cold-replay JSONs are kept here. The ridge, prior and residual held-out prediction binaries respectively SHA-256 `c23f9ab91409767334ff433f0741a227ec4f48d105220622dc8e87a39bd0397a`, `5c0c39e403ea0ecfba8bcece7fb030caa41b3e911068be7753c51a01b4789f30`, `8e48bc2b61d203694e124ad16fc69d11eee2f1ce9bf98381bdb55c02ed535ff0`.
- `router-export-heldout.rb` and the prior/residual variants produce paired files with score bits replaced for the respective scorer. `ruby cold-byte-full-snapshot.rb PAIRS_GZ SLOTS_GZ --top-k 1,2,4,8,10` writes the source-payload replay. The optional `COLD_REPLAY` environment variable in `test-cold-snapshot.rb` points at a diagnostic replay variant for failure probes.
- `ruby oracle-capacity-sweep.rb SLOTS_GZ BASELINE_STATUS_JSON` and `ruby cached-draft-mass.rb SLOTS_GZ ROUTES_GZ` reproduce the two independent trace analyses. No model instance is needed.
- Related work: [DraftExpert](https://arxiv.org/abs/2607.24434) explores a distilled per-layer draft expert plus exact target verification; [SWIFT](https://arxiv.org/abs/2410.06916) explores self-speculative layer skipping; [CaDDTree](https://arxiv.org/abs/2606.01813) explores cost-aware diffusion draft trees. Their cited results use different models and hardware and do not establish performance for this setup.
