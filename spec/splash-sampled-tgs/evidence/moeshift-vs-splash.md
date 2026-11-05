# MoEShift vs Splash: SSD expert streaming (read-only research)

Repo: ~/.kaplumba/scratch/refs/moeshift-src/repo (llama.cpp fork, commit 2b1b3e8). Paths below are relative to it.

## 1. Reported decode numbers (README, Mac mini M4 Pro 24 GB)

Flash Next (`qwen4exp`, ISTA-DASLab GSQ-RCO IQ3_XXS), vs Strata, 8,192 ctx, no prompt cache, 256 output tokens (README.md:35-47):

| Measurement | Short (66 in) | Long (6,009 in) |
|---|---|---|
| Text generation | 10.44 tok/s | 9.9 tok/s |
| Peak process memory (footprint -p) | 6.4 GB | 7.5 GB |

- Sampling is NOT stated for this table. Speculative decoding: none (docs/architecture.md:41-42 "speculative decoding is not part of the MoEShift execution profile"; configs/README.md:59 rejects speculative options).
- No MTP for Flash Next (src/models/qwen4exp.cpp:96-97 throws if appended prediction blocks exist).
- Expert cache RAM is not given in the README; derived from docs in section 3.

Qwen3.6-35B-A3B (`qwen35moe`, UD Q6_K XL), same box, medians of 3 after warmup, 512 output tokens (README.md:52-65):

| Measurement | Short (72 in) | Long (6,060 in) |
|---|---|---|
| Text generation | 16.50 tok/s | 14.66 tok/s |
| Prompt processing | - | 417.24 tok/s |
| Peak process memory | 5.4 GB | 5.6 GB |

- Protocol (benchmarks/README.md:60-66; benchmarks/short.json:12-14): `temperature: 0`, `seed: 42`, `cache_prompt: false`, `max_tokens: 512`, thinking off. So these are greedy.
- Qwen3.6 MTP blocks exist in GGUF but are excluded from expert scheduling (docs/architecture.md:19; src/models/qwen35moe.cpp:704-706); they are not used for decode.
- KV cache is q8_0 K and V in the shipped profile (configs/moeshift.json:16-17). This violates our "no KV cache quantization" constraint; not transferable.

## 2. Techniques that cut SSD bytes or hide latency

- **Decode window**: 12 recent decode slots per layer (`LLAMA_MOE_DECODE_WINDOW=12`, configs/moeshift.json:25; src/llama-model.cpp:2107-2111). Per-layer, not shared. Prefill uses a shared bank of 512 slots (Flash Next) that is released during decode (docs/les/adaptive-prefill.md:35-41).
- **Lookahead prefetch**: next-layer router applied to current layer's post-attn-norm hidden, then argsort top-k with depth 3 (src/models/qwen4exp.cpp:382-392; src/llama-moe-slot.cpp:130-131). Decode only (`n_tokens==1`). Signal is a deterministic router replay, not a learned predictor.
- **Read budget**: depth 3 predicted, `LLAMA_MOE_PREFETCH_READ=2` read (configs/moeshift.json:27; src/llama-moe-slot.cpp:218-222). Arm is dropped (not waited on) if the previous prefetch job is still running (src/llama-moe-slot.cpp:~370-380, counter `n_arm_skipped`). Predictions already cached in the target layer are filtered before arming (src/llama-moe-slot.cpp:2790-2800). With `READ=0` the predictions are used only to steer eviction (`n_predict_only`, src/llama-moe-slot.cpp:373).
- **Protected LRFU tier**: 15 recent (12+3 prefetch) + 24 protected slots/layer (docs/les/protected-decode-cache.md:24-25). Score `s = 2^(-1/32)·s + requested` per decode token, actual router picks only, prefetch adds no votes (protected-decode-cache.md:41-52). Admission compares the recent eviction victim with the weakest protected entry (protected-decode-cache.md:34-37). Policy code: src/llama-moe-protected-cache.h.
- **Prefill pipeline**: a prefill reader thread stages upcoming layers' expert reads (src/llama-moe-slot.cpp:1693, 1765), gated off if a layer's stride exceeds 1,200 MiB/n_expert (src/llama-moe-slot.cpp:1721-1729).
- **Prewarm / park**: `prewarm_experts()` loads a static table into decode windows (src/llama-moe-slot.cpp:1169, 2456); optional park of Metal buffers (LLAMA_MOE_PARK_WINDOW, src/llama-moe-slot.cpp:100-101, 2266).
- **Read shape**: experts are repacked so gate|up|down for one expert is one contiguous span (docs/architecture.md:86-89). Each expert is one `preadv` of ~1.75 MB straight into its slot (no staging copy; src/llama-moe-slot.cpp:1486-1500, 1473). Merge of adjacent expert reads is only measured (`report_merge`, src/llama-moe-slot.cpp:2027-2040), not implemented.
- **I/O API**: `open` + `preadv` on the packed experts file. No mmap for expert tensors (profile sets `no-mmap: true`, configs/moeshift.json:19; expert buffers are alloc-only, src/llama-model.cpp:1741). `F_NOCACHE` is OFF by default (page cache used); `LLAMA_MOE_F_NOCACHE=auto` bypasses cache in prefill only (src/llama-moe-slot.cpp:1379-1392, 2092). Not set in shipped profiles.
- **Threads / queue depth**: `LLAMA_MOE_IO_THREADS` default 4 parallel preadv per layer wave (src/llama-moe-slot.cpp:44-70). Plus one prefetch worker thread (src/llama-moe-slot.cpp:153, 264). Queue depth not reported anywhere.
- **Gate/up/down**: read together, not separately (one packed span).
- **Expert quantization**: none. Expert preparation copies the original quant bytes (docs/architecture.md:90-93). No lower-bit experts. Lossless.
- **Expert skip / top-k reduction**: none found. The argsort top-k is used only for prediction (src/models/qwen4exp.cpp:387). The router decides computed experts (docs/architecture.md:35-37). Lossless.
- **MTP**: not used for decode (see section 1).
- **GPU keepalive**: tiny compute on a separate Metal queue during I/O gaps (500,000 FMA per command, 32-thread group; tools/server/gpu-keepalive.mm:10; docs/les/gpu-keepalive.md:3-14). Claimed only for M4 Pro, no numbers published.

## 3. Cache sizes: MoEShift vs Splash

MoEShift (docs/les/protected-decode-cache.md:63-69): 83.8144 MB of expert bytes per protected slot across 48 layers, i.e. 1.746 MB per expert-layer (IQ3_XXS).

| | MoEShift Flash Next (IQ3_XXS) | Splash (IQ3_S) |
|---|---|---|
| Slots/layer | 39 (15 recent + 24 protected) | 93 |
| Experts per layer | 512 | 512 |
| Bytes per expert-layer | ~1.75 MB | 2.08 MB |
| Decode expert cache total | 39 x 83.8 MB ≈ 3.27 GB (3.04 GiB) | 93 x 48 x 2.08 MB ≈ 9.3 GB |
| Prefill shared bank | 512 x 1.75 MB ≈ 0.89 GB, released in decode | n/a in this comparison |
| Coverage per layer | 7.6% of experts | 18.2% of experts |

Ratio: Splash holds ~2.8x the expert bytes and ~2.4x the slots per layer. Bytes per slot differ by ~19% (different quant), so compare with care. MoEShift's whole process footprint is 6.4-7.5 GB, so its expert cache is a much smaller share of RAM. Their profile default is 24 protected slots, and their docs say larger caches cut reads at more RAM (protected-decode-cache.md:63-72).

## 4. Bandwidth, queue depth, GPU frequency

- No SSD GB/s, queue depth, or cache hit rate is published in README or docs.
- Code comment says decode is bandwidth-bound: "on-device decode time tracks total bytes read, not critical-path bytes" (src/llama-moe-slot.cpp:49-51).
- Diagnostic approach worth copying: `LLAMA_MOE_SKIP_READ` / `LLAMA_MOE_DUMMY_READ` split I/O cost from GPU-buffer write cost (src/llama-moe-slot.cpp ~1496-1510).
- GPU frequency: qualitative only. "During the short I/O waits... the GPU can lower its clock frequency... did not return to maximum frequency quickly enough" (docs/les/gpu-keepalive.md:3-7). Not measured in the repo.

## 5. Ideas Splash does not yet do (verify against current Splash code first)

Splash already has a real predictor (61.5% recall), a protected set from predictor output, and an L2 victim tier (spec/splash-iq3-sustained-42-47tps/spec.md:137, 327-332). So items below are the deltas.

1. **Intra-token next-layer router prediction** (MoEShift's signal: layer L+1 router on layer L hidden). Lossless. Overlaps I/O with one layer's compute instead of a whole cycle. Impact unknown; only worth it if exposed misses on the critical path remain after the current cycle-level predictor. A/B on our box.
2. **Decayed-frequency (LRFU) admission for the protected tier** (half-life 32 tokens, src/llama-moe-protected-cache.h). Lossless (cache policy only). Expected a few points of hit-rate gain on tail experts; at 3.8 GB/s SSD that is a few percent of bytes. Needs an interleaved A/B.
3. **Skip arming when the prior prefetch is still in flight, and filter already-cached predictions before reading** (src/llama-moe-slot.cpp:2790-2800, ~370-380). Lossless. Reduces wasted bandwidth and queue contention. Check whether Splash already does this.
4. **GPU keepalive A/B** (docs/les/gpu-keepalive.md). Lossless (output unchanged). Splash GPU work is ~7 ms of a ~125 ms cycle, so GPU idle gaps are long; clock ramp could add latency to each burst. Cost: extra power. Expected impact small, possibly 1-3 ms/cycle; measure.
5. **F_NOCACHE=auto (bypass page cache in prefill, keep it in decode)** (src/llama-moe-slot.cpp:1379-1392). Lossless. Frees RAM during prefill when the expert cache is large. Decode impact likely neutral; unmeasured by MoEShift.

Not worth porting: q8_0 KV cache (violates our constraint), and prefill-bank sizing for 512 slots (our budget differs).

## Notes

- No lossy techniques found in MoEShift (no top-k reduction, no low-bit experts, no expert skipping). Their only lossy-adjacent choice is q8_0 KV cache.
- Comparison caveats: MoEShift numbers are greedy (temp 0) and on IQ3_XXS; ours are sampled on IQ3_S with DFlash. Flash Next table lacks a sampling setting. Tok/s is not directly comparable.
