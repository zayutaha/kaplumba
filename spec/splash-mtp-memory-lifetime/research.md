# Memory research (in progress)

## End-to-end MTP decode succeeded, 2026-11-04

After the bounded-arena padded-tile fixes, the oracle's real MTP scenario
completed: `exit 0`, three `mtp_decode=PASS tokens=24 exact_greedy=1` lines
(3.74 / 12.99 / 6.59 tok/s, 13.4 / 22.4 / 33.1 GB demand reads) with
`--expert-memory 5400M --ple-memory 64M --max-context 8192`. Host free memory
was 96-769 MiB with ~1.8 GiB swap during the run, so the rates are not a
throughput result. The bounded arena measures 13,853,348 B; the same test's
prompt arena is 776,880,128 B. Details and the three fixed sizing bugs are in
`implementation_notes.md`. The older "blocked by host memory" section below is
kept as the failed-attempt record.

## Allocation ledger for the current MTP build, 2026-11-04

### Live run attempts: blocked by host memory

Before the successful run above, no MTP model run completed, so every number
below is either planned by
code (deterministic from geometry), copied from a prior measured run with its
configuration named, or derived arithmetic. None is a measured MTP decode-phase
physical footprint.

`research-tools/run_mtp_decode_ledger.sh` (new) launches the oracle's MTP
decode scenario and samples `/usr/bin/footprint -j` every 0.5 s through
`research-tools/phase_footprint.rb` (new; reports `phys_footprint`, unlike
`ru_maxrss`). Evidence of the two attempts:

- `research-evidence/ledger-20261104/oracle-mtp-decode-6G/`: with
  `--expert-memory 6G` and no `--ple-memory`, the oracle's own pre-load gate
  refused after its 30 s window: `the weights need 40034 MiB, and macOS has
  13382 MiB available and keeps 2048 MiB`. Cause: `dev/tools/LoadOptions.hpp`
  plans the PLE table whole unless `--ple-memory` is given, and the IQ3_S table
  is 27.4 GiB. The gate is `kStartupMemoryRecoveryTimeout = 30 s`
  (`runtime/engine/Bootstrap.hpp:92`), not a GPU lock.
- `research-evidence/ledger-20261104/probe-streamed/`: with `--ple-memory 1G
  --expert-memory 2560M`, the load was refused before any allocation:
  `expert memory of 2560 MiB holds fewer slots than the smallest store (5340
  MiB): a block's experts of each size and every expert of a size of one
  block, beside the staging and tables`. The minimum runnable expert store is
  therefore 5,340 MiB for this target, and the minimum weight set is roughly
  7.6 GiB loaded dense + 0.5 GiB DFlash draft + 2.77 GiB MTP + 5.34 GiB expert
  floor + 1 GiB PLE = ~17.2 GiB. macOS reports 13.4 GiB available with the
  user's applications resident, so the measurement cannot run now without
  closing them. No model process was left running (`pgrep` empty; `exit.txt` =
  1).

Host at both attempts: 23 G used, ~0.25 G unused, 1.15 G swap used, available
13.4 GiB. This is an environment block, not a model or code failure; re-run the
same script when available memory exceeds ~18 GiB. Do not bypass the oracle
gate by editing it: the engine's real 18 GiB guard would be the next refusal.

### Why the current build retains everything

`runtime/model/Runtime.cpp:3812-3820` (uncommitted) gates **both** releases on
`!impl->geometry.mtpEnabled`:

- `impl->targetModel->releasePrefillScratch()` -> `Qwen4Steps::releasePrefillScratch()`
  (`runtime/model/Qwen4Steps.cpp:215`), which resets the whole
  `qwen4-prefill-scratch` buffer.
- `releaseSharedPrefillArena(impl->prefillArena, ...)` -> the whole
  `qwen-shared-prefill` buffer.

The comment states the reason: the MTP draft graph still reads Qwen prefill
scratch and the shared arena for stem/linear/auxiliary buffers. So in MTP mode
nothing prompt-only is released at prompt completion, and the next decode keeps
using those allocations. This is the baseline that can be reduced without
touching the expert cache.

### Planned baseline owners (deterministic, not measured)

From `runtime/model/RuntimeArenas.cpp` with the Qwen4Exp geometry
(`hiddenSize=2560`, `hyperConnections=4`, `streamWidth=10240`,
`kPrefillRows=2048`, `prefillChunks=4`, `kLaneCount=4`, `kDecodeRows=8`):

| Owner | Bytes | Basis |
|---|---:|---|
| shared prefill arena, DFlash geometry | 1,290,518,528 | measured release counter, `spec/splash-iq3-cache-split-42tps/evidence/t6-baseline-20261103/status-after-1.json` (non-MTP) |
| Qwen4 prefill scratch | 697,647,104 | difference between that run's `shared_prefill_bytes` 1,988,165,632 and its release counter; indicative, not directly measured |
| MTP `MtpTargetStreams` (4 chunks x 2048 rows x 10240 x 4 B) | 335,544,320 | `RuntimeArenas.cpp:28`, `prefillGroupTensor` x4 |
| MTP `MtpStemRows` (same shape) | 335,544,320 | `RuntimeArenas.cpp:49` |
| MTP `MtpStemEmbeddingRows` (4 x 2048 x 2560 x 2 B) | 41,943,040 | `RuntimeArenas.cpp:45` |
| MTP stem views (`NormalizedEmbedding`, `NormalizedStreams`, `Concat`, `TargetStreams`, `OutputStreams`) | 1,187,840 | 8 rows each, exact from code except `OutputStreams` (~0.33 MB) |
| MTP `MtpAuxiliaryScratch` | 8 x `mtpAuxiliaryBytes` | `qwen4MtpAuxiliaryBytes` = PLE history + indexer pending/layer count; not yet evaluated |
| MTP stem linear scratch | not evaluated | `decodeScratchSize(mtpStemProjection)` |

MTP prompt workspace = 1,290,518,528 + 697,647,104 + 714,219,520 + auxiliary
+ linear scratch = **~2.70 GB (2.52 GiB)**, versus 1.988 GB for the same
DFlash-configured target. The two large MTP streams alone are 671 MB.

Decode already owns bounded MTP buffers (`RuntimeArenas.cpp:341`):
`MtpTargetStreams` at 8 rows (327,680 B), `MtpHidden0/1` (40,960 B each),
`MtpQsaKeyHistory`, plus MTP page/index tables. A decode-lifetime replacement
for the prefill stems is therefore on the order of a few megabytes of stem
views plus a linear scratch, not hundreds of megabytes. The design work is to
inventory which `Qwen4Steps::prefillScratch` fields `addMtpDraftStep`
actually touches (`runtime/model/Qwen4ExpTarget.cpp:473` calls
`steps_.prefillScratch(0)`), and give those a decode-scratch owner.

### Baseline-only reduction, cache untouched

Releasing the MTP prefill workspace and replacing it with bounded decode
scratch is a **~2.5 GiB planned baseline reduction with no change to any
expert-cache byte**. That matches the new request ("down to 2 gigs ... reduce
baseline so it doesn't affect cache"), and leaves cache experiments
independently predictable. Caveats that keep this a hypothesis:

- 2.5 GiB is planned allocation, not measured `phys_footprint`; Metal may not
  return every byte to the OS immediately.
- The MTP auxiliary and linear-scratch sizes are not evaluated yet; they can
  only increase the replacement, not the freed arena.
- Multiple lanes, retries, cancellation and a second prompt must keep the
  arena alive until the final GPU command completes; `canReleasePrefillScratch`
  already encodes the lane condition, but the MTP branch bypasses it.
- Growing the expert cache with released bytes is a separate admission
  decision; this saving does not depend on it and must be reported without it
  first.

The alternative reading, a **2 GiB expert cache**, is not viable on the
existing evidence: the all-seven replay at 2.3 GB fell to 0.68% / 3.43% hit
rates and 21.5 / 20.4 GB modeled missed payload versus 12.4 / 11.5 GB at the
7.296 GB baseline; the current streamed floors alone are 5.64 GB. Reducing the
cache to 2 GiB would trade SSD stalls for a memory number, which is the
failure mode the parent spec exists to avoid.

The second baseline lever remains the draft weights: the Q8 MTP image measured
2,776,418,304 B; the publisher's Q4 would cut 1.17 GiB and Q2 1.83 GiB of
encoded expert bytes, but Q2 is a different architecture, Q4's injection
tensors are rejected by `floatRows`, and neither has a checkpoint-backed
numerical validation. Do not count either until validated.

Implementation status (2026-11-04): the bounded `MtpDecodeArena` is implemented and the MTP release guard is removed in `/private/tmp/splash-s2-integrated`. `qwen4-kernels` and `model-execution-plans` pass; the arena is 12,050,084 B versus a 776,880,128 B test prompt arena, and the production build compiles. The end-to-end oracle loads the target and streams the PLE table, but the mandatory governor refuses a 264 MiB allocation under macOS critical memory pressure, so no decode-phase release or `phys_footprint` was measured. See `implementation_notes.md` for the exact attempts. The ~2.5 GiB is therefore still planned, not measured.

## Q4 MTP draft: header evidence, 2026-11-04

Fetched only bytes 0–33,554,431 of the publisher's Q4 MTP file into `/tmp/kaplumba-mtp-q4-header.gguf` using HTTP Range, not the model weights. Publisher's linked file size is 2,199,652,672 bytes. GGUF v3 header parsed locally: 34 tensors, tensor directory ends at byte 10,946,871. Source: https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF/tree/main

Compared with the existing Q8 MTP file: each of `blk.48.ffn_{down,gate,up}_exps.weight` has 838,860,800 values in both files. All three are GGML Q4_0 (type 2) in Q4 and Q8_0 (type 8) in Q8. Block formats are 18 and 34 bytes per 32 values, so the three raw tensors differ by 3 × 838,860,800 × (34−18)/32 = 1,258,291,200 bytes (1.172 GiB). This is an encoded tensor-size comparison, not a measured Metal allocation or end-to-end saving; alignment, repack, other tensors and scratch can change the result. The existing Q8 MTP image including expert slots allocated 2,776,418,304 bytes in a previous isolated load.

The Q4 file's `blk.48.hc_attn_inject.weight` and `blk.48.hc_ffn_inject.weight` are also Q4_0, 40,960 values each. `runtime/model/GgufImage.cpp`'s `hyperImage` routes these to `floatRows`, whose `floatRowType` only accepts F32, BF16 and Q8_0. Therefore the current planner would report those two tensors as unsupported. Their exact Q4_0 values must be decoded into the F32 representation consumed by the existing kernels, or supported directly, before the published file can load. This is a static compatibility finding, not an executed planner test. GGUF Q4_0 repack and quantization formats exist elsewhere in Splash; individual MTP expert and projection kernel compatibility remains to be established for their shapes.

Q4 draft changes proposal probabilities; it does not change the target model. Exact target verification and rejection/residual correction can preserve the target output distribution, provided the implementation exports the actual normalized Q4 draft distribution and state is correct. Acceptance and throughput can still regress. Evidence for speculative sampling: https://arxiv.org/abs/2302.01318 . No Q4 MTP has been loaded, run, downloaded in full, or benchmarked.

The publisher also lists a 889 MB `mtp-q2_0.gguf`. A 32 MiB HTTP range yielded its complete header: it declares architecture `qwen4exp-mtp`, 31 tensors, `mtp.*` names, and two Q2_0 expert tensors containing 2,516,582,400 values total. The Q8 draft has the same total expert value count; Q2_0 stores 18 bytes per 64 values versus Q8_0's 34 per 32. The raw expert tensor difference is 1,966,080,000 bytes (1.831 GiB), not a measured runtime saving. Splash's planner requires architecture `qwen4exp` and `blk.48.*` tensor names, while this file's fused gate/up and other tensor shapes/names differ. Loader mapping and numerical equivalence of its graph must be researched; no execution or compatibility claim is established. Publisher says this variant is for Strata: https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF/blob/main/README.md .

Further source comparison found a material MTP normalization discrepancy requiring an independent checkpoint-backed oracle before porting Q2 or attributing acceptance: Splash `addQwen4MtpStem` calls `HyperConnection::addNorm`, whose `hyper_norm_loaded_row` computes a separate RMS scale for each 2,560-wide stream; the local llama.cpp Q8 MTP reference (`/private/tmp/kaplumba-llama-qwen4exp-mtp/src/models/qwen4exp.cpp:575`) also reshapes into 2,560-wide streams before RMS. In contrast, vLLM's Qwen4Exp MTP source applies `pre_fc_norm_hidden` to the flattened 10,240-wide hidden state before splitting the streams: https://docs.vllm.ai/en/latest/api/vllm/models/qwen4_exp/amd/mtp/ . These are mathematically different for unequal stream magnitudes. We cannot infer which behavior the published Q2 and Q8 GGUF variants require from tensor names alone, nor claim target quality loss from a draft discrepancy: exact target verification can preserve output while acceptance and speed change. Current Splash stem test encodes the per-stream rule, not an independent Q2 reference. The Q2 file additionally stores separate BF16 `mtp.fc_embedding.weight` and `mtp.fc_hidden.weight`, fused Q2_0 gate/up experts and a fused BF16 indexer Q/K projection. `Strata/tools/mtp_rt.py` also transforms raw F32 norm weights via `1+w`: https://github.com/Niko1221/Strata/blob/main/tools/mtp_rt.py . Tensor mapping, ordering, norm conversion, precision and whole-model draft logits/hidden outputs require independent numerical comparison; simple renaming is unsafe.

The source-graph comparison is now corroborated by a second independent production implementation: SGLang constructs `pre_fc_norm_hidden` at `hc_count * hidden_size` and applies it before reshaping into streams and running `fc_hidden` (https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/qwen4_exp_mtp.py). vLLM does the same. Both disagree with the local llama.cpp reference and Splash's present per-stream MTP stem. This establishes a source-level discrepancy, not a verified Q2 GGUF numerical outcome or an acceptance/speed cause. The original Q2 file uses the `mtp.pre_fc_norm_hidden.weight` source naming, but a checkpoint-backed comparison of the specific files and converter is needed before changing the implementation. The mismatch makes the smaller draft's graph compatibility and a proper independent stem oracle prerequisites for any claimed memory/throughput gain.

Direct partial tensor comparison: the range-fetched Q2 file contains both complete BF16 stem matrices in its first 26,217,344 bytes (GGUF data begins at 2,944). Compared output rows 0, 1, 127, 1023, 2559 (12,800 values per matrix) against the locally downloaded Q8 GGUF `blk.48.nextn.eh_proj.weight`, decoding Q8_0 block scale and signed bytes. Q2 `mtp.fc_embedding.weight` against the first 2,560 columns of each Q8 row gives cosine 0.9999807721, RMSE 0.0000499998, max absolute error 0.0007171631; `mtp.fc_hidden.weight` against the second half gives cosine 0.9999267624, RMSE 0.0001602318, max absolute 0.0028076172. Negative alignment control: Q2 embedding row 0 versus the first Q8 half has cosine 0.9999773, versus the swapped half -0.2566778. This supports that the two published draft stems contain corresponding source matrices and establishes the half ordering for the sampled rows. It does not establish full-tensor identity, expert correspondence, shared normalizer semantics, full draft outputs, acceptance or performance. Q2 other tensors and the Q8 input projection may have different numerical precision and rounding.

## Lossless compression screening

Read two 8,388,608-byte samples directly from the current non-abliterated target GGUF, starting at `blk.0.ffn_down_exps.weight` (type 20, IQ4_NL, offset 913,711,104) and `blk.1.ffn_down_exps.weight` (type 42, Q2_0, offset 2,104,106,880). GGUF data start was 11,024,384; offsets were parsed from its tensor directory. `zstd -3` produced 8,238,462 bytes (1.79% smaller) and 7,680,068 bytes (8.45% smaller), respectively; default `lz4` produced 8,388,631 bytes for both. This is a tiny screen of raw on-disk weight bytes, not a representative sample, resident repacked data, an implementation benchmark, or a decompression speed test. It does not support expecting a 5 GiB saving from generic compression of a 6–7 GiB expert cache. Specialized model-aware compression remains untested.

Follow-up: losslessly split the 466,033 complete 18-byte blocks in each sample into 2-byte scale and 16-byte code streams and compress each separately with `zstd -3`. IQ4_NL scale/code outputs were 774,195 + 7,343,045 = 8,117,240 bytes, 3.23% below 8,388,594 complete input bytes. Q2_0 outputs were 761,175 + 6,753,315 = 7,514,490 bytes, 10.42% below the same input count. Both decoded streams were reinterleaved and compared byte-for-byte with all complete input blocks; 14 trailing bytes per sample were excluded. These raw sample results omit indexing/framing and runtime staging, represent only two tensors, and do not measure decompression or GPU throughput. ZipMoE's published artifact specifically starts with BF16 model tensors and separates exponent from sign/mantissa; these Q4/Q2 GGUF samples are already quantized, so the paper's BF16 compression ratios cannot be transferred: https://github.com/npnothard/ZipMoE-ICML26 .

## Cache and speculation

## Prompt workspace size: prior live evidence and current sizing

`spec/splash-iq3-cache-split-42tps/evidence/t6-baseline-20261103/status-after-1.json` is a prior non-abliterated IQ3 target + DFlash run, not MTP. It reports `shared_prefill_bytes=1,988,165,632` in the memory plan and `shared_prefill_release_reported_bytes=1,290,518,528` in runtime telemetry. The current `plannedPrefillBytes` formula includes the shared arena plus Qwen target prefill scratch; the live release counter refers to the shared arena only. Their difference, 697,647,104 bytes, is an indicative planned residual, not an independently measured physical-footprint reduction. `phase_memory.observations_valid` is false in that evidence, so it cannot establish a measured prefill/decode physical footprint difference.

In current MTP source, `MtpTargetStreams` is FP32, 2,048 rows × 10,240 stream values × 4 bytes × four prefill chunks = 335,544,320 bytes, while `MtpStemRows` is one 2,048-row stream buffer = 83,886,080 bytes. Together they allocate 419,430,400 bytes (400 MiB) before alignment. `MtpStemEmbeddingRows` adds 41,943,040 bytes (40 MiB) across four chunks. These are planned tensor view sizes under the streamed four-chunk geometry, not additional verified physical footprint or guaranteed recoverable memory: some bounded replacements and in-flight graph references remain necessary. This suggests a potentially significant reclamation on top of the prior DFlash workspace scale, but the MTP arena must be measured directly. None of these figures supports claiming 5 GiB freed.

Current `SlotRecycler` supports LRU and ARC, `ExpertCandidateSelector` already bounds speculative admission, and `ExpertPredictor` is a ranking component. Avoid presuming a second cache is a new source of hits. SpecFit studies expert-union-aware draft selection on other hardware: https://arxiv.org/abs/2610.15417 . SpecMD evaluates replacement policies on other MoE workloads: https://proceedings.mlr.press/v306/hoang26d.html . QFN traces and live A/B measurements must determine whether either idea transfers.

The publisher's 104.4 tok/s figure used dual-GPU layer splitting and cannot be used as an M4 Pro SSD-free ceiling: https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF/blob/main/README.md .

## Draft without separate weights

SuffixDecoding proposes continuations from an online suffix index rather than separate draft weights: https://arxiv.org/abs/2411.04975 . Its reported results use different, often repetitive agentic workloads, not free-form QFN prose on M4 Pro. If used instead of MTP, it could eliminate the measured 2,776,418,304-byte MTP image and MTP-specific state/scratch, subject to the index's footprint and target-runtime changes. This is a theoretical opportunity, not demonstrated speed or footprint. For scale only, the prior DFlash plan's 1,988,165,632-byte prompt scratch plus isolated MTP image total 4,764,583,936 bytes (4.44 GiB); these are different configurations and cannot establish simultaneous allocation or a 5 GiB saving. A model-free draft may fail when prose does not repeat, and fixed-width verification may still trigger full compute and expert traffic. Test nonrepeating prose and 1,000-token output, exact sampled correction for the actual proposal distribution, index memory and lookup overhead, target-only fallback, read bytes and exposed wait. Compare equal and reinvested cache budgets. This is an alternative to the requested MTP path, not a replacement decision.

An older same-target DFlash service status reports 523,436,032 bytes of DFlash weights versus the isolated MTP image's 2,776,418,304 bytes, a 2,252,982,272-byte difference across different runs. This does not prove a combined footprint saving or speed improvement; the user prioritized native MTP, so this is a comparison only.

## Duplicate copies and file-backed experts

Current `WeightSource.cpp` normally opens source weights with `F_NOCACHE` and uses `pread`, including expert reads; `SPLASH_WEIGHT_NOCACHE=0` opts into the OS file cache. `ExpertStore.cpp` reads native GGUF rows into a bounded shared staging buffer and GPU-repacks them into expert arena slots; the staging and arena are distinct allocations, but staging is bounded rather than a second whole-model cache. Thus source inspection does not support assuming the 6–7 GiB expert arena has another full RAM copy to remove. Switching to the OS file cache can create an additional cached representation and must be measured for host pressure as well as speed.

`MetalBackend::wrapSharedMemory` already uses `newBufferWithBytesNoCopy` with a page-aligned owned address, whole-page length and device maximum-buffer limit. Apple documents the page alignment requirement: https://developer.apple.com/documentation/metal/mtldevice/makebuffer%28bytesnocopy%3Alength%3Aoptions%3Adeallocator%3A%29?language=objc . A possible larger architecture is a file-backed native-layout expert store with kernels that directly consume GGUF rows; this could avoid retaining a separate repacked arena and delegate eviction to the OS. It is not a free reduction of the working set: resident file-backed pages still occupy unified memory, cache misses still hit storage, Metal residency/wiring, alignment, view lifetime, host guards, read amplification and raw-layout kernel speed require direct validation. Current kernels consume repacked planes, so replacing the arena with an mmap is not a drop-in change and its end-to-end memory/speed benefit is unproven. No mmap experiment or implementation was run.

## Smaller cache replay

Replayed the existing bounded `/private/tmp/qfn-mtp-slot-trace.jsonl` with `/private/tmp/analyze_mtp_cache.rb`, altering only the offline budget. This is a single short, mixed-checkpoint trace with 6,196 decoded streamed-expert accesses; 4,621 observed hits match the 7.30 GB current-table replay exactly (74.58%). At 7.295 GB, fitted allocation gives 4,608 hits (74.37%); at 6.50 GB it fits 4,408 (71.14%); at 5.70 GB it fits 3,437 (55.47%). The allocator is fitted and evaluated on the same trace, so rates are optimistic and do not generalize to new prompts. The trace captures accesses under the current policy, not possible scheduling/prefetch changes, and does not prove throughput or physical SSD reads.

The full trace contains a second nine-row prefill beginning at route 323 and a second decode interval starting at 369. It is not a held-out prose prompt: the earlier oracle includes a target-only comparison on the same prompt, so the later interval may represent a different execution path on the same input. Keeping the full access history to preserve cache warmth, the original table replays exactly 11,374 observed hits out of 12,420 later decode accesses (91.58%). The 6.50 GB table fitted using only the first interval (`437,320,597,320,343,512,512`; 6,497,867,408 modeled arena bytes) replays 11,145/12,420 (89.73%) in the later interval. In the fitting interval it yields 4,408/6,196 (71.14%) versus 4,621/6,196 (74.58%) for the original 7.30 GB table. This suggests a roughly 0.80 GB modeled capacity reduction might retain many hits on these two intervals, but the reuse of the same prompt, likely different decode paths, fixed route sequence, fitted training allocation, missing formerly resident routes, and no measured I/O/latency make it unsuitable as proof of generalization or a speed win. Reproduction: `/private/tmp/mtp_cache_heldout65.rb /private/tmp/qfn-mtp-slot-trace.jsonl` (Ruby; paths ephemeral).

#### Independent-prompt route screen: negative

Replayed route tiles from two prompt-disjoint captures in `spec/splash-iq3-expert-prefetch-50tps/evidence/t4-predictor-capture-20261102/`: the documented 83-token and 901-token prompts, each with 32 generated tokens, DFlash rather than MTP. Their status target SHA-256 is `ce930ebfbbe5f71b67d227d93a79144f5b5e169b052cc44cf10f215eb024c9db`; the recorded source is the same non-abliterated IQ3 target family, not the incomplete abliterated target. Both traces have complete route records. Simulate a cold shared-layout LRU cache, mapping blocks to the MTP trace's layout pools and applying only request ID 1's prefill and decode in trace order; compare the original table to the 6.50 GB table fitted on the separate MTP trace. For 9,804 short-prompt streamed-layout decode expert accesses the original table predicts 3,950 hits (40.29%), the 6.50 GB table 1,945 (19.84%). For 9,547 medium-prompt accesses the original predicts 4,109 (43.04%), the 6.50 GB table 2,686 (28.13%). The active-row expert unions agree with route tile IDs on every checked decode record (zero mismatches). **This is negative evidence for deploying the fitted table**.

These are LRU counterfactuals against route traces collected under an isolated-cache DFlash configuration, not measured hit rates in that production run or MTP outcomes. They start empty, approximate prefill insertion and route tile order, and do not model leases, prefetch, resident singleton routes, physical SSD bytes, latency, or any feedback of scheduling on routes. Do not compare the reported simulated rates with the isolated-cache live hit counters. The captures are only 32 output tokens; no sampled 1,000-token generalization claim. Reproduction: decompress the repository's `short-routes.jsonl.gz` and `medium-routes.jsonl.gz` to `/private/tmp/t42e-iq3/` and run `ruby spec/splash-mtp-memory-lifetime/research-tools/cache_independent_routes.rb /private/tmp/t42e-iq3/short-routes.jsonl /private/tmp/t42e-iq3/medium-routes.jsonl`; it also reads `/private/tmp/qfn-mtp-slot-trace.jsonl` for the layout map. Uncompressed route SHA-256 short `ac1f7a59dd741e520fa58ea25b482b1663246e81a1d09bcf9fa40aeb813ba044`, medium `30a1ea29132e81ad0d01e588135f91b2143be58630d44611fa0118af94ed1f1c`. Layout map trace is ephemeral; its SHA-256 appears below.

#### Hypothetical cross-layout variable-size global LRU

Simulated a single byte-budget LRU across the five streamed layouts, rather than fixing their separate slot counts. Each expert consumes the recorded per-pool arena bytes per slot; reserve 2,451,046,400 bytes for the two 512-expert resident singleton pools. On the independent 83-token prompt, 6.5 GB total budget yields 1,766/9,804 hits (18.01%) versus 1,945 (19.84%) for the fitted 6.5 GB fixed table, and 3,950 (40.29%) for the original 7.30 GB table. On the 901-token prompt, it yields 2,995/9,547 hits (31.37%) versus 2,686 (28.13%) and 4,109 (43.04%), respectively. At 7.295 GB, the hypothetical global LRU yields 48.11% and 44.36% vs original 40.29% and 43.04%, respectively. This suggests cross-layout allocation can improve one prompt at equal bytes but does not recover the smaller-cache hit loss on both. It is a hypothetical different allocator, not Splash's existing per-layout shared pools; no proof of packing feasibility, bounded fragmentation, kernel indexing, lane leases, staging or asynchronous eviction safety. All earlier route replay limitations apply. Reproduction: `ruby spec/splash-mtp-memory-lifetime/research-tools/cache_global_lru.rb /private/tmp/t42e-iq3/short-routes.jsonl /private/tmp/t42e-iq3/medium-routes.jsonl`; script SHA-256 `daafd487208f625672fdd5c13dea3e06e512827ee143da32a76d01abeeb65f94`. Singleton capacities and integer slot estimates are held fixed; no live measurement.

Weighted each simulated resident miss by native GGUF expert payload for its layout, so a hit of a larger expert is not treated as equivalent to a hit of a smaller one. At 7.295 GB, fixed vs global LRU gives 12,407,500,800 vs 10,638,720,000 logical missed payload bytes for the short trace (14.26% less), and 11,477,555,200 vs 11,079,884,800 for medium (3.47% less). At 6.5 GB, global gives 16,867,584,000 and 13,650,636,800 respectively, both greater than the 7.295 GB fixed baseline. Compared to the fixed 6.5 GB table, global saves 45,747,200 bytes short and 956,748,800 bytes medium despite having fewer hits on short. These are missed expert payloads, not physical SSD reads or exposed wait; previously stated omissions apply. Reproduce with `research-tools/cache_global_lru_bytes.rb` and the same trace arguments (SHA-256 `a18095d868750736debc1f9544317e2fb1bbb4ee83339a36b6af558854f27ca6`).

Capacity sweep of the same hypothetical global LRU, with the two singleton pools still fully reserved: at 6.7 GB, short/medium missed payloads were 14,466,483,200 / 12,737,894,400 bytes; at 6.9 GB, 11,164,032,000 / 11,723,596,800; at 6.95 GB, 11,033,164,800 / 11,578,982,400; at 7.0 GB, 10,935,756,800 / 11,401,702,400; at 7.1 GB, 10,753,894,400 / 11,138,278,400. Against the 7.295631360 GB fixed table, 7.0 GB is the lowest tested step with no greater logical missed payload on either capture, a modeled saving of 295,631,360 bytes, not 5 GiB. The sharp short-prompt change between 6.7 and 6.9 GB warns of a working-set cliff. This is a fitted screen over two short traces, not a general capacity recommendation or proof of physical read or speed behavior. Reproduce with `research-tools/cache_global_lru_sweep.rb` and `cache_global_lru_fine.rb` against the two route traces using the preceding instructions; the same simulation limitations apply.

#### Share all seven layouts, including singleton layouts

Unlike the MTP slot trace, the two independent route captures include blocks 21 and 47, so replayed those formerly resident singleton layouts too. Hypothetical policy makes all seven layouts streamed and shares a single variable-size global LRU budget, starting empty; baseline counts singleton routes as resident, as in its allocation. All decode route tile expert unions match active selected rows in all seven pools (zero mismatches). For 10,314 / 10,074 short/medium total decode expert accesses, the 7.295631360 GB original fixed configuration has 12,407,500,800 / 11,477,555,200 logical missed bytes. Global all-seven LRU at 5.5 GB gives 11,287,347,200 / 11,687,116,800; at 5.6 GB, 11,278,643,200 / 11,580,211,200; at 5.8 GB, 11,225,856,000 / 11,355,340,800. Thus 5.8 GB is the smallest tested budget yielding no more logical missed payload on both captures, a modeled arena reduction of 1,495,631,360 bytes (1.393 GiB) versus original; 5.5 GB reduces 1.796 GB but medium misses 1.83% more logical bytes. At 2.3 GB, missed payload rises to 21,532,441,600 / 20,405,888,000; cache hit rates fall to 0.68% / 3.43%.

This is a more promising *hypothesis* than reserving all singleton experts, not a validated implementation. It uses DFlash 32-token captures, starts cold, replays fixed routes, assumes exact variable-size packing and immediate evictions, and omits metadata, staging, fragmentation, lease/prefetch interference, physical I/O, latency and MTP traffic. Current ExpertStore has physically separate per-layout planes/slot tables and singleton-residency assumptions; sharing bytes across formats requires a different allocator/binding design with correct GPU lifetime and bounded concurrent staging. The all-seven simulation has no 320-slot-per-layout floor, so it cannot be passed to the current planner. Actual admission and execution feasibility must be established, and the 5 GiB user target remains unmet. Scripts: `research-tools/cache_global_all7.rb` (SHA-256 `6471a3a830904d25547332a16c3e7a831d2003267cd818f869f9bc3fb9f95244`) and `cache_global_all7_fine.rb` (`bfeb79f0de8a367ed43d74279267abc3f3517ffd1304c6e9c02e3b3fdcbcb78c`), using the same two traces and ephemeral layout map as above.

All-seven reuse-policy screen: apply the scan-resistant two-queue simulation (no promotions during prefill) with 25/50/75% protected capacity across the seven-layout variable-size arena. At 5.8 GB and 25% protected, short/medium logical missed bytes are 11,007,616,000 / 10,884,403,200, versus 11,225,856,000 / 11,355,340,800 for all-seven LRU at the same budget and 12,407,500,800 / 11,477,555,200 for the fixed 7.295 GB baseline. At 5.5 GB and 25%, misses are 11,264,486,400 / 12,425,600,000, so medium worsens against both all-seven LRU at 5.5 GB and the baseline. Other protected fractions also regress significantly on some inputs; these thresholds were selected after seeing the same two traces, not validated on a held-out prompt. The 0%-protected control reproduces all-seven LRU at 5.8 GB exactly: short 4,969 hits / 11,225,856,000 missed bytes, medium 4,658 / 11,355,340,800. This is a simulated policy and allocation, not Splash's ARC or measured physical reads, memory footprint or speed. Reproduction scripts: `research-tools/cache_global_all7_2q.rb` (SHA-256 `d0c8b79d27486ed39fd9a2ccbf43356272426734b61cd8af601273995d618737`), `cache_global_all7_2q_control.rb` (`a0c3da431337daa97d3a15ed068d696ca27fd57ec41d99ea9c12f8a86ecbecf8`).

Longer-output screen using the documented `t5a2-route-capture` 128-output greedy DFlash trace (same 83-token prompt as the 32-output short capture, different capture, not a held-out prompt): 55,789 decode expert accesses over all seven pools; each decode record's active-row expert union matches its tiles (zero mismatches). The 7.295 GB fixed baseline has 49,927,244,800 logical missed payload bytes; all-seven global LRU at 5.5 GB gives 44,330,905,600; all-seven two-queue at 5.8 GB/25%-protected gives 43,564,825,600. The 2.3 GB all-seven LRU yields 95,206,144,000. These are modeled bytes, not actual SSD reads, and the earlier 25% policy was selected using this same prompt's shorter capture. This screens a longer continuation only; it does not establish performance on new prose, sampled MTP, 1,000 outputs, allocator overhead or physical read/wait time. Reproduce with the preceding global scripts against `/private/tmp/t5a2-moe-routes-full.jsonl`; its complete durable compressed source is `spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-route-capture/moe-routes.jsonl.gz`, uncompressed SHA-256 `8be2010c9b2d04bc242c5939a845064522200abee7c847310ec832efa3f7b1c6`.

As a loose magnitude check only, the Q2-versus-Q8 raw expert difference (1,966,080,000 bytes), all-seven replay arena difference (1,495,631,360 bytes), and earlier DFlash planned prompt workspace (1,988,165,632 bytes) add to 5,449,876,992 bytes (5.08 GiB). This is not a projected saving: the three figures refer to different representations and configurations, the prompt figure is not a measured generation footprint and requires replacement scratch, the shared allocator omits overhead, Q2 compatibility is unproven, and no 1,000-token MTP or speed result exists. A single phase-by-phase A/B is necessary before adding any savings.

#### Two-queue reuse screen

Simulated a byte-budget global two-queue policy: new experts enter a probationary LRU, a repeated hit promotes to a protected LRU, and protected overflow demotes back to probation. The two singleton pools remain fully reserved. A second variant prevents prompt-prefill hits from promoting into the protected list. Protected fractions 50%, 75%, and 90% were tried at 6.5, 7.0, and 7.295 GB on the same two independent route captures. At 6.5 GB, the no-prefill-promotion variant with 75% protected gave short/medium logical missed payload 16,600,985,600 / 12,839,987,200 bytes, vs global LRU's 16,867,584,000 / 13,650,636,800. It still misses more than the original 7.295 GB fixed baseline's 12,407,500,800 / 11,477,555,200. At 7.0 GB, the same variant missed 15,366,041,600 / 12,485,990,400 vs global LRU 10,935,756,800 / 11,401,702,400: worse on both. The general variant also regressed at 7.295 GB on both captures. This is a simple hypothetical 2Q policy, not an implementation or an evaluation of Splash's ARC, and the prior replay limitations apply. Negative control: setting the protected fraction to zero reproduced global LRU exactly at 7.0 GB: short 4,588 hits / 10,935,756,800 missed bytes; medium 4,088 / 11,401,702,400. Reproduce with `research-tools/cache_global_2q.rb`, `cache_global_2q_scan.rb`, and `cache_global_2q_control.rb` against the same route files. No physical-I/O or speed claim.

For the trace's current seven-layout configuration, the simulator's 320-slot streaming floors and two 512-slot resident singleton pools use 5,637,767,040 arena bytes before staging/metadata. This is a configuration-specific calculated floor, not an absolute engine minimum: `makeGeometry` can enable `streamAll` at smaller budgets. Applying the same shape's 320-slot floor to all seven pools gives a hypothetical 4,718,624,640 arena bytes before overhead; this requires validating real `ExpertStore::planCapacity`, and the trace does not log routed accesses for the two formerly resident singleton pools. Their additional reads and misses are therefore unknown and the old replay cannot predict stream-all hit rate or speed. A 5 GiB reduction from the 7.295 GB arena would leave ~1.93 GB, below both modeled floors, requiring a change in staging/slot rules, representation, or execution. Slot sizes were computed using integer division of recorded pool arena bytes by slot count; production planner alignment can change exact floors.

### Hypothetical single-lane floor

`ExpertStore.cpp` computes the streamed minimum from `kCycleRows = maximumBatchWidth * targetVerifyRows = 4 * 8`, multiplied by 10 experts per row, hence 320 slots per layout. `SPLASH_EXPERT_STAGING_LANES=1` changes the staging places, not this arena floor. A new explicitly enforced width-one configuration could theoretically plan around at most 80 distinct experts per eight-row verify, rather than 320; the existing multi-block conservative floor is 128. Modeling 128 slots per multi-block layout and 80 per singleton gives a 1.66 GB arena floor, approximately 5.64 GB below 7.30 GB. This is only arithmetic, not an implemented or safety-validated plan: asynchronous leases, prefetch occupancy, overlapping blocks/commands, one-lane enforcement and allocation refusal must be handled, and 80 slots can leave no headroom for a disjoint next request.

Replaying the same trace with those hypothetical lower floors and 1.70 GB arena, fitting the layout distribution on the same trace, yields 748/6,196 recorded hits (12.07%) vs 4,621/6,196 observed (74.58%). That is 3,873 additional misses among the recorded accesses; formerly resident singleton pools are missing entirely from the trace, and the replay ignores storage scheduling and changed routes. At 2.50 GB it fits 1,779 hits (28.71%); at 3.50 GB, 2,899 (46.79%). This strongly cautions that a nominal 5 GB cache cut could destroy speed, but is not a live throughput prediction. Experiment must use an enforced one-lane plan and held-out real prose with 1,000-token output, and count all seven pools, physical reads and wait time. The fit/replay script is `/private/tmp/analyze_mtp_lane1_budget.rb`, derived from `/private/tmp/analyze_mtp_cache.rb`; the trace is `/private/tmp/qfn-mtp-slot-trace.jsonl`.

### Clairvoyant replacement upper bound for the fitted small layout

For the exact fitted 1.70 GB slot table `128,147,128,134,128,80,80`, replayed only the recorded decode accesses with an idealized Belady eviction: each pool starts for free with its first `capacity` distinct future keys, then evicts the item whose next access is farthest away. This has future knowledge and grants a free perfect initial cache, ignoring prefill cost, leases, staging, concurrent in-flight loads and read latency. It yields 3,216/6,196 hits (51.90%) for the five recorded pools; normal replay for the same capacities yielded 748/6,196. This is an optimistic bound for those fixed capacities and this recorded sequence, not an upper bound for all 1.70 GB allocation tables, cache policies that exploit differing sizes, predictive staging, or other prompts. Two singleton pools were originally resident and have zero route records, so newly streaming them would add unmeasured traffic. The fit/replay is an offline diagnostic, not a throughput result. The script is `/private/tmp/mtp_cache_upperbound.rb`, derived from `/private/tmp/mtp_cache_clairvoyant.rb`; validate and retain the trace and scripts outside `/tmp` before relying on this as durable evidence.

Follow-up: optimize the 1.70 GB slot allocation for the clairvoyant objective itself, instead of using the LRU-fitted table. Enumerated each recorded pool's optimal prewarmed Belady hits at every integer slot count from its 128-slot floor up to the budget, then used dynamic programming over integer slot costs; reserve 80 slots for each formerly resident singleton. This finds `128,128,149,128,128,80,80`, using 1,699,060,254 modeled bytes and yielding 3,317/6,196 hits (53.53%). The same per-pool native payload accounting gives 6,140,800,000 bytes of logical missed payload, versus 3,295,974,400 in the actual larger-cache trace. It is an optimistic, trace-specific ideal with arbitrary free warmup and future knowledge, restricted to those hypothetical floors, per-layout pools and recorded integer per-slot cost; it excludes newly streamed singleton accesses, alignment differences, staging, concurrency, prefetch, and time. It does not bound a different cache representation or predict SSD wait. Reproduction: `ruby /private/tmp/mtp_cache_optimal_budget.rb /private/tmp/qfn-mtp-slot-trace.jsonl`. SHA-256 trace `15c4eb1f2dd58d34b8ff3e1e39ccacfebfe4117a820b95e3ba06c1d04778bc26`; script `68d6480d7bc28d9b227772474fcdbd21fe3fb27bd65c1e9c63b5d2180324bdf7`. Both paths are ephemeral.

### Payload volume on misses

Parsed the same target GGUF's expert projection formats for a representative block in each recorded pool. Each projection has 1,638,400 values. Applying the GGUF block sizes in `GgufFile.hpp` gives native gate+up+down payloads per expert of 2,176,000 / 1,510,400 / 1,971,200 / 1,715,200 / 2,585,600 bytes for pools 0–4. Original recorded misses by pool are 507/158/540/77/293, or 3,295,974,400 bytes of logical missed expert payload. The 1.70 GB LRU replay misses 1847/258/1990/84/1269, or 11,756,646,400 bytes; the optimistic prewarmed Belady table misses 1083/130/1226/21/520, or 6,350,182,400 bytes. The latter is a count-optimal policy, not necessarily byte-optimal; differences in per-pool costs are already reflected here. These totals are payload associated with resident-slot misses, **not measured SSD reads**: staged/source-ready hits, batching, read alignment, prefetch and OS caching change actual I/O, and the two omitted singleton pools add unknown traffic. These values use the non-abliterated target file that generated the trace and one representative block per recorded layout; no live workload claim is made. Scripts in `/private/tmp/mtp_cache_perpool.rb` and `/private/tmp/mtp_cache_upperbound.rb` and the trace are ephemeral.
