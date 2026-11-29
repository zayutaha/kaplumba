# T9: the other fixed memory items (research only, 2026-11-29)

Rules followed: no model loaded, no server started, no engine source edited, no worktree needed. Everything below is source reading plus two read-only statistics scripts over the GGUF and the draft safetensors (`/tmp/emb_stats.py`, `/tmp/cb_stats.py`, run with the engine's bundled python because system python has no numpy). Engine source root: `~/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-profile-src/runtime` (abbreviated `RT/` below). Measured numbers come from the real `/status` dump `spec/inkling-studio-head-cache/evidence/t10/status-after.json` (same 17408-ctx, 2-lane service config as today).

No test coverage is claimed anywhere in this file (AGENTS.md section 3): nothing here was built or run against the engine.

## Bottom line

Of the seven items (about 3.2 GB), almost none can be released or paged lazily without a speed loss, and one (the two reserves, 0.80 GB) is not resident memory at all.

```text
item                 size      verdict                                   exact GB saved at no speed cost
embedding table      0.926 GB  GPU needs random rows chosen on the GPU   0 by paging; ~0.23 by lossless re-encode (needs a Metal compiler, none here)
output head          0.318 GB  full read every decode step               0
draft model          0.428 GB  used every decode cycle and every prefill 0 (0.05 by lossless codebook re-encode, hot-loop risk)
pipeline reserve     0.268 GB  plan accounting, not an allocation        0 resident (only governor headroom)
runtime reserve      0.537 GB  plan accounting, not an allocation        0 resident (only governor headroom)
decode scratch       0.047 GB  status says 47 MB, not 0.18 GB             ~0
state pool           0.048 GB  already small                             ~0
```

Everything already goes back to the OS together after `--idle-release` (default 600 s, `RT/metal/MetalBackend.hpp:375`, status `weights.idle_release_seconds: 600`); a process that has sat idle is already at about 44 MB RSS (observed on the running service, pid 23177). So the "fixed" items matter only while the engine is warm.

## Measured facts used below (status-after.json)

- `memory_plan.model.memory`: target_weights 10.4915e9 (non-expert about 1.9e9 plus the 8.59e9 expert cap), draft 0.428e9, vision 0.640e9, lane_state 48.4e6, shared_prefill 1.150e9, shared_decode 47.0e6, pipeline_reserve 268,435,456, runtime_overhead_reserve 536,870,912.
- `memory_audit` (scope `startup_warmup`): backend_allocated 13.281e9 equals categorized (unclassified 0); `device_untracked_bytes` 15,649,264 (15.6 MB).
- `memory_governor`: charged 14.214e9, memory_actual.current 13.424e9: the 0.79e9 gap is the two reserves (0.805e9) charged as if used. Limit 18.25e9, headroom 4.04e9.
- `host_telemetry.phys_footprint` 13.678e9 against backend_allocated 13.281e9: only about 0.40e9 of process footprint is outside Metal buffers (heap, pipeline state objects, tokenizer, caches).
- GGUF tensors (parsed with `/tmp/gg.py` logic): `token_embd.weight` 0.926 GB type 30 (BF16, 201024 x 2304, stored verbatim); `output.weight` 0.318 GB type 13 (Q5_K); `token_embd_norm`, `output_norm` tiny. Data alignment 32; token_embd file offset 330,418,304 (not page aligned: offset mod 16384 = 2176).

## 1. Embedding table, 0.926 GB (BF16, 201024 x 2304)

Allocation
- Plan: `RT/model/GgufImage.cpp:813-815` (`Builder embedding(... "embedding.bin" ...)`, `embedding.embeddingRows("token_embd.weight")`); `embeddingRows` is at `GgufImage.cpp:391-397`, a verbatim `copiedRows` of the stored rows.
- Allocation and write: `RT/model/WeightImages.cpp:15-26` (`WeightImages::load`: `allocateBuffer(..., BufferStorage::Shared)` then `image.write`), i.e. an anonymous shared Metal buffer holding a full copy, counted in `phys_footprint`. Loader hook: `RT/model/Inkling2Loop.cpp:182-184` (`loader.embedding()`, `format.embedding(...)`).
- One copy only: the draft embeds through the same table (`RT/model/Inkling2LoopTarget.cpp:461-465`, `addDraftEmbedding` calls `addEmbedding`).

Touched in steady state?
- Yes, every step, but only a few rows. Gather kernel: `RT/metal/kernels/shared/embedding.metal:8-17` (one thread per output element reads `table[token][dim]`), bound at `RT/ops/Embedding.cpp` (`Embedding::add`, graph.add "gguf_embed_<fmt>").
- Prefill: `RT/model/Runtime.cpp:2326` (`addEmbedding`), tokens written by the host (`Runtime.cpp:1913`, `writePromptRows`). Row ids are known on the CPU there.
- Decode: `Runtime.cpp:3014-3018`, call sites `3336` and `4118`. The ids come from `DecodeTensor::InputTokens`, which the draft's selector writes on the GPU in the same command (`Runtime.cpp:4070-4125` comment: "the draft's part goes to the GPU... the target's part... encoded while the GPU runs the draft"; selector kernels `RT/metal/kernels/decode/sampling.metal`, `draft_select_*`). The CPU does not know the verify-row tokens until the draft part has run.

Can it stay file-backed or be read by the CPU?
1. Mapped file as GPU buffer (no copy): dead, already tried. `spec/ideas-25tps/69-ten-gb-no-loss/implementation_notes.md` lines 181-290 (R7: Metal wires file-backed `newBufferWithBytesNoCopy` buffers; wired memory rose by the full size and swap grew) and `spec/inkling-expert-offload-sweep/implementation_notes.md` lines 81-89 (T7b mapped prepared images: footprint falls but pages move to host cache and pressure shrinks the expert arena; rejected). For 0.93 GB it would simply move the same bytes to "wired / cached files". Also the GGUF offset is not page aligned (mod 16384 = 2176), so it would need an aligned window plus a buffer offset.
2. CPU reads rows straight from the mmapped GGUF (OS pages only the rows it touches): works for prefill (ids known) but not for decode (ids chosen on the GPU inside the command). Making decode wait for them means a GPU-to-CPU round trip inside every cycle (the draft/target two-part command exists precisely to avoid that, `Runtime.cpp:4090-4107`), plus page faults from SSD for cold rows. That violates "speed unchanged". It also saves nothing unless the GPU table is dropped entirely, which decode forbids.
3. Hot-row subset resident, miss rows paged: the GPU cannot take a miss; there is no miss path inside a command. Dead for exactness.
4. Only the 966 padded rows (vocab 201024 vs unpadded 200058) could be dropped: 4.5 MB, and the rows are not zero (checked), so not even free. Skip.

Lossless re-encoding (exact output, new finding, measured read-only)
- BF16 exponent entropy of the table is 2.55 bits; the top 16 exponent values (114..129, contiguous) cover 99.990% of elements; per-row exponent span median 13, p99 19, max 30.
- Ideal entropy coding: 10.55 bits per element (vs 16) = 0.61 GB, saving 0.31 GB. Practical fixed-width scheme: 4-bit exponent index (palette offset 114) + 8 bits sign and mantissa = 12 bits per element = 0.69 GB (saving 0.23 GB), plus a tiny exception list for the 0.010% elements outside the window (about 46,000 elements). Exactness is by construction (bit-identical BF16 after gather); the gather kernel runs a few rows per step so decode and prefill speed should be unchanged.
- Cost: new row format and gather kernel (`embedding.metal`, `gguf_embedding_formats.h`, `ops/Embedding.cpp`, `GgufImage.cpp`), a new weights manifest/cache namespace, exception handling. **Blocker on this box: no Metal compiler (`xcrun metal` absent, see implementation_notes.md T2-T4 build note), so a new kernel cannot be built or tested here.** It could be written but not run until a machine with the compiler is used.
- Risk: medium (format plus kernel plus cache identity). Expected saving 0.23 GB (0.31 with entropy coding, which is harder to random-access).

Verdict: not lazily releasable; the only exact saving is the lossless re-encode, 0.23 GB, blocked on tooling.

## 2. Output head, 0.318 GB (Q5_K, 201024 x 2304)

- Allocation: `GgufImage.cpp:809-812` (`head.bin`, `headImage.quantized("output.weight", ...)`), written by `WeightImages::load` as above; loader `Inkling2Loop.cpp:170-179` (`logitsProjection`, fp32 destination because "bf16 logits would round near-ties together").
- Use: every decode step and every draft cycle. Target: `RT/model/Inkling2LoopTarget.cpp:452` (decode step head) and `QwenTarget.cpp:430-451` (`addHead`, a full vocabulary matvec per row, then `LogitFinish`); first-token selection after prefill `Runtime.cpp:1699-1701`. The draft reuses the same head (`RT/model/DFlashDraft.hpp:261`, `DFlashDraft.cpp:134-140`; it may read only a vocabulary subset via `draftVocabulary` but the target verify rows read all of it).
- Is it needed in full each token? Yes: exact greedy/sampled output needs logits over all 201,024 rows (argmax or softmax mass over the whole vocabulary, plus constrained-decoding masks and the softcap finish). Any partial read (candidate pruning) changes which tokens can win, so it is not exact.
- Lazy or released: no. It is read in full per step (about 0.32 GB read per cycle, one of the main decode bandwidth costs); paging it would put SSD reads on the critical path. Already quantized by the model producer (Q5_K); no further quantization allowed.
- Saving: 0. Padded rows (966) would save 1.8 MB: ignore.

## 3. Draft model, 0.428 GB

- Source: `draft/model.safetensors` is 990 MB BF16; the loader quantizes the layers to AF4G64 (`RT/model/DraftCheckpoint.cpp:30-35`) and stores the two selector codebooks as BF16 (`DraftCheckpoint.cpp:90-91`; `DFlashDraft.cpp:480-488`). Breakdown of the 428 MB: codebooks 2 x 103 MB = 206 MB (predecessor and successor, each 201024 x 256 BF16), layers about 222 MB (5 layers x attention/MLP/conv, 4-bit).
- Allocation: draft images go through the same `WeightImages` (`ModelFactory` `LoadedModel::images` holds target plus draft; `RuntimeResources.mm:632` makes `{model_.images, expertStore}` the releasable set).
- Use: every decode cycle (draft graph runs before every verify, `Runtime.cpp:4070-4107`) and every prefill (draft context capture and rebuild, `Runtime.cpp:2300-2306`, `addDraftCapture`). There is no request mode in the source that runs without it, so it cannot be lazy while a request runs; it is only released with the rest at idle (`--idle-release`).
- Codebooks specifically: `draft_select_edges` (`sampling.metal:1267-1355`) reads 16 + 16x16 candidate rows of rank 256 per proposal row, ids chosen on the GPU by top-16, so the same "GPU picks the row" argument kills paging; they sit in the decode hot loop.
- Lossless re-encode of the codebooks: exponent entropy 2.56 / 2.64 bits, top 16 exponents cover 99.99% / 99.98%; a 12-bit scheme would save about 51 MB total. Exact for output (the draft only proposes, verify gates), but a change in the decode hot loop for 51 MB, and again needs the Metal compiler. Not worth it.
- Verdict: keep. 0 GB at no risk; at most 0.05 GB with a hot-loop kernel edit.

## 4. Pipeline reserve 0.268 GB and runtime reserve 0.537 GB

- Where: `RT/model/Model.hpp:786-787` (`kPipelineReserveBytes = 256 MiB`, `kRuntimeOverheadReserveBytes = 512 MiB`). They enter `RT/engine/MemoryPlan.cpp:257,385-386` (fixed runtime bytes, reduces the dynamic budget and KV capacity), `RuntimeResources.mm:810`, `MemoryGovernor.cpp:177` (charged into the governor), and `MemoryAudit.cpp:150-175` (the audit requires unclassified backend memory plus untracked device memory to stay within the sum, error `RuntimeReserveExceeded`).
- They are not allocations. Nothing in the engine allocates 0.8 GB for them: measured unclassified memory at warm-up is 15.6 MB (backend_unclassified 0, device_untracked 15,649,264), and the whole process outside Metal buffers is about 0.40 GB. Governor "charged" exceeds actual by exactly the reserves (0.79 vs 0.805e9).
- Effect of lowering them: zero change in `phys_footprint` or in the experts arena (cap fixed at 8.59e9 by `--expert-memory`). It would only raise governor headroom and the planned KV capacity by up to about 0.4 to 0.8 GB (more admissible context), which is not the goal of this spec ("lower resident memory"). The 17 GiB limit is not binding at present (headroom 3.76 GiB).
- Risk if tightened: the audit fails startup or later (`RuntimeReserveExceeded`) if pipeline state objects created after warm-up (the audit scope is `startup_warmup`; prefill/vision pipelines compile lazily) exceed the new bound, and the same constants are pinned by the planner tests (`engine-memory-plan`, `memory-audit`). Needs a measured peak untracked figure after vision and prefill have run before touching.
- Verdict: leave as is for this goal; optional later as a capacity (not footprint) change.

## 5. Decode scratch and state pool

- Decode arena: `RT/model/RuntimeArenas.cpp:204-300` (`decodeTensorBytes`). Largest piece is `Logits` = 16 verify rows x 201,024 x 4 B = 12.9 MB (`kDecodeRows = targetVerifyRows = 16`, `Model.hpp:709`, `ExecutionGeometry.h:18`); `/status` plans the whole shared decode arena at 47,038,464 B (45 MiB), not 0.18 GB. I could not reproduce the 0.18 GB figure from the plan; if it came from a per-lane or actual-allocated number, it needs the `memory_actual` breakdown from a live run to attribute (not available without loading).
- Touched every decode step, and the logits are read by the CPU for constrained lanes (`Runtime.cpp:1637,1678`), so it cannot be dropped or deferred.
- State pool: planned `lane_state_bytes` 48.4 MB; actual `state.allocated_bytes` 75.9 MB with 2 idle GDN cells, 2 context windows and 1 draft ring (`/status` `state`). Pools already recycle cells; the idle part would be about 30 MB at best.
- Verdict: together under 0.1 GB, hot path, no action.

## What I could not determine (needs a model load, forbidden here)

- True breakdown of the 0.40 GB of process footprint outside Metal buffers and the peak of untracked memory after vision and prefill pipelines exist.
- Restore time of the 1.9 GB non-expert weights after idle release (affects any proposal to lower `--idle-release`); `/status` `weights.restores` and `restore_failures` would show it.
- Any speed number: no A/B was possible, so every "unchanged speed" statement above is by reading the code path, not measurement.

## Ranked plan (GB saved per unit of risk)

1. Nothing in this group is a free win. The honest answer to R2 for these items is "needed while running; already released at idle".
2. Lower `--idle-release` (launch flag only, no code, zero risk to output): releases embedding, head, draft, expert cache and all non-expert weights after N idle seconds instead of 600. Saves the whole 2.4 GB of non-expert + draft + vision weights at idle, at the price of a restore on the next request (must be A/B measured as first-request TTFT after idle; not measured). This is the only lever that touches all of items 1-3 and costs no engine code. Judge it by TTFT after idle, not by ready footprint.
3. Embedding lossless 12-bit exponent-palette re-encode: -0.23 GB, exact, speed unchanged in principle. Medium effort, medium risk (new format, kernel, cache identity), and blocked here by the missing Metal compiler. Only worth doing if 0.23 GB matters; decide after T5/T10 numbers.
4. Draft codebook re-encode: -0.05 GB, edits the decode hot loop. Do not do.
5. Reserves: 0 GB of footprint, only planning headroom. Do not touch under this spec.
6. Output head, decode/state scratch: no action. Embedding paging, mmap or CPU-gather variants: dead ends (cited above).

Dead ends recorded: file-backed or mapped GPU buffers (prior art, wired memory, expert arena shrink); CPU row gather from the mmap (GPU-chosen ids in decode); hot-row subsets (no miss path in a command); partial head reads (breaks exactness).
