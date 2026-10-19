# Spec: Gemma 4 EXL3 4 bpw integration

Status: **implementation in progress; acceptance is incomplete**. T1–T5 are
complete. EXL3 loading/repacking, placement diagnostics, offload boundaries,
catalog labels, and focused real-weight decode/prefill paths are implemented.
Pre-load memory admission, full end-to-end/browser validation, stress and
zero-swap acceptance, regression proof, and several sabotage/failure-path tests
remain open. The production repack-coherence and memory-pressure closure is now
owned by `spec/4bpw-coherence-memory-pressure`; completed format/kernel work in
this spec remains a prerequisite. See `tasks.md` for historical task status.

This spec supersedes `spec/shim-exl3-4bpw`. It also reconciles the later but
unmerged `spec/exl3-4bpw-support` history at commit `f70275b` with the current
branch at `a5a172b`. No implementation status or test claim is inherited from
either document.

## Goal

Make any compatible Gemma 4 text checkpoint whose nominal EXL3 layer budget is
4 bpw a first-class Kaplumba model. Kaplumba must detect and validate the
checkpoint from metadata, execute row-major source and column-major repacked
layouts through the CLI, chat, server, and web model picker, preserve the
checkpoint's EXL3 math, and fail before allocation when the requested context
cannot run safely. On the target 24 GiB M4 Pro, a successful 16k run must add no
process or system swap, must avoid sustained model-file page-in traffic, and must
leave the current 3 bpw path correct and statistically unchanged.

## Definitions

- **Compatible Gemma 4** means the existing dense 60-layer Gemma 4 text graph
  and tensor naming accepted by `Gemma4Config::validate_current_checkpoint`.
  Supporting another architecture or a vision forward pass is outside scope.
- **4 bpw checkpoint** means `quant_method: "exl3"`, a nominal top-level
  `bits: 4`, and integer per-module EXL3 rates in `1..=8`. The top-level rate is
  a budget/summary; `tensor_storage[*].bits_per_weight` is the executable rate
  after validation. A higher-precision language head is expected and supported
  at integer rates `5..=8`.
- **Upstream codebooks** means the three names in ExLlamaV3 at research commit
  `a3bfbfd`: `mul1`, `mcg`, and `3inst`. Kaplumba maps `3inst` to its internal
  `Plain` decoder. The spelling `plain` may be accepted only as a documented
  backward-compatible alias; emitted metadata uses `3inst`.
- **Row-major** means the upstream EXL3 trellis tile grid as exported. **Column-
  major** means Kaplumba's transposed layer-tile grid. `lm_head` remains
  row-major unless metadata grows an explicit per-module layout; a global
  `layout: "colmajor"` continues to mean column-major layer linears with the
  documented row-major head exception.
- **Offloaded embedding** means the BF16 token table remains a clean,
  read-only, file-backed mapping; it is not copied into the anonymous weight
  arena, wired, pinned, or included in the Metal residency set. The embedding
  kernel directly reads only the requested row through a zero-copy Metal view.
- **Excluded vision tower** means vision tensors may share mapped shard files,
  but their byte ranges are never selected as text weights, copied, faulted in
  deliberately, pinned, registered for residency, or dispatched during text
  inference.

## Non-goals and restrictions

1. No GPTQ, AWQ, GGUF, MLX affine, or other non-EXL3 4-bit format.
2. No non-Gemma-4 architecture and no multimodal or image inference.
3. No quantized token embeddings in this integration; compatible checkpoints
   retain BF16 embeddings.
4. No fractional EXL3 rates. Upstream restricts half-integer rates to `mul1`,
   but the user selected the engine's integer `1..=8` matrix for this spec.
5. No KV-cache quantization, request batching, multi-user scheduler, speculative
   quality loss, dense reconstructed weights, or Python product code.
6. No O(L²) attention scores, graph-shaped scratch, retained transient pool, or
   context-sized scratch outside the existing KV cache. Prefill remains online
   softmax with an O(L) working set and fixed scratch.
7. No silent downgrade of rate, codebook, layout, sign representation, tensor
   shape, or missing marker. Unsupported decoding metadata is a load error.
8. Unknown optional metadata is preserved and may be ignored only when it
   cannot affect tensor decoding, placement, model structure, or generation.
9. No API schema change. Quantization details use existing display-name strings
   and CLI diagnostics.
10. No claim that 4 bpw is faster than 3 bpw. Four bpw moves more weight bytes;
    this integration records performance and does not impose a 4 bpw speed gate.
11. No weakening of current 3 bpw correctness, placement, residency, context,
    or throughput behavior.
12. No mutation of a source checkpoint and no partial output published as a
    valid repack.

## Requirements

### R1 — Format discovery and fail-closed validation

1. The existing `--model <directory>` path automatically detects EXL3 from
   `config.json` and `quantization_config.json`; no quantization flag is added.
2. The loader accepts nominal 4 bpw Gemma 4 checkpoints using `mcg`, `mul1`, or
   `3inst`, with integer per-module rates `1..=8` and a head rate `5..=8`.
3. Per-module rate, trellis width, stored byte count, safetensors dtype, sign
   representation, codebook marker, multiplier, and layout must agree. The
   executable descriptor is constructed only after all checks pass.
4. `mcg` requires exactly the upstream MCG marker/multiplier; `mul1` requires
   exactly the upstream Mul1 marker/multiplier; `3inst` requires neither marker.
   Both markers, a wrong marker, or a metadata/marker disagreement are errors.
5. Both unpacked `suh`/`svh` and upstream packed `su`/`sv` signs are accepted
   only when their dtype, length, and exclusivity are valid. A missing input or
   output sign representation is an error.
6. Unknown decoding-relevant values are rejected before Metal context, shard
   mapping, arena allocation, or GPU lock acquisition where inspection permits.
   Errors name the field, module, observed value, and accepted values.

### R2 — Correct execution for all supported variants

1. Decode and prefill dispatch use each module's validated rate, codebook, and
   layout; no checkpoint-wide constant may overwrite a per-module rate.
2. CPU and Metal references cover the cross product of integer rates `1..=8`,
   codebooks `{mcg, mul1, 3inst}`, layouts `{row-major, column-major}`, packed
   and unpacked signs, aligned and legal unaligned safetensors offsets, and
   tail/boundary shapes used by Gemma 4.
3. Specialized MCG kernels may remain fast paths. `mul1` and `3inst` may use a
   generic kernel, but every fallback must be explicit, correct, and observable
   in dispatch tests.
4. Unsupported fused paths must decline to a verified generic path. They must
   not reinterpret a different codebook or layout.
5. Greedy decoding is deterministic for a fixed checkpoint, prompt, context,
   binary, and device.

### R3 — Row-major loading and column-major repacking

1. A valid upstream row-major checkpoint loads directly without conversion.
2. The repacker derives tile width from validated per-module integer rates
   (`16 * bits` u16 words per 16×16 tile) and never hardcodes the 3 bpw width.
3. Layer trellis tensors are transposed losslessly to column-major; the head
   remains in its documented row-major layout. Shapes and metadata describe the
   bytes actually written.
4. Every output tensor begins at an offset that satisfies the strongest active
   Metal binding requirement, at least 64-byte alignment for this format.
5. Repacking writes a sibling temporary directory, validates all tensor bytes,
   headers, offsets, shapes, rates, codebooks, and sampled decoded tiles, then
   atomically publishes the destination. The command refuses an existing final
   destination. On restart it removes only its own identified temporary output
   and starts again; it does not resume partial shards.
6. Unknown harmless metadata and every tensor not transformed, including vision
   tensors, are preserved. The source directory is never modified.
7. Any unsupported or malformed trellis aborts the whole repack. A mixed or
   falsely labeled output is never published.

### R4 — Embedding and vision offload invariants

1. The BF16 token embedding remains file-backed, read-only, unwired, unpinned,
   and excluded from the Metal residency set in every layout and codebook.
2. Embedding lookup reaches the correct row despite page-aligned zero-copy view
   offsets. Sparse lookup must not introduce a CPU-to-GPU copy per token.
3. The loader applies random-access VM advice to the embedding where supported;
   advice failure is reported without changing numerical correctness.
4. Vision tensor names and byte ranges are counted for diagnostics but excluded
   from text tensor descriptors, allocation plans, residency ranges, and GPU
   dispatch. Shared shard mappings do not authorize touching vision pages.
5. Repacker and residency changes must include tests that deliberately place an
   embedding or vision range adjacent to a trellis page and prove outward page
   rounding does not wire or register the excluded range beyond unavoidable
   shared boundary pages, which must be measured and reported.

### R5 — Memory admission and 16k operation

1. Before model allocation, admission computes a conservative peak from the
   validated text allocation plan, selected context's FP16 KV reserve, fixed
   scratch, alignment copies, Metal allocations, and a measured system reserve.
   It must account for driver-wired file-backed pages rather than relying on
   `ru_maxrss` or process `phys_footprint` alone.
   The selected limit is `KAPLUMBA_CONTEXT_LIMIT` (64–32768, default 32768).
   Current policy budgets 1 GiB for driver/scratch overhead and 2 GiB for
   system reserve; these allowances remain provisional until reconciled with
   the 16k physical-footprint and wired-page measurements in criterion 5.
   Available supply comes from `vm_stat` free, inactive, and purgeable pages;
   active, wired, and compressor pages are excluded. Swap is reported with the
   estimate and never treated as available memory.
2. If the requested context cannot fit safely, loading fails before mapping or
   allocating model payloads. The error reports requested context, estimated
   peak, available supply, reserve, and the largest safe context.
3. A successful 16k single-user run on the target M4 Pro adds zero process swap
   operations and zero system-wide swap bytes from pre-run to post-run after the
   machine is brought to a stable baseline.
4. Kernel memory pressure remains level 1 throughout the accepted run. After a
   30-second warmup, model-file page-ins must not show sustained eviction: the
   median of fixed six-second samples must be no more than the larger of 25 MB/s
   or twice the interleaved 3 bpw control.
5. Peak memory is reported with `/usr/bin/time -l` physical footprint plus
   system wired/unused/pressure telemetry. `peak_resident_pages_bytes` is never
   presented as total model memory.
6. Prefill scratch remains fixed across 1k, 2k, 8k, and 16k prompts; only KV and
   input/output lengths may grow with context.
7. `KAPLUMBA_FORCE_LOAD=1` explicitly bypasses only the pre-allocation capacity
   rejection for an operator-requested load. It does not change the context
   limit or memory estimate, and it may cause system swap or load failure. The
   default path continues to reject an unsafe request. A forced run does not
   count toward the zero-swap acceptance criteria above.

### R6 — Product integration and observability

1. CLI generation, interactive chat, server loading, API-driven model swapping,
   and web model discovery all load the same validated descriptor and produce
   the same deterministic greedy tokens.
2. Existing API request and response schemas remain unchanged.
3. Existing display strings show `EXL3`, nominal layer budget, actual head rate,
   codebook, and source/repacked layout, for example
   `Gxma-4-bit-split · EXL3 4/8 bpw · MCG · row-major`.
4. CLI diagnostics report the same descriptor and the offload census: text and
   vision bytes, mapped embedding bytes, arena bytes, pinned bytes, residency
   bytes, and any alignment-copy bytes.
5. Invalid checkpoints fail consistently through every entry point and never
   leave the server claiming that a model is ready.

### R7 — Correctness and quality evidence

1. CPU-reference, Metal-output, logit, and deterministic greedy-token checks are
   required. Synthetic numeric fixtures must be derived from upstream EXL3
   formulas and marker rules, not only from Kaplumba's encoder.
2. The installed `~/.kaplumba/models/Gxma-4-bit-split` is the full-model MCG
   acceptance checkpoint. At research time it contains 410 rate-4 modules and
   one rate-8 head and is fully 64-byte aligned.
3. `mul1` and `3inst` receive real packed upstream tensor fixtures plus the full
   synthetic matrix. A full Gemma 4 checkpoint for each codebook is desirable
   but is not falsely required when no such checkpoint or CUDA oracle exists on
   the M4 machine; this limitation must appear in the final notes and UI support
   claims must stay within the evidence.
4. Where a runnable independent engine exists, compare the identical checkpoint
   and prompt. ExLlamaV3 is the format authority but its CUDA runtime cannot run
   on this M4; upstream source vectors and a separate CPU reference are the
   mandatory local oracle.
5. Compare the 4 bpw checkpoint with the current 3 bpw checkpoint on a fixed
   prompt corpus and report top-1 agreement and logit-distance metrics as
   characterization only. It is not an integration gate.
6. Every test cited as covering a branch must be sabotaged, observed failing
   with a diagnostic message, reverted, and recorded before a coverage claim is
   made.

### R8 — Performance characterization and 3 bpw protection

1. Measure 4 bpw load latency, 1k/2k/8k/16k TTFT and prefill tok/s, and decode
   tok/s at short and 16k context. No 4 bpw speed threshold applies.
2. Measurements use `scripts/gpuq`, a separate `CARGO_TARGET_DIR` in worktrees,
   one model process, interleaved A/B ordering, medians, and spread.
3. The 3 bpw checkpoint remains bit-exact on its existing deterministic gates.
   Its load, prefill, decode, memory, swap, and page-in results show no
   statistically significant regression beyond the measured run-to-run spread.

## Acceptance criteria

1. The loader accepts the installed 4/8 bpw MCG row-major checkpoint and reports
   its descriptor exactly; corrupt rate, marker, multiplier, sign, shape, byte
   count, layout, and unknown decoding-field fixtures fail before allocation.
2. The complete synthetic matrix in R2 passes CPU-versus-Metal decode and
   prefill comparison. Every claimed routing branch has recorded sabotage
   evidence.
3. A direct source load and a validated column-major repack produce equivalent
   logits within the documented operation-level tolerance and identical greedy
   tokens on the fixed corpus.
4. A killed or malformed repack leaves no final destination; a valid repack
   preserves the source, copies harmless metadata and vision tensors, aligns all
   output tensors, and passes full structural plus sampled numeric validation.
5. Runtime evidence proves the 2.819 GB embedding is mapped/unwired/outside the
   residency set and that all 356 vision tensors (1.151 GB in the installed
   checkpoint) contribute zero selected, copied, deliberately pinned,
   residency, and dispatch bytes during text inference. Any unavoidable
   page-rounded overlap at an adjacent text range is reported separately by
   exact page and byte count.
6. The target M4 Pro completes a 16k prefill plus at least 128 greedy decode
   tokens with zero process and system swap growth, pressure level 1, bounded
   page-ins under R5, no NaN/Inf, coherent text, and a recorded physical-memory
   trace. A separate over-capacity case is rejected before payload allocation.
7. CLI, chat, server model swap, and web discovery load the checkpoint and show
   the agreed descriptor without changing API schemas.
8. The 4 bpw versus 3 bpw quality and performance tables are recorded without a
   speed or cross-quantization quality pass/fail claim.
9. Interleaved 3 bpw controls remain bit-exact and show no statistically
   significant regression beyond their measured spread.
10. All implementation tasks are complete with per-task tests, sabotage logs,
    notes, and commits; the repository-wide checks required by the final task
    pass.

## Open questions

None. The user confirmed the scope and the embedding/vision policy before this
folder was created.
