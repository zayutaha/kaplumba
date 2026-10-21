# Specification: 4 bpw coherence and memory pressure

Status: **approved; implementation in progress**.

This focused spec depends on `spec/exl3-4bpw-integration` and supersedes that
spec's unfinished coherence, repack acceptance, memory-admission, 16k-memory,
and force-load closure work (T6, T7, T8, T11, T12, and T14) for the production
checkpoint. The format and kernel-matrix requirements already completed there
remain prerequisites and are not reopened.

## Goal

Make `~/.kaplumba/models/Gxma-4-bit-split-repacked` a trustworthy production
checkpoint on the 24 GiB M4 Pro. Its column-major weights must be provably
equivalent to `Gxma-4-bit-split`, and CLI chat, server chat, greedy generation,
and the shipped sampler must produce coherent output. A normal 16k-context load
must add zero system swap, remain in macOS green memory pressure with at least
20% physical headroom, and preserve decode speed within measured run-to-run
spread. The engine must refuse any checkpoint or memory plan that cannot meet
those guarantees unless the operator explicitly uses the diagnostic force-load
override.

## Observed failure and evidence boundary

The motivating forced 32k chat load reported:

- 16,077,993,060 B estimated weights, 4,462,943,880 B KV, and
  3,221,225,472 B reserves;
- 15,682,142,208 B locked and 377,208,832 B left evictable after `mlock`
  returned `errno=35`;
- an 18.443 s load; and
- incoherent sampled output for the prompt `Hey`.

This transcript proves a user-visible failure. It does **not** prove whether the
cause is the repacked bytes, the column-major dispatch, full-model forward math,
chat-template construction, sampler behavior, a race, or memory-pressure page
churn. Each boundary must be isolated before a fix is credited.

The earlier source/repack smoke test compared only one greedy token (`33778`)
for `Say ready.`. That result cannot establish full-logit, multi-token, sampled,
or chat equivalence.

## Non-goals and restrictions

1. No code is implemented as part of writing this specification.
2. No quality loss, requantization, KV-cache quantization, reduced model depth,
   CPU inference fallback, approximate vocabulary head, or changed EXL3 math.
3. No graph-shaped or O(L²) prefill allocation. Scratch remains explicitly
   owned, fixed-size, and independent of context length.
4. No Python in product or engine code.
5. No change to the 3 bpw model's 32k default, output, placement, or performance.
6. No silent context reduction. An unsafe request is rejected with a concrete
   safe retry command.
7. No in-place repair of the current repacked directory. It is untrusted and a
   replacement is published transactionally at a new path before any explicit
   operator-controlled rename or removal.
8. No vision or multimodal inference. Vision tensors remain outside text-model
   copy, pin, Metal residency, and dispatch paths.
9. No claim that `MTLResidencySet::requestResidency` guarantees physical
   residency. Apple documents it as best-effort under current system conditions.
10. No memory claim based on `ru_maxrss`. Physical footprint and system pressure
    come from `/usr/bin/time -l`, `top`, `vm_stat`, `memory_pressure`, and
    `vm.swapusage` as applicable.
11. No throughput claim from a single run. Measurements are interleaved and
    repeated at least three times per condition.
12. No test-coverage claim until the protected branch is sabotaged, the test
    fails with a diagnostic message, and the sabotage is reverted.

## Requirements

### R1 — Separate the failure domains

1. A diagnostic matrix must compare source row-major and regenerated
   column-major checkpoints at these boundaries: decoded tensor values,
   projection outputs, per-layer taps, final raw logits, softcapped logits,
   greedy tokens, sampled tokens, rendered prompts, and user-visible text.
   Logit, activation, and token comparisons include autoregressive decode steps,
   not only the first next-token distribution after prefill. Teacher-forced
   source token IDs are fed to both checkpoints to localize the earliest
   decode-time divergence.
2. Each comparison must report the first divergent tensor, layer, position,
   token, or sampler decision rather than only reporting final text mismatch.
   The T6 diagnostic harness must also accept one explicit prompt override so
   an unexpected CLI divergence can be replayed through prefill and
   teacher-forced decode without expanding every full-corpus run.
3. Every production run must identify the selected kernel route for the tested
   rate, codebook, layout, and query count in machine-readable evidence.
4. NaN and infinity counts must be zero at every captured activation and logit
   boundary.
5. Decode-only fused QKV, O/post-attention transform, and gate/up kernels may run
   only for the K3 MCG shapes they implement and have passed full-model parity
   for. K4 column-major decode must use the ordinary per-projection and
   normalization path until a K4 fused path is independently proven against the
   CPU reference and full-model decode.
6. Buffer-backed GEMV and GEMM must validate and consume the exact packed tensor
   extent. Bytes after a tensor in a shared shard or aligned buffer window must
   not be counted as part of the tensor payload.

### R2 — Regenerate and validate the column-major checkpoint

1. Treat the existing `Gxma-4-bit-split-repacked` as untrusted. Regenerate from
   the validated row-major `Gxma-4-bit-split` into an owned sibling temporary
   directory and publish only after all validation succeeds.
2. For every transformed trellis tensor, prove that tile `(tk, tn)` in the
   source is byte-identical to tile `(tn, tk)` in the destination. Validation
   covers every tile position; three sampled tiles are insufficient.
3. For every non-transformed tensor, including the BF16 embedding, vocabulary
   head side tensors, tokenizer files, templates, and vision tensors, require
   byte-for-byte identity with the source.
4. Validate header lengths, data ranges, 64-byte alignment, shapes, dtypes,
   rates, codebooks, sign representation, tensor counts, shard counts, and total
   byte counts before publication.
5. Emit a versioned manifest containing source identity, BLAKE3-256 source-file digests,
   destination-file digests, format descriptor, transformation version, and a
   per-tensor source/destination relationship. The manifest itself is covered
   by a digest stored outside its own payload.
6. Publication remains atomic and refuses an existing destination. Failure
   removes only the repacker-owned temporary directory and never changes the
   source or an unrelated path.

### R3 — Fail closed when loading a repack

1. A column-major 4 bpw checkpoint must carry the supported manifest. Missing,
   malformed, stale, or mismatched manifests are load errors before Metal setup
   or payload mapping.
2. Load-time verification checks metadata, file sizes and digests, plus a
   deterministic set of tensor/tile probes derived from the manifest digest.
3. Every load recomputes BLAKE3-256 file digests. A prior verification result,
   file timestamp, inode, or size is never sufficient to skip payload hashing.
4. Errors name the first file or tensor, the expected value, the observed
   value, and the required regeneration command.

### R4 — Numeric equivalence

1. CPU decoding of every transformed tile is bitwise identical before and after
   repacking.
2. Metal projection output for representative q/k/v/o/gate/up/down/head shapes
   has relative RMS error no greater than `5e-4` against the independent CPU
   EXL3 reference and no NaN or infinity.
3. On the fixed acceptance corpus, source and repacked final softcapped logits
   have RMS error no greater than `1e-2` and maximum absolute error no greater
   than `5e-2` at every checked position, including teacher-forced decode
   positions after prefill.
4. Argmax tokens must match whenever the source top-1/top-2 margin is at least
   `0.25`. Smaller-margin differences are recorded and replayed through the CPU
   reference before they may be waived.
5. Operations that share the same kernel and reduction order must be bitwise
   identical. A tolerance cannot excuse a route, layout, offset, or scheduling
   mismatch.

### R5 — Coherent greedy and sampled chat

1. The fixed corpus covers greetings, factual questions, arithmetic, structured
   output, Unicode, instruction following, multi-turn reference, reset, and
   prompts near 1k, 2k, 8k, and 16k tokens.
2. Greedy generation is deterministic across processes and source/repacked
   paths for at least 200 generated tokens per prompt.
3. The shipped sampler (`temperature=1.0`, `top_k=64`, `top_p=0.95`) matches the
   CPU sampling reference candidate set, normalized probabilities, RNG state,
   and selected token at every step for fixed seeds.
4. Source and repacked sampled token streams are byte-identical for fixed seeds
   unless an R4-approved near-tie changes the distribution; any exception must
   be individually recorded and manually adjudicated.
5. Exact rendered chat prompts, roles, turn separators, BOS/EOS behavior, and
   reset history are asserted independently of model execution.
6. A manual review of the fixed corpus must find no repetition collapse,
   multilingual fragment soup, broken role text, or visibly incoherent answer.
   Manual review supplements the numeric gates and cannot override them.
7. CLI generation, interactive chat, server chat, and web-backed server chat use
   the same template and sampler semantics.

### R6 — Model-specific context policy

1. The normal default for the 4 bpw production model is 16,384 tokens. The 3
   bpw default remains 32,768.
2. A 32k request remains supported only when admission proves it fits under all
   R7–R11 limits. It is never force-enabled by model metadata.
3. The effective model-specific context limit is used consistently by CLI,
   chat, server status, generation bounds, KV growth bounds, and admission.

### R7 — Adaptive weight residency

1. Build a page-accurate residency plan before loading. It separately accounts
   for layer trellises, vocabulary-head trellis and side tensors, embeddings,
   arena tensors, page overlap, alignment copies, and excluded vision ranges.
2. The required pinned set is selected by measured decode sensitivity. Layer
   trellises remain pinned unless an interleaved test proves a smaller set has no
   statistically significant decode regression or sustained page-in traffic.
3. The vocabulary head remains clean and file-backed. It is unpinned by default
   to reduce wired-memory pressure; `KAPLUMBA_PIN_VOCAB_HEAD=1` restores head
   pinning for comparison. This is a provisional policy until three interleaved
   A/B pairs establish decode impact, sustained model-file page-ins, and swap
   growth at short and 16k context. Revert the default if it violates the
   existing speed or page-in gates.
4. The engine must determine whether the required pinned set can be locked
   before accepting the load. It must not attempt an oversized all-weight lock,
   discover a partial `mlock` failure, and silently continue with an unproven
   evictable remainder.
5. `mlock` ranges are page-aligned, deduplicated, never include the embedding or
   vision bytes beyond measured unavoidable shared boundary pages, and are
   paired with exactly one corresponding unlock.
6. Metal residency-set membership mirrors the GPU-accessible plan but is not
   counted as proof that pages are physically locked. Add/remove/commit,
   queue attachment, and `requestResidency` ordering remain explicit.
7. If the required hot set cannot be secured, normal loading fails before chat
   starts and reports the missing bytes and limiting resource.

### R8 — Embedding, head, and vision boundaries

1. The 2.819 GB BF16 token embedding remains a clean, read-only, zero-copy file
   mapping; it is never copied, pinned, wired, or added to the weight residency
   set. Only requested rows are read.
2. All 356 vision tensors (about 1.151 GB in the installed checkpoint) remain
   excluded from text selection, copy, pin, residency, and dispatch.
3. The vocabulary head is accounted separately from layer trellises and can use
   its own measured pin policy. No policy may change its EXL3 values or math.
   Its on-disk layout must be explicit when it differs from the repacked layer
   default; the current 8 bpw `lm_head` remains row-major and is copied exactly.
4. Placement diagnostics report mapped, copied, pinned, evictable, residency,
   alignment-copy, embedding, head, layer, and excluded-vision bytes without
   overlapping categories being presented as additive totals.

### R9 — KV growth and reset reclamation

1. FP16 KV remains exact and grows on demand from the small initial capacity.
2. Growth uses the smallest policy rung that satisfies the request and bounds
   transient old-plus-new overlap in admission. Old buffers are released only
   after dependent GPU work completes.
3. `/reset` synchronizes outstanding work, replaces oversized full and sliding
   caches with their small baseline capacities, and releases the old buffers.
4. Reset preserves model weights and compiled pipelines, clears positions and
   sampler/history state, and does not change the next clean-session output.
5. Repeated grow/reset cycles must not increase physical footprint, Metal
   allocated bytes, swap, or retained cache capacity.

### R10 — Admission and diagnostic override

1. Admission uses the selected residency plan, exact current KV allocation and
   worst growth transient, fixed scratch/driver allowance, current system state,
   and a 20% physical-memory headroom requirement.
2. Existing swap is diagnostic and never treated as available capacity.
   Acceptance requires zero growth from the stable pre-run baseline; it does not
   require pre-existing system swap to be zero.
3. An unsafe normal load is rejected before payload mapping and prints the exact
   `KAPLUMBA_CONTEXT_LIMIT=<N>` retry command for the largest safe context.
4. `KAPLUMBA_FORCE_LOAD=1` remains an explicit diagnostic override. It bypasses
   capacity rejection only, prints the failed limits, and never counts as an
   acceptance run.
5. An override value other than literal `1` has no effect.
6. By explicit user direction on 2026-10-21, interactive CLI `--chat` (including
   the implicit interactive-terminal chat mode) requests the same admission
   override by default. The override bypasses only the pre-load capacity check;
   the existing full weight-pinning plan remains enabled and every eligible
   page is still attempted. If the OS refuses some page locks, chat may proceed
   with the successfully pinned subset and must report the exact unlocked byte
   count. Normal non-chat loads keep strict complete-pinning behavior. Other CLI
   modes retain normal admission unless the operator sets
   `KAPLUMBA_FORCE_LOAD=1`.

### R11 — Memory acceptance

1. On a stable 24 GiB M4 Pro baseline, a normal 16k run remains at macOS memory
   pressure level 1/green and leaves at least 20% (4.8 GiB) physical headroom
   through load, prefill, decode, idle, and reset.
2. System `vm.swapusage` grows by exactly 0 bytes from pre-run to post-run.
   Process swap-outs reported by `/usr/bin/time -l` must also be zero.
3. After warmup, median model-file page-in rate across fixed six-second samples
   is no greater than the larger of 25 MB/s or twice the interleaved 3 bpw
   control. No sample may coincide with sustained decode collapse.
4. Evidence records `/usr/bin/time -l` peak physical footprint, `top` physical
   memory, `vm_stat`, `memory_pressure`, `vm.swapusage`, locked-byte census,
   Metal allocation census, and cache capacity at 1k, 2k, 8k, and 16k.
5. If 16k cannot meet these limits without violating quality or speed, the spec
   remains incomplete and normal admission rejects the checkpoint.

### R12 — Performance protection

1. Correctness is the first gate. After it passes, decode speed is prioritized,
   followed by TTFT, prefill throughput, and load time.
2. A memory change is speed-neutral only when at least three interleaved A/B
   pairs show no statistically significant regression beyond the combined
   run-to-run spread at short and 16k contexts.
3. Record medians, min/max, and median absolute deviation for load time, TTFT,
   prefill tok/s, decode tok/s, and reset latency.
4. The 3 bpw checkpoint remains bit-exact and shows no statistically significant
   performance, memory, swap, or page-in regression.

### R13 — Short-context 4 bpw decode target

The user raised the target to 15.8 tok/s on 2026-10-20. The focused design and
feasibility gates are in [the follow-up spec](../4bpw-decode-15_8/spec.md).
Earlier 15.7-target measurements remain historical evidence.

1. On the fixed 31-token prompt with 200 greedy output tokens, the freshly
   rebuilt release CLI reaches a repacked-checkpoint decode median of at least
   15.8 tok/s across at least ten interleaved source/repack A/B pairs.
2. The generated source and repacked token-ID streams are identical for all 200
   tokens in every pair; no quality, sampling, or termination behavior changes
   are accepted to reach the speed target.
3. Record medians, ranges, and median absolute deviation for both checkpoints,
   plus per-process swap-outs, selected locked bytes, and system swap delta.
   Reject a pair with incomplete weight pinning, process swap-outs, system swap
   growth, or another model process; force-load results are labeled diagnostic
   and do not satisfy normal memory acceptance.
4. This target applies only to the fixed short-context CLI benchmark. The
   existing short/16k R12 comparisons remain required, but 15.8 tok/s is not a
   16k requirement.

## Acceptance criteria

1. A newly regenerated checkpoint passes complete transform/copy validation,
   publishes atomically, records the copied row-major head layout explicitly,
   and later passes manifest verification at load.
2. Deliberately corrupting one transformed tile, one copied tensor, one manifest
   entry, and the layout label independently causes a diagnostic failure before
   the model becomes ready.
3. The R4 tensor, projection, per-layer, and full-logit thresholds pass for the
   complete acceptance corpus; intentional rate, layout, offset, route, and
   hazard sabotages each make the relevant test fail.
4. Greedy and default sampled CLI/chat/server runs pass R5 for at least five
   prompts and 200 generated tokens each, with exact template and sampler checks
   and recorded manual review.
5. A normal 16k load succeeds without `KAPLUMBA_FORCE_LOAD`, adds zero system
   swap bytes, reports zero process swap-outs, stays green with at least 4.8 GiB
   headroom, and meets the page-in gate.
6. `/reset` returns KV allocation to baseline and five grow/reset cycles show no
   retained-memory staircase or output change.
7. The selected head/layer pin plan passes three interleaved A/B pairs at short
   and 16k context without a statistically significant decode regression.
8. Unsafe 32k and constrained-memory tests reject before payload mapping and
   print an executable safe-context retry command; literal force-load bypasses
   only that rejection and is labeled non-acceptance.
9. CLI, interactive chat, server, and web-backed chat expose the same 16k model
   limit, template behavior, coherent output, and load failure state.
10. All focused and regression suites pass, all coverage claims have recorded
    sabotage failures, and the 3 bpw control remains correct and unchanged.
11. R13 reaches a repacked short-context decode median of at least 15.8 tok/s
    with exact 200-token source/repack identity and valid interleaved telemetry.

## Open questions

None. The user confirmed the revised 15.8 tok/s target applies to the short-context
benchmark only; existing R12 still requires short/16k performance
characterization.
