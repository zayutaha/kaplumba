# Technical plan: 4 bpw coherence and memory pressure

## Architecture and data flow

### Interactive chat admission policy

The CLI passes a force-admission option into the model loader only when the
resolved mode is interactive chat (`--chat` or its existing implicit terminal
form). The loader combines that option with the existing literal environment
override. It still builds and applies the normal residency plan, keeping layer
trellises pinned while leaving the vocabulary head unpinned by default. Set
`KAPLUMBA_PIN_VOCAB_HEAD=1` to opt into head pinning; the existing
`KAPLUMBA_UNPIN_VOCAB_HEAD` setting takes precedence. Prompt, benchmark, and
server paths keep their current admission policy. When interactive chat is
force-loaded, a failed OS page lock leaves the affected bytes evictable but does
not abort; the complete pin plan is still attempted and the exact shortfall is
logged. Ordinary loads continue to reject incomplete pinning. No process
environment mutation is needed.

### Checkpoint production and trust

```text
validated row-major source
        |
        v
streaming repacker -> owned temporary directory
        |                 |
        |                 +-> every transformed tile position checked
        |                 +-> every copied file/tensor hashed
        |                 +-> versioned relationship manifest
        v
full temporary-tree verification
        |
        v
atomic publish to a new column-major path
        |
        v
loader manifest verification -> descriptor validation -> admission -> mapping
```

The repacker keeps its current transactional shape but expands validation from
three sampled tiles to a complete positional proof. The source stream is read
in row-major tile order. Each source tile's bytes are written to the calculated
column-major destination index and incorporated into per-tensor source and
destination digests. A verification pass independently walks every destination
position and confirms the inverse mapping. Non-transformed tensors are streamed
through a byte digest and compared against their source counterpart.

The repacked checkpoint uses mixed execution layouts: layer trellises are
transposed to column-major, while the 8 bpw vocabulary head is intentionally
copied row-major because the production head kernel consumes that layout. The
repacker must write this head override into `quantization_config.json` when it
sets the checkpoint-wide layout to column-major. The manifest and loader then
verify the head as a copied row-major tensor; no head payload bytes are
transposed.

The manifest records enough identity to reject an old or mutated output without
opening Metal. It is not a substitute for safetensors validation: the loader
first validates the file tree and manifest, then constructs the existing
fail-closed EXL3 descriptors.

### Correctness localization

Run the source and repacked model serially through `scripts/gpuq try`. For each
fixed prompt, capture deterministic evidence at progressively later boundaries.
After comparing prefill, greedily generate a short source continuation and feed
those same token IDs back to each model one at a time. Capture the per-layer taps
and both logit vectors after every decode input so a later token mismatch can be
localized to its first layer and step:

```text
decoded weight tile
  -> projection output
  -> layer output taps
  -> raw and softcapped logits (prefill and each teacher-forced decode step)
  -> sampler candidates/probabilities/RNG
  -> token IDs
  -> decoded text
```

The first divergence determines the implementation task. A weight/tile mismatch
routes to repacking or packed-view offsets. A projection-only mismatch routes to
column-major dispatch/kernel selection. A later layer divergence routes to
forward scheduling, KV updates, or hazards. Matching logits with mismatched
tokens routes to the sampler. Matching token IDs with bad visible chat routes to
template, history, or decoding.

Decode fusion is format-specific: the current fused QKV and gate/up GEMV entry
points invoke K3 MCG kernels, and the fused O/post-attention transform has only
been proven for K3. The model dispatcher must gate those paths on the supported
K3 rate/codebook and send K4 column-major tensors through ordinary per-projection
GEMVs plus separate norm/residual operations. The teacher-forced decode
comparison identified exact parity when the O/post-attention fusion is disabled
for K4; default dispatch must now encode that safe fallback and pass the same
comparison without diagnostic environment overrides.

Diagnostic taps are test-only or opt-in and cannot add synchronization to the
production path. Each tap run uses one command-buffer completion boundary so
the captured buffer is complete before host comparison.

The T6 harness copies the last query row after each layer into one fixed
`[layers, hidden]` shared buffer, then reads it after the ordinary forward
completion. It captures raw and softcapped logits plus production route IDs for
prefill and teacher-forced decode steps. The first prompt's greedy source tokens
are replayed through the repacked model to distinguish prefill parity from
decode-route or KV-state divergence. The test loads source and repacked
checkpoints serially, retaining only these small CPU results between loads. The
full acceptance comparison must wait until the 16k policy, weight residency,
embedding/vision placement, and KV transition work make a normal admission safe;
a force-loaded diagnostic is not a memory acceptance run.

The T6 harness also accepts `KAPLUMBA_T6_DIAGNOSTIC_PROMPT` to replace the fixed
prompt set with one exact user-supplied prompt. This supports targeted
prefill/decode replay after a CLI mismatch while keeping full-corpus evidence
and the normal acceptance corpus unchanged.

For buffer-backed projections, `QuantizedLinear::packed_len` is the authoritative
tensor extent in 16-bit words. Pass twice that count as bytes to the sliced GEMV
or GEMM entrypoint; never infer the packed tensor's length from the end of its
shard or aligned buffer view. Keep the existing end-of-buffer fallback only for
buffer-backed linears without an explicit length.

### Memory plan

Construct a `MemoryPlan` from header-only checkpoint inspection and host state:

```text
clean mapped pages
  layer trellis: required-hot candidate
  lm_head: separately measured candidate
  embedding: sparse, unpinned
  vision: excluded

anonymous/shared allocations
  non-trellis arena
  alignment copies
  current KV
  peak KV growth overlap
  fixed activation/sampler/command scratch

system allowance
  driver allowance
  20% physical headroom
```

The plan names each pin range and each Metal allocation rather than carrying one
overlapping total. It predicts both steady state and transitions: load, first
prefill growth, KV rung replacement, 16k peak, idle, and reset shrink.

The implementation must not equate Metal residency with locked physical pages.
Apple describes `requestResidency()` as preparatory and potentially deferred
when other applications compete for memory. POSIX `mlock` locks physical pages
and is bounded by process and system wire limits. The planner therefore treats
these as distinct controls and verifies their results separately.

### Context and KV lifecycle

The context policy becomes model-specific. Four-bpw production descriptors
default to 16,384, while the existing 3 bpw default stays 32,768. An explicit
valid `KAPLUMBA_CONTEXT_LIMIT` overrides the default before admission.

KV starts at the existing small capacity and grows along the exact allocation
ladder. Admission includes the transient period in which old and replacement
buffers coexist. `/reset` waits for dependent work, allocates baseline caches,
swaps them into the layers, drops the old buffers, and clears history/sampler
state. This is a capacity shrink, not just a contents reset.

### Product behavior

All entry points consume the same validated model descriptor, context policy,
chat-template renderer, and sampler configuration. The server does not mark a
model ready until manifest validation, admission, weight loading, and a minimal
finite-logit health check succeed. A failed load retains the previous ready
model under existing swap semantics.

## File and module touchpoints

| Path | Current behavior | Intended change |
|---|---|---|
| `crates/engine/src/bin/repack_model.rs` | Streams transpose; checks three decoded tiles per transformed tensor; final publish validation calls metadata inspection | Complete positional transform proof, copied-byte verification, manifest emission, independent pre-publish verification, precise failures |
| `crates/engine/src/exl3.rs` | CPU tile decode and rate-general transpose helpers | Reusable inverse-index/complete validation primitives with overflow checks |
| `crates/engine/src/safetensors.rs` | Header-only selection and format validation | Manifest discovery, full file/tensor identity validation, deterministic probe plan, separate placement classes |
| `crates/engine/src/config.rs` | Global EXL3 descriptors | Model-specific production context policy without changing 3 bpw |
| `crates/kernels/src/linear.rs` | Selects row/column kernels by descriptor and shape | Stable route IDs for every tested production projection; fail closed instead of sending column-major payloads to row-major kernels |
| `crates/kernels/src/linear.metal` | Optimized EXL3 decode GEMV uses row-major tile addressing even when `perm_mode` is set | Use the existing `perm_mode` to select the transposed tile-grid index while preserving within-tile decode and row-major arithmetic |
| `crates/kernels/src/linear_repacked.metal` | Contains specialized and generic column-major kernels | Change only if localization proves a numeric defect; preserve exact EXL3 math and add CPU-oracle coverage |
| `crates/engine/src/model.rs` | Loads after admission; owns scratch, caches, residency set, device sampler | Correctness taps, finite-logit health check, model-specific context, memory-plan enforcement, reset shrink integration |
| `crates/engine/src/weights.rs` | Maps trellises/embedding, attempts to pin all eligible trellis pages, warns and continues on partial lock | Named adaptive pin plan; separate layer/head policies; preflight and fail-closed required-hot locking; exact census |
| `crates/engine/src/admission.rs` | Charges all trellises, requested-context KV, fixed 3 GiB reserves against reclaimable pages | Consume `MemoryPlan`; include growth transient and 20% headroom; actionable retry command; distinguish locks from Metal residency |
| `crates/engine/src/gpu_cache.rs` | Grows buffers on demand; reset clears contents but retains capacity | Exact transition accounting and synchronized shrink-to-baseline operation |
| `crates/engine/src/generate.rs` | Global 32k default plus environment override | Descriptor-aware default and consistent bounds |
| `crates/engine/src/chat.rs` | Loads template and runs pipelined sampler | Exact rendered-prompt fixtures, reset shrink, source/repack token evidence |
| `crates/engine/src/sampler.rs` | CPU/device sampling implementations | Step-level candidate, probability, RNG, and chosen-token equivalence harness |
| `crates/cli/src/{args.rs,chat.rs,main.rs,serve.rs}` | Uses engine defaults and diagnostics | Report effective 4 bpw 16k limit and actionable admission errors consistently |
| `crates/server/src/{api.rs,worker.rs,store.rs}` | Existing model load/status/chat workflow | Same context/template/sampler behavior; no ready state before health check; preserve wire schema |
| `crates/engine/tests/` | Projection and partial real-weight coverage | Repack corruption, full-logit, layer-tap, sampler, placement, KV reset, and memory-plan suites |
| `scripts/gpuq` | Serializes model-loading attempts through the engine lock | Remains mandatory for every real-model run; no locking change |

Unrelated dirty changes currently exist in engine tests/examples and server
files. Implementation must isolate its edits, serialize overlaps, and stage only
files owned by the task being committed.

## Interfaces and formats

### Repack manifest

Use a versioned JSON file such as `kaplumba-repack-manifest.json` with:

- schema version and repacker build identity;
- canonical source and destination EXL3 descriptors;
- source checkpoint identity and relative file list;
- per-file size and BLAKE3-256 digest;
- per-tensor name, source shard/range, destination shard/range, dtype, source
  shape, destination shape, transformation (`copy` or `tile-grid-transpose`),
  rate, codebook, layout, and BLAKE3-256 digests of each tensor's source and
  destination payload bytes. Load-time deterministic probes select tensor
  ranges from the manifest digest and compare their recomputed payload digest
  against the recorded destination digest;
- counts and byte totals by copied, transformed, embedding, head, layer, and
  vision class; and
- a manifest digest stored in a small sidecar so the document cannot attest to
  its own altered contents.

Paths are relative and normalized. Absolute source paths, timestamps, host
names, and secrets are not part of identity. The format is fail-closed: unknown
major versions or decoding-relevant fields are rejected.

### Correctness evidence record

Each real-model comparison writes a plain machine-readable record under the
spec evidence directory with checkpoint digests, binary commit, OS build,
prompt corpus version, sampler configuration/seed, route IDs, tensor/layer
metrics, logits metrics, token IDs, and output text. Large full-logit arrays stay
in temporary evidence artifacts; the checked-in summary contains hashes and
derived metrics.

### Memory-plan diagnostics

The existing human-readable load line is extended without changing server wire
schemas. It reports:

- physical memory and required 20% reserve;
- requested/effective context and safe context;
- steady and transition KV bytes;
- layer/head/embedding/arena/alignment/vision placement;
- required/requested/locked/failed/evictable bytes by pin class;
- Metal residency-set allocated bytes; and
- a ready/rejected/forced decision.

The rejection includes an exact shell assignment and command fragment using the
largest safe context. It never silently retries with a smaller context.

## Fixed acceptance corpus

Store exact prompts and expected structural assertions in repository fixtures:

1. `Hey` — coherent greeting without fragment soup.
2. `The capital of France is` — factual continuation containing Paris.
3. `2 + 2 =` and a multi-step arithmetic prompt — correct numeric response.
4. A JSON-only instruction — parseable JSON with the requested keys.
5. English plus non-ASCII names/scripts — valid UTF-8 and language continuity.
6. A three-turn pronoun/reference conversation — correct retained context.
7. A reset followed by the same first turn — identical clean-session result.
8. Deterministic repeated text expanded to approximately 1k, 2k, 8k, and 16k
   tokens — finite logits, bounded memory, and coherent continuation.

Semantic assertions are narrow and deterministic. Manual reviewers inspect the
complete outputs but do not encode an exact prose answer where many answers are
valid.

## Sequencing and dependencies

1. Freeze corpus, evidence format, and baseline checkpoint identities.
2. Add complete repack validation and manifest publication.
3. Regenerate to a new path and verify it without loading a model.
4. Add load-time trust validation and corruption tests.
5. Build the serialized source/repack localization harness and correct proven
   projection defects.
6. Introduce model-specific context policy, adaptive placement, embedding/vision
   exclusion, and KV transition accounting so whole-model admission is safe.
   The admission ladder's full-cache maximum and initial allocation must use the
   same requested-context clamp passed to runtime cache growth; test context
   boundaries where the next geometric ladder rung exceeds the request.
7. Run the serialized full-model comparison through normal admission; localize
   and correct the earliest remaining divergence.
8. Prove template and sampler parity after logits pass.
9. Integrate CLI/server diagnostics and ready-state behavior.
10. Run correctness acceptance, then memory acceptance, then performance and 3
    bpw controls. Correctness failure stops later claims.

All model loads run through `scripts/gpuq try --`. A status check immediately
precedes each run. Exit 75 is scheduling, not failure. No two model instances
run concurrently, and worktrees use separate `CARGO_TARGET_DIR` values.

## Verification strategy

### Repacker and loader

- Synthetic one-tile, rectangular, asymmetric, maximum-rate, offset, overflow,
  empty, truncated, and multi-shard cases.
- Full installed checkpoint validation without Metal.
- Injected read, write, sync, validation, and publish failures.
- Independent corruption of transformed bytes, copied bytes, header shape,
  layout label, manifest entry, and sidecar digest.
- Sabotage the transpose index and show the complete validator names the first
  wrong tensor/tile.

### Numeric and generation

- CPU versus Metal projection matrices for production shapes and routes.
- Serialized source/repacked per-layer and final-logit comparisons.
- Greedy and sampled generation with fixed seeds, pipeline enabled and disabled.
- Exact prompt-rendering fixtures for first turn, later turns, Unicode, reset,
  and context boundary.
- Sampler CPU/device equality for candidate ordering, top-p cutoff, RNG state,
  repetition handling, and selected token.
- Sabotage rate, layout, packed offset, kernel route, hazard ordering, template,
  and sampler state independently.

### Memory and performance

- Pure unit tests for page-range planning, overlap exclusion, wire-budget
  rejection, context selection, KV steady/transition bytes, and reset capacity.
- Real 1k/2k/8k/16k runs with `/usr/bin/time -l` and system telemetry.
- Three or more interleaved A/B pairs for head pinned/unpinned and any proposed
  layer-pin reduction, with short and 16k decode. Current unpinned default is
  provisional until these measurements are collected.
- For R13, at least ten interleaved short-context source/repack CLI pairs,
  using the fixed `Write a detailed explanation of why the sky is blue.
  Continue until the explanation is complete.` prompt and 200 greedy tokens,
  with exact token-ID comparison, complete pin census, and swap telemetry.
- Five grow/reset cycles and an idle interval after each reset.
- Unsafe 32k and constrained-memory rejection before payload mapping.
- Interleaved 3 bpw control for correctness, speed, memory, and page-ins.

Every coverage claim records its deliberate failure in
`implementation_notes.md` before the task is checked off.

## Risks and fallbacks

| Risk | Response |
|---|---|
| Current repack is correct and corruption is later in forward/sampling | Localization continues boundary by boundary; do not rewrite the repacker without evidence |
| Complete repack validation is slow | Repacking is offline; retain streaming memory bounds and expose progress, never weaken validation |
| A checkpoint-wide column-major label misdescribes the copied row-major head | Persist the explicit head layout override and reject a mismatched manifest before mapping |
| Load-time full digests delay startup | Keep hashing streaming and parallel by shard, report verification time separately, and never weaken the trust gate |
| Unpinning the 1.409 GB head hurts decode or causes page-ins | Revert the default to pinned; keep the explicit comparison switch and pursue KV/system headroom |
| Layer trellis cannot be reduced without decode collapse | Keep all layer trellises pinned; reject when wire or physical budget cannot support the model |
| 20% headroom at 16k is physically unattainable | Normal load remains rejected; do not weaken quality, speed, or memory criteria without a spec amendment confirmed by the user |
| KV shrink adds reset latency | Measure it; reset latency is secondary to released memory and must not affect decode hot path |
| Diagnostic taps perturb scheduling | Use taps only in comparison runs, synchronize explicitly, and verify production output separately with taps disabled |
| Existing server edits overlap required files | Preserve user changes and serialize edits; do not stage unrelated hunks |
| A passing test reaches the wrong route | Assert route identity and sabotage the intended branch before claiming coverage |

## Requirement-to-task mapping

| Requirement | Tasks |
|---|---|
| R1 failure localization and exact packed spans | T1, T6, T6e |
| R2 repack regeneration/validation | T2, T3 |
| R3 load trust | T4 |
| R4 numeric equivalence | T5, T6, T13 |
| R5 coherent chat | T7, T13 |
| R6 context policy | T8, T12 |
| R7 adaptive residency | T9, T14 |
| R8 embedding/head/vision | T9, T10 |
| R9 KV growth/reset | T11, T14 |
| R10 admission/force | T8, T12, T14 |
| R11 memory acceptance | T14 |
| R12 performance/3 bpw | T9, T15 |
| R13 short-context 4 bpw decode target | T15 |
