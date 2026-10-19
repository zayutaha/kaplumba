# Technical plan: Gemma 4 EXL3 4 bpw integration

Production repack-coherence, 16k memory-pressure, adaptive residency, and final
end-to-end acceptance work moved to `spec/4bpw-coherence-memory-pressure` after
the user supplied an incoherent forced-load transcript. This plan remains the
format-integration foundation and historical record.

## Architecture and data flow

```text
model directory
  │
  ├─ config + quantization_config + safetensors headers
  │      inspect only; no Metal context or payload mapping
  │
  ▼
validated QuantizationDescriptor
  nominal=4, per-module rate/layout/codebook/sign form
  text/vision byte census + allocation plan + 16k KV/scratch reserve
  │
  ├─ unsafe capacity ──► fail before payload allocation
  │
  ▼
text selection and placement
  layers/head: validated packed EXL3 views
  embedding: clean sparse file mapping, outside residency
  vision: descriptor only for census; no text runtime resource
  │
  ▼
decode/prefill dispatch
  rate × codebook × layout selects specialized or verified generic kernel
  │
  ▼
CLI / chat / server / web
  unchanged API schemas; shared formatted model descriptor
```

Inspection and admission must precede `MetalContext::new`, model payload mmap,
arena allocation, and residency registration. The inspection pass reads small
JSON files and safetensors headers, builds exact tensor spans, and computes the
allocation plan. The load pass consumes that immutable plan so admission and
allocation cannot disagree about which bytes become mapped, copied, aligned,
pinned, or resident.

## Format contract

### Rates and codebooks

| checkpoint field/marker | validated internal value | restrictions |
|---|---|---|
| `bits: 4` | nominal 4 bpw budget | required for this integration |
| module `bits_per_weight: 1..=8` | `Exl3Rate::Integer(k)` | trellis width exactly `16*k` u16 |
| `head_bits: 5..=8` | head integer rate | must equal head module metadata |
| `codebook: mcg` + `.mcg` marker | `Exl3Codebook::Mcg` | multiplier `0xCBAC1FED` |
| `codebook: mul1` + `.mul1` marker | `Exl3Codebook::Mul1` | multiplier `0x83DCD12D` |
| `codebook: 3inst`, no marker | `Exl3Codebook::Plain` | `plain` accepted only as legacy alias |

The current loader treats top-level `bits` as every layer's rate and hardcodes
`Exl3Codebook::Mcg` while constructing model linears. Replace that with a
validated descriptor per quantized module. A nominal 4 bpw recipe can therefore
contain promoted modules without being rejected or mis-dispatched.

### Sign tensors and output scales

Upstream accepts either packed `su`/`sv` or unpacked FP16 `suh`/`svh`. Validation
requires exactly one input representation and exactly one output
representation. `out_scales` values `auto`, `always`, `never`, and `yaqa` are
metadata descriptions; actual presence and dimensions of `sv`/`svh` govern the
executable tensor after consistency checks. Unknown modes fail until their
storage semantics are researched.

### Layout

The source layout is row-major. Kaplumba's `colmajor` layout transposes the
first two dimensions of every layer trellis while copying each packed tile
verbatim. Tile size is derived from that module's rate. The language head stays
row-major under the current global-layout convention, matching existing loader
behavior. Runtime dispatch receives the module layout explicitly; it never
infers layout from tensor width.

## Placement and offload design

### Token embedding

Keep `model.language_model.embed_tokens.weight` as a read-only zero-copy view of
the safetensors shard. Page-align the Metal view while carrying the tensor's
byte offset separately. Apply `MADV_RANDOM`; do not call `mlock`, copy it into
the arena, add it to the residency set, or stage a row through the CPU. Expose a
placement census so tests can assert all five properties. The expected working
set is one 10,752-byte BF16 row per token for the installed shape
`[262144, 5376]`.

### Vision tensors

`load_text_selection` recognizes both `model.vision_tower.*` and
`model.embed_vision.*`. Keep only header descriptors and byte totals for these
ranges. A retained shard mapping may cover their virtual addresses because a
text tensor shares the file, but no vision range enters `LoadedTensor`, arena
copy plans, `mlock` ranges, Metal views, residency sets, or command encoders.
Tests must distinguish virtual mapping from resident/faulted bytes.

### Packed text weights

Layer trellises are the per-token streaming hot set and cannot be blindly
offloaded: repository history measured a collapse to about 1.4 tok/s with
3.9 GiB swap when hot layer pages were reclaimable. Keep placement policy
explicit in the allocation plan. The head may remain file-backed if the
interleaved memory/page-in test proves it stays cached. Alignment copies are
charged as anonymous memory and are forbidden for the fully 64-byte-aligned
installed checkpoint.

## Admission model

Admission uses:

```text
peak = anonymous weight arena
     + alignment copies
     + pages requested/wired for packed weights
     + selected-context FP16 KV reserve
     + fixed activation/sampler/command scratch
     + empirically measured Metal/driver overhead
     + system reserve
```

The context ceiling is `KAPLUMBA_CONTEXT_LIMIT` (64–32768; default 32768) and
is shared by model cache bounds, generation, and chat. Available supply is read
from `vm_stat`'s free, inactive, and purgeable counters; active, wired, and
compressor pages are excluded. Current swap is captured for diagnostics and is
never credited as supply. The initial conservative policy adds 1 GiB for
Metal/driver/scratch overhead and 2 GiB of system reserve; these are provisional
until they are reconciled with `/usr/bin/time -l`, system wired memory, and
`vm.swapusage`. `ru_maxrss` is diagnostic only. Packed trellis residency is
estimated from payload ranges plus one VM page per range; other loaded tensors
are charged as arena payload plus 64-byte per-tensor alignment. KV bytes use
the exact 1.25x cache growth ladder, layer geometry, and the live 1024-token
prefill chunk progression. Derive the largest safe context monotonically from
that same KV formula. An unsafe request fails before model payload mapping. Do
not silently reduce the requested context. The explicit `KAPLUMBA_FORCE_LOAD=1`
override skips only the capacity rejection; it retains the configured context,
prints the same estimate with an override diagnostic, and may cause system
swap or load failure. It is excluded from the zero-swap acceptance run.

The installed checkpoint's static census is 20.041 GB total: 18.890 GB text,
1.151 GB vision, 2.819 GB BF16 embedding, 14.643 GB layer trellises, and
1.409 GB head trellis. These categories overlap as expected. The admission
model must use placement categories, not add overlapping totals.

## Repacker design

1. Inspect and validate the source using the same descriptor as runtime.
2. Refuse a destination that already exists.
3. Create a uniquely identified sibling temporary directory.
4. Copy harmless metadata and non-transformed tensors, including vision bytes.
5. Rebuild safetensors headers with at least 64-byte payload and tensor
   alignment.
6. Transpose each layer trellis grid using that module's validated tile width;
   leave the head row-major.
7. Write `layout: "colmajor"` only after every required layer trellis was
   transformed and counted.
8. Re-open the temporary checkpoint and verify index totals, headers, offsets,
   shapes, dtype, metadata, byte equality for copied tensors, and deterministic
   sampled CPU decodes for transformed tensors.
9. Flush files and the directory, then atomically rename the temporary directory
   to the final destination.
10. On a later invocation, remove only a temporary directory carrying this
    repacker's ownership marker and restart; never resume incomplete shards.

No final path is visible before verification. A failed run leaves the source
and any pre-existing unrelated path untouched.

## Kernel and dispatch design

Keep the current specialized MCG paths for performance. Add or validate a
generic row-major and column-major route whose parameters include encoded rate
and codebook. `3inst` maps to the internal plain decoder; `mul1` uses its exact
upstream integer formula. Fused 3 bpw MCG paths remain guarded by their existing
rate/codebook/layout predicates.

Every dispatcher returns a structured route identifier in test/diagnostic
builds. Tests assert the route and numeric output; a passing numeric test that
never reached the intended kernel does not establish coverage. Prefill tests
cover both the small-batch MRHS decision and the large-batch GEMM fallback,
including explicit decline for unsupported specialized combinations.

## Product surface

Create one formatter from the validated descriptor, used by CLI diagnostics and
the existing server/catalog display-name strings. Keep wire structs unchanged.
The server validates a candidate before transitioning from loading to ready; a
failed swap retains the previously active model according to existing worker
semantics. Web UI continues rendering `model_name`, now containing the richer
display label.

## File and module touchpoints

| path | current behavior | intended change |
|---|---|---|
| `crates/engine/src/config.rs` | accepts several names but current-checkpoint gate requires MCG; top-level rates dominate | canonical codebook parser, nominal/per-module rules, harmless-unknown policy |
| `crates/engine/src/safetensors.rs` | validates MCG marker and equal global/module rates; filters vision | descriptor construction, all marker rules, packed/unpacked signs, per-module rates, placement census |
| `crates/engine/src/model.rs` | builds every loaded linear as MCG and uses checkpoint-wide layer/head rates | consume per-module descriptors; pre-allocation admission; expose format label |
| `crates/engine/src/weights.rs` | maps embeddings and trellises; residency logic is complex and historically fragile | allocation-plan enforcement; embedding/vision exclusion proofs; honest mapped/copied/pinned/resident accounting |
| `crates/engine/src/exl3.rs` | CPU codecs and a 3-bpw-width colmajor reorderer | upstream fixture parity and rate-general tile-grid transpose |
| `crates/engine/src/bin/repack_model.rs` | deletes destination, transposes only width 48, labels output colmajor unconditionally | transactional, rate-general, fail-closed repack and post-write validation |
| `crates/kernels/src/linear.rs` | generic codebook slots exist; fast paths often require MCG/3 bpw | explicit per-module routing and diagnostic route IDs |
| `crates/kernels/src/linear.metal` | row-major generic decoder plus specialized families | prove or complete integer/codebook matrix for decode and prefill |
| `crates/kernels/src/linear_repacked.metal` | optimized colmajor families are chiefly MCG-specific | verified generic colmajor route for all required codebooks/rates |
| `crates/cli/src/main.rs`, `chat.rs`, `serve.rs` | model path only in diagnostics | shared descriptor label and consistent validation errors |
| `crates/server/src/api.rs`, `worker.rs` | directory-name catalog and model status | existing-string display label; failed-load state correctness |
| `crates/web-ui/src/app.rs` | renders existing `model_name` | verify rich label without protocol change |
| `crates/engine/tests/` | partial rate-4, codebook, offload, memory, and dispatch probes | consolidated acceptance and sabotage-validated coverage |

Server files currently contain unrelated user edits. Implementation must rebase
or serialize changes and must not overwrite them.

## Sequencing

1. Freeze the format descriptor and validation errors.
2. Wire per-module codebook/rate descriptors into row-major decode and prefill.
3. Complete the synthetic variant matrix and sabotage routing tests.
4. Make the repacker transactional and rate-general.
5. Complete column-major generic routing and repack equivalence.
6. Lock embedding/vision placement invariants and accounting.
7. Add admission before allocation and reconcile it with physical telemetry.
8. Integrate descriptor labels through existing product strings.
9. Run the real-checkpoint correctness, quality characterization, 16k memory,
   performance, and 3 bpw regression gates.

GPU stages use `scripts/gpuq try`. A busy/low-memory result is scheduling, not a
test failure; CPU work proceeds and the GPU stage is retried later.

## Risks and fallbacks

| risk | response |
|---|---|
| The 19 GB checkpoint cannot meet 16k/zero-swap on a 24 GiB system | optimize placement without touching quality or KV precision; if still unsafe, admission rejects it and the spec remains incomplete rather than claiming success |
| File-backed hot layers saturate SSD despite zero process swaps | enforce the steady page-in gate; keep hot layer trellises resident or reject the load |
| Column-major generic kernels are too slow | correctness route remains valid; record the cost because 4 bpw has no speed gate |
| Packed `su`/`sv` support changes rounding | decode them to the same exact FP16 values as upstream fixtures; block promotion on any mismatch |
| Codebook metadata and marker disagree | fail before allocation; never guess |
| Repacker interruption or disk exhaustion | temporary sibling never becomes final; next run cleans only owned temporary output and restarts |
| Independent CUDA runtime is unavailable on M4 | use pinned upstream source fixtures plus separate CPU math and state the missing full-engine oracle |
| Existing dirty server work overlaps implementation | preserve user edits and serialize those file changes |
| A test passes through the wrong kernel | require route identity and sabotage the intended branch before making a coverage claim |

## Requirement-to-task mapping

| requirement | tasks |
|---|---|
| R1 format and validation | T1, T2 |
| R2 execution matrix | T2, T3, T4 |
| R3 layouts and repacker | T5, T6 |
| R4 embedding and vision offload | T7 |
| R5 admission and 16k memory | T8, T12, T14 |
| R6 product integration | T9, T11 |
| R7 correctness and quality | T3, T4, T6, T10, T11 |
| R8 performance and 3 bpw protection | T12, T13 |
