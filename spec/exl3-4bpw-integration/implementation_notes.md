# Implementation notes: Gemma 4 EXL3 4 bpw integration

Implementation handover log. Work is in progress; no claim of full spec
acceptance is made. The historical research baseline below is retained as it
was written; later implementation notes record subsequent checkouts and test
results.

## Research baseline — 2026-10-19

- Current checkout: `a5a172b20020793662f56955e6cdf6b34e0df994`, branch
  `stepwise-clean-3724c01`.
- The worktree was already dirty in engine tests/examples and server files.
  This spec changed none of those files. `crates/server/src/api.rs` and
  `crates/server/src/worker.rs` are likely future touchpoints and must preserve
  the user's overlapping edits.
- Hardware: Apple M4 Pro, 20 GPU cores, 24 GiB unified memory.
- No live model run was attempted. Two mandatory `scripts/gpuq status` checks
  reported only 0.1 and 0.3 GiB `top` unused and 1718 MiB existing system swap,
  below AGENTS.md's approximately 14 GiB safe-load threshold. This is a
  scheduling/environment limitation, not a model result.

## Installed checkpoint census

Model: `~/.kaplumba/models/Gxma-4-bit-split`.

Metadata read directly from `quantization_config.json`:

```text
quant_method=exl3  version=0.0.38  bits=4.0  head_bits=8
codebook=mcg       layout=<absent/row-major>  out_scales=always
410 modules at 4 bpw; 1 lm_head module at 8 bpw
MCG multiplier 3417055213 (0xCBAC1FED) on all 411 modules
```

Safetensors headers were streamed with `od`, `dd`, and `jq`; no payload was
loaded:

```text
2422 tensors, every absolute tensor offset mod 64 = 0
total payload       20,041,212,740 B  (20.041 GB)
text payload        18,889,725,668 B  (18.890 GB; 2066 tensors)
vision payload       1,151,487,072 B  ( 1.151 GB; 356 tensors)
BF16 embedding       2,818,572,288 B  ( 2.819 GB)
layer trellises     14,643,363,840 B  (14.643 GB)
lm_head trellis      1,409,286,144 B  ( 1.409 GB)
```

The categories overlap: text includes embedding, layer trellises, head, signs,
and norms. Admission must classify placement once rather than add these totals.

## Current-tree findings

1. `crates/engine/src/config.rs:254-282` accepts supported integer rates but
   `validate_current_checkpoint` still rejects every non-MCG checkpoint.
2. `crates/engine/src/config.rs:383-491` recognizes internal strings `plain`,
   `mcg`, and `mul1`, but upstream's public third codebook name is `3inst`, not
   `plain`.
3. `crates/engine/src/safetensors.rs:535-631` requires layer module rates to
   equal the top-level rate, validates only the MCG marker, and therefore cannot
   load upstream per-tensor recipes or Mul1/3inst safely.
4. `crates/engine/src/model.rs:4308-4469` obtains layer/head rates from top-level
   metadata and constructs all linears with `Exl3Codebook::Mcg`. Lower-level
   generic kernel plumbing does not make a checkpoint loadable by itself.
5. `crates/kernels/src/linear.rs:714-725` and `:1934-1936` allocate dispatch
   families for MCG, Plain, and Mul1. Multiple optimized paths later in the file
   correctly restrict themselves to MCG/3 bpw. Integration must preserve those
   declines and make the generic route observable.
6. `crates/engine/src/bin/repack_model.rs:1-75` deletes the destination before
   work, unconditionally writes `layout: colmajor`, and documents only 3 bpw.
   `:226-260` transforms only trellises whose final dimension is 48.
7. `crates/engine/src/exl3.rs:828` still exposes a reorderer whose assumptions
   are tied to the current 3 bpw path.
8. `crates/engine/src/weights.rs:718-795` already maps the BF16 embedding instead
   of copying it and maps trellises by default. `:922-925` applies embedding
   advice before trellis pinning. `:964` explicitly states the embedding must
   remain offloaded.
9. `crates/engine/src/safetensors.rs:453-518` excludes
   `model.vision_tower.*` and `model.embed_vision.*` from text selection. The
   installed checkpoint contains 356 such tensors. Tests must prove their ranges
   are not copied, pinned, registered, or dispatched, even if their shard stays
   virtually mapped for neighboring text tensors.
10. Model discovery currently lists directory names only
    (`crates/server/src/api.rs:303-332`), while the web UI already renders the
    existing `ModelStatus.model_name` string (`crates/web-ui/src/app.rs:926-935`).
    A richer existing string can satisfy the display requirement without an API
    schema change.

## Upstream and platform research

### ExLlamaV3

Fresh read-only checkout:
`/tmp/kaplumba-refs/exllamav3` at
`a3bfbfd0d3c0cea67815146a19fcd2bb3f84709a` (MIT).

- `doc/convert.md:18`: head rates are integer 1–8 by default.
- `doc/convert.md:26`: embeddings default to unquantized 16-bit and upstream can
  stream them from disk per forward.
- `doc/convert.md:32-40`: recipes can assign integer rates per tensor under a
  nominal target bpw.
- `doc/convert.md:46`: output-scale modes are `auto`, `always`, `never`, and
  `yaqa`.
- `doc/convert.md:54`: public codebooks are `mul1` (current default), `mcg`, and
  `3inst`.
- `exllamav3/modules/quant/exl3_lib/quantize.py:18-40`: locked multipliers are
  MCG `0xCBAC1FED` and Mul1 `0x83DCD12D`; MCG and Mul1 emit their named marker,
  while 3INST emits no marker.
- `exllamav3/modules/quant/exl3_lib/quantize.py:114-118`: integer tile width is
  `16*K` u16 words.
- `exllamav3/modules/quant/exl3.py:39-64`: upstream requires input and output
  signs and accepts packed or unpacked forms.
- `exllamav3/model_init.py:73`: `--embed_disk` is upstream's sparse disk-backed
  embedding mode. Kaplumba's unified-memory implementation should keep its
  direct zero-copy row access rather than add a per-token staging copy.

Public sources:

- <https://github.com/turboderp-org/exllamav3/blob/a3bfbfd0d3c0cea67815146a19fcd2bb3f84709a/doc/convert.md>
- <https://github.com/turboderp-org/exllamav3/blob/a3bfbfd0d3c0cea67815146a19fcd2bb3f84709a/exllamav3/modules/quant/exl3_lib/quantize.py>

ExLlamaV3 is a CUDA runtime and cannot be the live independent engine on the M4.
Its pinned format source and fixtures remain authoritative; a separate Kaplumba
CPU reference must supply the local numeric oracle.

### Apple Metal and unified memory

- Apple documents residency sets as groups of allocations that Metal makes
  resident before GPU work. Excluding the embedding/vision allocations from the
  set is therefore a real placement invariant, while unified memory alone does
  not make a resource nonresident.
- MLX documents that CPU and GPU directly access the same unified pool. The term
  "offload" in this spec therefore means file backing, wiring, residency, and
  access policy rather than transfer to physically separate VRAM.

Sources:

- <https://developer.apple.com/documentation/metal/simplifying-gpu-resource-management-with-residency-sets>
- <https://github.com/ml-explore/mlx/blob/main/docs/src/usage/unified_memory.rst>

### OMLX reference

`reference/omlx` exists at `3f2d07e8dff257119329e0a2e9821df81182f05d`.
It is not an EXL3 oracle. Its relevant lesson is memory accounting: its monitor
explicitly accounts for KV plus attention transients and its engine synchronizes
before clearing retained MLX buffers. Kaplumba keeps explicit fixed scratch and
must not import MLX's retained-pool behavior.

## Historical branch evidence, not current-tree verification

The unmerged `spec/exl3-4bpw-support` line ends at `f70275b`. Its measurements
are useful constraints but are not credited as completed tasks here:

- The original unaligned `Gxma-4-bit` load reached 23 GB used, 93 MB unused,
  compressor 9.8 GB, and about 13.7 GB swap in roughly 90 seconds before it was
  killed (`implementation_notes.md` at `f70275b`, log around lines 169-172).
- A realigned row-major checkpoint was measured near 13.0–13.4 tok/s versus
  about 15.4–15.6 tok/s for the 3 bpw control. This supports characterization,
  not a speed gate.
- At 3,614 tokens it reported about 57.9 prefill tok/s and 13.96 GB process
  physical footprint with zero process swaps, but later system telemetry showed
  22 GB wired, as little as 46 MB unused, pressure levels 2 and 4, and about
  1 GB system swap growth. Process footprint alone understated actual pressure.
- Pinning less reduced the reported process footprint but caused sustained
  170–330 MB/s page-ins and intermittent decode collapse. A safer arm settled
  near 15 MB/s; this is the basis for the spec's 25 MB/s or 2× control gate.
- A 31,514-token prefill reported 13.45 GB process footprint and zero process
  swaps, yet system swap-in-use grew about 4 GB. This is why acceptance requires
  both process and system swap deltas and pressure level 1.
- The history promoted a 4 bpw colmajor MCG kernel after synthetic rate sweeps,
  but those commits are not ancestors of current HEAD. Production support must
  be established from the current tree and must also cover Mul1 and 3inst.

Read-only commands used:

```bash
git log --all -- spec/exl3-4bpw-support spec/shim-exl3-4bpw
git show f70275b:spec/exl3-4bpw-support/{spec,plan,tasks,implementation_notes}.md
git cherry HEAD f70275b
```

## Commands for the implementation phase

Static checkpoint census, with no model load:

```bash
jq '.' ~/.kaplumba/models/Gxma-4-bit-split/quantization_config.json
jq -r '.weight_map | keys[]' \
  ~/.kaplumba/models/Gxma-4-bit-split/model.safetensors.index.json
```

GPU work must begin with:

```bash
scripts/gpuq status
scripts/gpuq try -- <command>
```

The real 4/8 bpw packed-weight gate already present in the tree is:

```bash
KAPLUMBA_TEST_MODEL=~/.kaplumba/models/Gxma-4-bit-split \
  scripts/gpuq try -- \
  cargo test --release -p kaplumba-engine \
    --test rate4_8_real_weights_bit_exact -- --ignored --nocapture
```

Before reporting that this test covers production dispatch, sabotage the
selected rate/codebook/layout independently and verify a numeric failure with a
diagnostic message. A test that exits early or reaches a different kernel does
not establish coverage.

The final 16k acceptance run must wrap the release binary with
`/usr/bin/time -l` and concurrently sample `top`, `vm.swapusage`,
`kern.memorystatus_vm_pressure_level`, and page-ins. Generate the prompt outside
the repository, record its exact token count, and keep the model process under
`scripts/gpuq try`.

## T1 — descriptor and metadata validation

- Implementation commit: `90bbf056` (`spec/exl3-4bpw-integration: T1 validate EXL3 metadata`).
- Added typed EXL3 codebook, layout, sign-encoding, and module descriptors in
  `crates/engine/src/config.rs`. `3inst` and legacy `plain` resolve to the same
  internal codebook. Module records can override nominal rate/codebook/layout.
- Module rates are restricted to integer 1–8. The nominal quantization summary
  no longer forces each layer to match its target rate; actual trellis width is
  checked against each module's own rate, including the head. Loader routing is T2.
- MCG and Mul1 require their metadata marker and fixed multiplier. Safetensors
  inspection reads the four marker bytes from the shard before allocation and
  checks the stored value. 3INST forbids either marker. Mixed sign encodings,
  malformed packed/unpacked sign shapes, unsupported layouts, and unknown
  decoding-shaped fields fail validation; unknown harmless fields are retained.
- Focused tests passed:
  `cargo test -p kaplumba-engine config::tests:: --lib` (6 passed) and
  `cargo test -p kaplumba-engine safetensors::tests:: --lib` (14 passed,
  1 ignored because it requires `KAPLUMBA_TEST_MODEL`). The safetensors marker
  fixture proves correct MCG value acceptance and wrong-value rejection.
- Validator sabotage: temporarily replaced the per-module bitrate guard with
  `if false`; the descriptor test failed on a 9 bpw module with an
  `unwrap_err()` diagnostic showing the invalid config was accepted. Restored
  the guard and reran the config suite successfully.
- `cargo fmt --all -- --check` also reported formatting changes in the user's
  already-dirty `crates/engine/tests/hybrid_gemv_exact.rs`. Avoided modifying it;
  used `rustfmt --edition 2024` only on the two T1 source files.
- T1 is a metadata foundation, not the full model integration. The independent
  rate/codebook/sign kernel matrix and full checkpoint fixture remain T2–T4.

## T2 — per-module loader routing

- Implementation commit: `36823c08` (`spec/exl3-4bpw-integration: T2 route module descriptors`).
- `Model::load_from_dir` now asks for each layer projection and `lm_head`'s
  canonical module descriptor. It maps the metadata codebook enum into the
  kernel enum, creates the matching integer rate, and sets per-module column
  permutation at construction. The vocabulary head remains row-major.
- Removed the global MCG restriction from the post-load Gemma graph check. The
  generic kernels still need independent T3/T4 correctness evidence before
  claiming numerical support for every descriptor.
- Added a no-GPU model unit fixture with nominal 4 bpw, a 5 bpw 3INST packed
  module, and a 7 bpw Mul1 column-major unpacked-sign module. It asserts the
  loader descriptor values and that invalid 9 bpw metadata rejects during
  parse/inspection before model construction.
- `cargo test -p kaplumba-engine linear_route_tests:: --lib`: 6 passed.
- Descriptor sabotage: hardcoded every descriptor to rate 4 / MCG. The routing
  fixture failed with `left: 4, right: 5` on its first rate assertion. Restored
  metadata routing and reran all 6 tests successfully.
- No model was loaded and no GPU measurement was attempted.

## T3 — row-major integer decode matrix

- Implementation commit: `8f66c2d5` (`spec/exl3-4bpw-integration: T3 verify integer decode`).
- Existing `LinearKernels` already builds a 3-codebook × 2-alignment × 8-rate
  decode table; MCG uses its specialized family while Plain/3INST and Mul1 use
  the generic runtime-codebook family. No kernel-source change was required.
- Expanded `crates/engine/tests/linear_metal.rs::metal_linear_matches_cpu_integer_matrix`
  to use the production buffer-backed decoder, assert the resolved route and
  built pipeline for all 24 pairs, and repeat with a two-byte source offset.
  Each result is compared to the independent CPU reconstruction.
- `scripts/gpuq try -- cargo test --release -p kaplumba-engine --test linear_metal
  metal_linear_matches_cpu_integer_matrix -- --exact --nocapture`: passed for
  all aligned and unaligned cases (0.09–0.10 s test time).
- Sabotage observations: hardcoding every codebook to Plain made Mul1 fail
  numerically at `bits=1 index=16` (`expected=1.6043929`, `actual=7.6835938`).
  Hardcoding the dispatch table to rate 3 failed route identity at rate 1
  (`linear_gemv_exl3_k3` vs expected `..._k1`). Setting the offset to zero for
  a prefixed unaligned tensor failed with `packed buffer length 2050 does not
  match 2048`. All sabotages were reverted and the matrix passed again.
- A separate attempt to alter the runtime rate field in the specialized integer
  decode params did not fail: the integer rate is encoded by the selected kernel
  pipeline. Route identity, rather than that unused runtime field, is the
  load-bearing rate assertion. No output-tail case applies to the single-query
  row-major decode API, whose validated dimensions are tile aligned.

## T4 — prefill fallback routing

- Implementation commit: `aa6701e0` (`spec/exl3-4bpw-integration: T4 route prefill variants`).
- The first real prefill matrix run found a loader-blocking validation bug:
  `validate_encode` required MCG for both `encode_gemm` and
  `encode_gemv_mrhs`, so Plain/3INST and Mul1 fell through to a function that
  immediately rejected them. Updated it to validate shape and supported rates,
  allowing integer 1–8 with all codebooks and fractional 1.5/2.5/3.5 only with
  Mul1.
- Changed the 17-query integer CPU parity matrix to call `gemv_mrhs`, which
  exercises the production prefill entry point: MCG 3 bpw takes MRHS; all other
  rate/codebook pairs decline to generic GEMM. Added query counts 1, 2, 16, 17,
  32, and 33 for Plain and MCG; explicit MMA dispatch IDs verify fallback versus
  the specialized MRHS branch. Query 17 exercises a partial final query block.
- Added `reset_last_gemm_mma_variant` so route assertions cannot pass on a stale
  MMA dispatch from a previous request.
- Initial matrix failed before the validator fix with
  `linear dimensions must be non-zero multiples of 128 (output of 16) for MCG`
  on a 128x128 MCG module. After the fix:
  `scripts/gpuq try -- cargo test --release -p kaplumba-engine --test linear_metal
  metal_prefill_tiles_match_cpu_across_chunks_and_variants -- --exact --nocapture`
  passed (all tested variants; 0.09 s test time).
- Removed the `codebook != Mcg` fallback condition as sabotage. Plain 3 bpw then
  left the MMA dispatch probe at `NONE` instead of the expected generic
  `128X64`, and the test failed on its route assertion. Restored the gate and
  reran the test successfully.

## T5 — rate-general tile reorder

- Implementation commit: `d9f72a43` (`spec/exl3-4bpw-integration: T5 generalize tile reorder`).
- Added `reorder_tensor_to_colmajor_rate` in `crates/engine/src/exl3.rs`, using
  exactly `16 * bits` u16 words per integer-rate tile. The existing
  `reorder_tensor_to_colmajor` remains as a compatibility wrapper for 3 bpw.
- The new API rejects rates outside 1–8, zero/misaligned dimensions, incorrect
  payload lengths, and checked arithmetic overflow before allocating. It
  transposes only tile positions; each tile's payload words are copied as-is.
- `cargo test -p kaplumba-engine colmajor_reorder --lib`: 2 passed. Coverage
  includes every integer rate on both a one-tile square and a 2x3 rectangular
  grid, wrong width, malformed alignment, bad rate, overflow, and exact payload
  equality.
- Replaced the computed tile width with 48 as sabotage. The rate-1 test failed
  with `TrellisLength { actual: 16, expected: 48 }`. Restored the dynamic width.
- T6 replaced the repacker's legacy call with per-module rate-aware transposition
  and retained the row-major lm_head exception.

## T6 — transactional, rate-aware repacker (implementation committed; runtime validation pending)

- Implementation commit: `380f95ea` (`spec/exl3-4bpw-integration: T6 transactional repacker`).
- Replaced destructive destination removal with refusal on existing destinations,
  a sibling temporary directory carrying `.kaplumba-owner`, and atomic sibling
  rename after complete `inspect_model_dir` validation. A stale temp without the
  exact ownership marker is refused; a marked stale temp is removed. Error paths
  clean the temporary output.
- Source checkpoint metadata is validated before copying. Each non-head layer
  trellis resolves its module descriptor and uses `reorder_tensor_to_colmajor_rate`
  at that module's bit rate. `lm_head` remains row-major. Tensor starts and
  safetensors headers are 64-byte aligned; source JSON metadata and non-safetensors
  files/directories are preserved, while vision tensors in shards are copied
  byte-for-byte.
- Each transposed tensor compares decoded first, middle, and last tiles before
  writing the reordered words. The completed temporary checkpoint is re-parsed
  and validated before publication.
- `cargo check -p kaplumba-engine --bin repack_model --quiet` and test compilation
  (`cargo test -p kaplumba-engine --bin repack_model --no-run --quiet`) completed.
  Runtime test execution did not complete: the produced test binary remained in
  `_dyld_start` with 0 CPU time for >30 s, including when called directly; it was
  interrupted. The tests cover existing-destination refusal, head/vision routing,
  sibling temp naming, and owned/unowned stale temp cleanup. Full fixture-based
  repack, I/O failure injection, and sabotage checks remain outstanding.
- Follow-up commit `63a0ed1a` changed the transpose to tile-at-a-time random writes
  into the temporary shard. Host working memory is bounded to one packed tile,
  the tile buffer, and an 8 MiB copy buffer for unchanged tensors. Each sampled
  output tile is read back and decoded before publication. `cargo check -p
  kaplumba-engine --bin repack_model --quiet` passed after this change.

## T7 — embedding and vision offload boundary (implementation committed; runtime validation pending)

- Implementation commit: `01a3721d` (`spec/exl3-4bpw-integration: T7 enforce offload boundaries`).
- Embedding offload no longer follows `KAPLUMBA_RESIDENT_WEIGHTS`; the BF16
  `model.language_model.embed_tokens.weight` always stays file-backed for sparse
  row reads and remains excluded from the weight arena/residency path.
- Expanded `is_vision_tensor_name` to recognize model-prefixed and bare
  `vision_tower`, `embed_vision`, `vision_model`, and `visual` names. Added a
  defensive filter in `TextWeights` so even a manually constructed selection
  cannot copy, count, pin, or register those tensors for the text model.
- Tests cover vision prefixes and a deliberately reinserted vision tensor in
  selection; the embedding policy has a focused unit test. `cargo check
  -p kaplumba-engine --lib --quiet` passed. Runtime tests reached the test binary
  but remained with no output/no CPU activity for >30 s (also reproduced for
  T6's test binary); interrupted. Full physical-memory/page-overlap census and
  sabotage validation remain outstanding.

## T9 — expose EXL3 descriptor through existing names (implementation committed; runtime validation pending)

- Implementation commit: `5d4cb69e` (`spec/exl3-4bpw-integration: T9 expose EXL3 descriptor`).
- Added a shared `QuantizationConfig::display_label` formatter. CLI generation,
  CLI server startup, and ready server model status now show model name, nominal
  layer rate, head rate, codebook, and global layout, e.g.
  `Gxma-4-bit-split · EXL3 4/8 bpw · MCG · row-major`. `ModelStatus` fields and
  serialized API shapes remain unchanged; web UI already renders `model_name`.
- `cargo check -p kaplumba-cli --features web --quiet` passed. Added a format
  unit test, but execution remains unverified because test binaries stall at
  startup on this host. No server schema fields were added.

## Forced checkpoint smoke run (2026-10-19)

- At the user's explicit request, loaded `~/.kaplumba/models/Gxma-4-bit-split`
  despite `scripts/gpuq status` reporting 1.3 GiB top-unused and existing swap.
  Command:
  `scripts/gpuq try -- /usr/bin/time -l ./target/release/kaplumba --model ~/.kaplumba/models/Gxma-4-bit-split --prompt 'Say ready.' --max-new-tokens 1 --temperature 0 --metrics`.
- Load succeeded in 11.095 s; one greedy token completed. Descriptor printed
  `EXL3 4/8 bpw · MCG · row-major`; prompt 16 tokens; TTFT 1417.5 ms;
  prefill 11.293 tok/s. Mlock requested 16,059,351,040 bytes and locked
  15,739,961,344; 319,389,696 bytes failed with errno 35. `time -l` reported
  0 process swap operations.
- System swap changed from 1,678 MiB before to 4,247 MiB after (+2,569 MiB),
  despite process-level zero. Afterward `top` showed 0.1 GiB unused. This does
  not meet the system-swap acceptance gate. `/usr/bin/time -l` also printed
  `maximum resident set size=16,200,220,672` alongside `peak memory
  footprint=596,832,424`; this discrepancy is unresolved and neither value is
  used as a physical-footprint acceptance result. Do not claim 16k safety from
  this smoke run.

## Focused runtime validation update (2026-10-19)

- `scripts/gpuq try -- cargo test -p kaplumba-engine --bin repack_model -- --nocapture`
  initially failed: `only_layer_trellises_are_transposed` showed that
  `model.vision_tower.proj.trellis` was considered a layer tensor. Fixed the
  classifier to exclude every recognized vision prefix; commit `a6b046ba`.
  Rerun passed all 5 repacker tests (existing destination, layer/head/vision
  routing, temp sibling, owned stale temp, unowned stale temp).
- Focused runtime tests passed: `recognizes_supported_vision_prefixes_only`,
  `formats_exl3_display_label_from_descriptor_fields`,
  `embedding_offload_is_unconditional`, and
  `excludes_vision_from_source_and_resident_bytes` (the last used a small Metal
  fixture, no model load). Full repack of the installed checkpoint is in progress;
  its completion/validation result will be recorded separately.

## Full source-to-repack smoke acceptance (2026-10-19)

- Rebuilt `repack_model` and ran it on the installed checkpoint to
  `~/.kaplumba/models/Gxma-4-bit-split-repacked`. It atomically published
  20,041,550,532 bytes in 462.3 s. Its source `inspect_model_dir`, per-tensor
  tile geometry/sample decoding, and destination `inspect_model_dir` all passed.
  The output descriptor is `EXL3 4/8 bpw · MCG · column-major`.
- Loaded the repacked checkpoint through the production CLI with prompt
  `Say ready.`, greedy temperature 0, one token. It loaded in 13.619 s and
  returned token ID 33778; the row-major source with the same prompt loaded in
  8.600 s and also returned token ID 33778. Repacked TTFT was 1416.7 ms versus
  1415.9 ms source. Both process reports had zero swap operations.
- This is only a one-token parity smoke test, not the fixed corpus/logit test or
  16k memory acceptance. System swap was already 3,679 MiB before the repacked
  run and 4,252 MiB before the row-major comparison. The model runs do not
  establish the zero system-swap-growth requirement.

## Real MCG correctness update (2026-10-19)

- With the installed `~/.kaplumba/models/Gxma-4-bit-split`, ran the ignored real
  packed-weight decode test:
  `KAPLUMBA_TEST_MODEL=$HOME/.kaplumba/models/Gxma-4-bit-split scripts/gpuq try -- cargo test --release -p kaplumba-engine --test rate4_8_real_weights_bit_exact four_bpw_layers_and_the_eight_bpw_head_decode_real_weights_exactly -- --ignored --exact --nocapture`.
  Passed: layer 0 q projection 5376x8192 @4, layer 5 q projection
  5376x16384 @4, layer 0 down projection 21504x5376 @4, and LM head
  5376x262144 @8; each reported 1.7–1.8e-4 error/RMS.
- Ran the corresponding real-weight prefill test with the same command prefix
  and filter `four_bpw_layers_prefill_real_weights_exactly`. Passed 2-query and
  129-query prefill for q projection and down projection, plus 2-query LM head;
  each reported 1.8e-4 error/RMS. Test elapsed 44.28 s.
- These gates validate installed MCG weights only. They do not substitute for
  pinned upstream Mul1/3INST fixtures, intentional rate/codebook/layout
  sabotage, full model logit comparisons, or context/memory acceptance. At the
  post-test status check, system swap remained about 4.2 GiB; top-unused was
  4.3 GiB.

## T6 durability follow-up (2026-10-19)

- `repack_model` already called `sync_all` for each output shard. Added a final
  recursive sync for copied metadata/files and staging directories before
  validation/publication, followed by a parent-directory sync after atomic
  rename. This closes the planned flush-before-publish step; a parent sync error
  can still be reported after rename has made the validated destination visible.
- `scripts/gpuq try -- cargo test -p kaplumba-engine --bin repack_model --
  --nocapture`: 5/5 passed. `cargo fmt --all -- --check` passed. Fault injection,
  kill-run, and label/width sabotage remain unverified.

## T7 synthetic placement proof update (2026-10-19)

- Added a Metal-backed tiny safetensors fixture proving the embedding tensor has
  no arena spans, zero arena logical bytes, a live zero-copy raw view with the
  correct byte offset/content, no pin records, and successful `MADV_RANDOM`.
  A 4-byte fixture avoids making any installed-checkpoint byte census claim.
- Strengthened the defensive vision test to manually reinsert a
  `model.vision_tower.proj.trellis` into the text selection. It remains absent
  from tensors/source byte count and leaves no pin or zero-copy registration.
- Both targeted tests passed via `scripts/gpuq try -- cargo test -p
  kaplumba-engine --lib <filter> -- --nocapture` (1/1 each; about 11–12 s).
  The installed checkpoint's 2.819 GB embedding, 356-tensor/1.151 GB vision,
  shared-page overlap, and real residency census are still outstanding.

## T9 catalog-label update (2026-10-19)

- The existing `/api/v1/models` response keeps its exact `{id, name}` schema:
  `id` remains the loadable directory name and `name` now uses the shared EXL3
  display formatter when valid quantization metadata is present. Invalid or
  absent quantization config falls back to the directory name, preserving
  discovery of other models.
- `cargo test -p kaplumba-server
  catalog_display_name_uses_exl3_metadata_and_falls_back_for_unknown_models
  -- --nocapture` passed 1/1. API schema and full model-swap tests remain
  outstanding. The API source had pre-existing user rustfmt-only changes; only
  the two additive code hunks and the test were staged for this commit.
- Follow-up: `cargo test -p kaplumba-server` passed all 34 tests (including
  list-models/load validation, worker swap and startup-failure behavior, and
  chat/API state tests). This does not prove serialized field-set identity or
  browser rendering of the rich catalog name.

## EXL3 Metal matrix test corrections (2026-10-19)

- First full `exl3_metal` run failed at rate 1/MCG/index 16: CPU returned
  `-1.2244873`, Metal `-1.2246094`. Metal returns a float converted from the
  format's fp16 result; the CPU decoder's fp32 sum omitted the final fp16
  rounding. Updated the codec-matrix test oracle to round the expected values
  through fp16. Rerun passed 2/2 tests (integer rates 1..8 × three codebooks,
  plus two Hadamards).
- The full `linear_metal` suite then found its fractional MMA case was passing
  `Fractional(1..3), MCG`, which correctly returns
  `unsupported EXL3 rate Fractional(1) for Mcg`. EXL3 permits fractional rates
  only for Mul1. Corrected only the fixture/reference codebook; the MMA filter
  passed with worst normalized error `2.1277892e-3`, and the full suite passed
  9/9 on rerun. `cargo fmt --all -- --check` passed.
- These are test harness fixes. They do not close T10's missing independently
  pinned upstream Mul1/3INST tensor fixtures or corruption sabotage cases.

## T7 unconditional embedding residency follow-up (2026-10-19)

- Removed `KAPLUMBA_FULL_EMBEDDING` as a way to switch a file-backed checkpoint
  embedding onto the full-table path. The old mode registered the entire mapped
  BF16 embedding view in `MTLResidencySet`, contradicting the selected offload
  contract and faulting the 2.82 GB table as a working set. File-backed
  checkpoint embeddings now always use sparse row staging, and the existing
  constructor path always excludes that view from the residency set.
- Added a truth-table unit test for the sparse-path requirement. It passed via
  `scripts/gpuq try -- cargo test -p kaplumba-engine --lib
  file_backed_embedding_requires_sparse_rows_when_checkpoint_weights_exist --
  --nocapture`; formatting check passed. This intentionally retires the old
  `KAPLUMBA_FULL_EMBEDDING` measurement override. Installed residency counts and
  page-overlap remain unmeasured.

## R6 placement diagnostics follow-up (2026-10-19)

- Added `WeightPlacementCensus` from safetensors selection and loaded placement
  state. It reports complete checkpoint bytes, selected text bytes, excluded
  vision bytes, file-backed embedding bytes, arena capacity, successful and
  unique pinned bytes, actual residency bytes (zero if set creation failed),
  and unaligned-trellis copy bytes.
- CLI prints the census after model load as exact byte counts. Tiny Metal-backed
  loader tests assert embedding exclusion and the manually reinserted vision
  fixture's accounting. The installed-checkpoint census has not yet been
  captured; no 356-tensor/1.151 GB runtime claim follows from the fixture.
- `cargo fmt --all -- --check` passed. Both focused placement tests passed, and
  `cargo check -p kaplumba-cli --features web` passed.
- Added the metadata-derived vision tensor count (356 for the installed
  checkpoint) to the census and CLI formatter; the focused reinserted-vision
  test now asserts the count on its one-tensor fixture.

## Forced production census smoke (2026-10-19)

- Rebuilt with `cargo build --release -p kaplumba-cli`; forced the installed
  checkpoint despite 0.9 GiB `top`-unused and 3,636.12 MiB system swap:
  `scripts/gpuq try -- /usr/bin/time -l ./target/release/kaplumba --model
  ~/.kaplumba/models/Gxma-4-bit-split --prompt 'Say ready.' --max-new-tokens 1
  --temperature 0 --metrics`.
- Load 7.756 s, TTFT 1,415.58 ms, prefill 11.304 tok/s, emitted `Ready`, zero
  process swap operations. Census printed checkpoint 20,041,212,740 B; selected
  text 18,889,725,668 B; vision 1,151,487,072 B; embedding mapped
  2,818,572,288 B; arena 18,503,396 B; pinned 15,937,044,480 B (unique
  15,943,712,768 B); residency 16,077,854,436 B; alignment copies 0 B.
- Pre-run status: `top` unused 0.9 GiB, system swap used 3,636.12 MiB, pressure
  level 1. Post-run: `top` unused 201 MiB, system swap used 4,821.69 MiB
  (+1,185.57 MiB), pressure level 1. Thus the census is production-backed, but
  this forced smoke fails R5's system-swap criterion and supplies no 16k
  acceptance evidence. `time -l`'s `peak memory footprint=581,955,848` is
  inconsistent with its max RSS and is not a footprint measurement to use.

## R7 additional-offload audit (2026-10-19)

- Audited `TextWeights::load_internal_with_mlock` placement and the runtime
  weight readers. The large classes are already treated separately: token
  embedding is clean file-backed and sparse-row accessed; `lm_head.trellis` is
  file-backed; vision is absent from text placement; layer trellises are
  file-backed and pinned to preserve decode throughput.
- The installed checkpoint's production census measured only 18,503,396 B of
  Metal arena capacity after these placements, against 15,937,044,480 B
  successfully pinned and 2,818,572,288 B mapped embedding. The remaining arena
  tensors include scales/signs/norms, which are consumed by GPU projections or
  read on CPU via `read_f16`; routing them through file-backed reads or per-use
  staging would add hot-path work for at most ~18 MB savings (<0.1% of the
  pinned set). No additional candidate is justified as speed-neutral without
  an A/B benchmark. Keep this as an audit conclusion, not a claim that such a
  change has been benchmarked.

- Added a page-range calculation to `TextTensorSelection` and a tiny adjacency
  test; a header-only inspection of the installed checkpoint reports zero
  text/vision shared pages and zero vision payload bytes on shared pages. The
  calculation reads metadata only and merges page intervals rather than
  allocating one record per 16 KiB page. The overlap test and
  `cargo check -p kaplumba-cli --features web` both passed.
- `weights.rs` documents prior trellis-unpin regressions (13.1 to 0.37 tok/s at
  16,438 context when moved into the anonymous arena; reclaimable file-backed
  trellis pages previously collapsed to ~1.4 tok/s with swap). Those results
  rule out treating trellis unpinning as a safe free-memory optimization.

## T8 pre-load admission implementation (2026-10-19)

- Added `admission.rs`: header-only weight placement estimate, exact full/sliding
  KV cache geometry using the production 1.25x capacity ladder, macOS
  free/inactive/purgeable supply snapshot, and current swap telemetry. It
  rejects insufficient supply before `MetalContext::new` and before weight
  payload mappings. The estimate charges a page per trellis for outward pin
  rounding and 64 bytes per arena tensor for alignment.
- Added `KAPLUMBA_CONTEXT_LIMIT` (64–32768, default 32768) and applied it to
  model cache bounds, `GenerationConfig`, chat defaults, and server status. The
  3 bpw default remains unchanged; pre-load admission is currently gated to
  nominal 4 bpw checkpoints.
- T8 uses provisional 1 GiB driver/scratch and 2 GiB system reserve allowances.
  They are conservative policy inputs, not presented as measured overhead.
  Calibration against `/usr/bin/time -l`, wired pages, and an interleaved 3 bpw
  control remains required before T8 can be closed.
- Header-only installed-checkpoint estimate: weight plan 16,077,993,060 B;
  32k KV 4,462,943,880 B; reserves 3,221,225,472 B; total 23,762,162,412 B.
  Current reclaimable supply 10,427,187,200 B, existing swap 3,841,395,261 B;
  estimated safe context 0. The model was not loaded. This confirms that the
  previous forced load was unsafe under the current host state and should now
  be rejected before Metal setup.
- Passed: five `admission::tests`, `context_override_has_strict_boundaries`,
  and `cargo check -p kaplumba-cli --features web`. The production admission
  report test is ignored by default and reads safetensors headers only.
- Release CLI dry rejection, with `KAPLUMBA_CONTEXT_LIMIT=16384`, reported
  estimated peak 22,419,329,772 B, available reclaimable supply
  10,606,149,632 B, and safe context 0; it exited before payload mapping.
  `scripts/gpuq status` showed system swap 3,655 MiB immediately before and
  after, confirming the rejection path does not add swap. The default 32k
  request was likewise rejected at 23,762,162,412 B peak against 10.4 GB supply.
- During the override audit, a unit assertion initially expected forced arena
  residency to estimate larger than mapped/pinned trellis pages; it failed
  because the estimate's per-trellis VM-page upper bound already exceeds
  64-byte arena alignment. Removed the invalid relative assertion and retained
  the conservative common trellis page allowance for both placements; all five
  admission unit tests then passed.
- Admission rejection sabotage: changed `AdmissionPlan::check` to always allow
  loading. `admission_reports_largest_context_and_rejects_before_load` failed
  at its expected `AdmissionError::Insufficient` assertion. Restored the
  threshold; all five admission unit tests passed again. This exercises the
  pure admission decision, while the installed-checkpoint dry-reject is the
  current evidence that model loading stops before Metal/payload allocation.
- Tightened the toy placement estimate to exact equality:
  `trellis payload + one trellis page + arena payload + 64-byte alignment`;
  the embedding remains excluded. Independently sabotaging the page allowance,
  alignment allowance, arena payload, and embedding exclusion each failed at
  that exact byte-count assertion. Restored each term; the full five-test
  admission unit set passes again (one installed-checkpoint header-only probe
  remains ignored by default).
- Added exact fixture KV byte totals at contexts 2048/4096/8192:
  50,348,032 / 69,116,388 / 102,687,204 B. Removing the 4-byte per-slot
  scale term made the exact KV assertion fail with lower totals at every
  boundary; restoring it returned the test to green. The reserve assertion
  also failed when the 1 GiB driver/scratch reserve was temporarily removed
  (2 GiB observed vs 3 GiB expected). Restored reserve; all admission tests
  pass.
- Post-commit dry-reject at 16k (2026-10-19): host supply 10,295,607,296 B,
  swap 3,799,452,221 B; estimated hot weights 16,077,993,060 B, KV
  3,120,111,240 B, reserves 3,221,225,472 B, peak 22,419,329,772 B, safe
  context 0. `scripts/gpuq status` reported 3,623 MiB swap before and after.
  No payload mapping or Metal setup occurred. Host supply remains insufficient
  even for the minimum supported context because weights plus reserves exceed
  the measured available supply.
- Invalid `KAPLUMBA_CONTEXT_LIMIT` values now warn and fall back to the
  conservative 32768 ceiling instead of panicking during model/server setup.
  The parser still rejects malformed values in its unit test; the fallback is
  intentionally fail-safe because 4 bpw admission then prices the larger
  context and rejects if it cannot fit. `context_override_has_strict_boundaries`,
  CLI/web-feature `cargo check`, and formatting check passed.
- Rebuilt release CLI after the final admission changes:
  `cargo build --release -p kaplumba-cli --features web` passed. `--help`
  advertises `KAPLUMBA_CONTEXT_LIMIT`. Fresh release dry-reject at 16k reported
  10,656,595,968 B available versus 22,419,329,772 B estimated peak, safe
  context 0. `scripts/gpuq status` reported swap 3,599 MiB both before and after.

## T7 offload sabotage follow-up (2026-10-19)

- Vision exclusion sabotage: temporarily bypassed the defensive
  `is_vision_tensor_name` skip in `TextWeights::load`; the test
  `weights::tests::excludes_vision_from_source_and_resident_bytes` failed at
  `source_bytes` (6 actual vs 2 expected). Restored the guard; the test passed,
  with no swap increase.
- Embedding classification sabotage: temporarily made
  `is_offloaded_embedding` always false; `embedding_offload_is_unconditional`
  failed at its explicit embedding-name assertion. Restored the classifier.
- Restored focused tests passed: `embedding_offload_is_unconditional`,
  `embedding_stays_zero_copy_and_unpinned`, and
  `excludes_vision_from_source_and_resident_bytes`. The embedding fixture
  confirmed empty arena spans, zero pinned bytes, one zero-copy mapped view,
  successful `MADV_RANDOM`, and byte-exact contents.
- Extracted the syscall result into `madvise_random` and added a failure-path
  test using an invalid, unaligned address. The helper reports `false` without
  panicking; the successful embedding mapping test still passes. Formatting
  check passes.
- T7 remains open: the complete
  production census test, and independent sabotage of each copy/pin/residency
  accounting path still need closure.

## T6 transactional failure-path test (2026-10-19)

- Extracted `finalize_repack` so the repacker's success/failure publication
  branch can be directly exercised without modifying production files or
  relying on disk-full conditions.
- Injected a simulated partial shard write error after placing a partial shard
  in the owned temporary directory. The test confirmed the error is returned,
  the temporary tree is removed, and the destination was never published.
- `cargo test -p kaplumba-engine --bin repack_model -- --nocapture`: 6 passed;
  formatting and `git diff --check` passed. Header/shard I/O fault injection
  at actual read/write boundaries and label/width sabotage remain pending.

## T9 API schema regression check (2026-10-19)

- Added a serialization test for the existing model catalog (`active_model`,
  `models`; item `id`, `name`) and load response key sets, including the EXL3
  display label. Temporarily renamed serialized `status` to `status_changed`;
  the test failed with the exact changed key list. Restored the wire key and the
  focused test passed. `cargo test -p kaplumba-server --lib` previously passed
  34/34 tests; the focused schema test passes after this addition.
- The server supplies `display_name`/catalog `name`, and the existing frontend
  consumes those fields. Automated browser discovery verification remains open.
- Full server unit suite after the schema test: `cargo test -p kaplumba-server
  --lib -- --test-threads=1`, 35 passed, 0 failed.

## Forced 4 bpw load at 16k (2026-10-19)

- At the user's explicit request, temporarily bypassed the 4 bpw admission guard
  via `KAPLUMBA_FORCE_LOAD=1` for one production CLI run at
  `KAPLUMBA_CONTEXT_LIMIT=16384`. The temporary source bypass was removed and
  the release CLI rebuilt with the normal guard immediately after the run.
- `scripts/gpuq try --` loaded `~/.kaplumba/models/Gxma-4-bit-split` in 9.175 s,
  generated `Ready` (1 token), and reported 11.277 prefill tok/s for a 16-token
  prompt. Load placement reported 20,041,212,740 B checkpoint, 18,889,725,668 B
  selected text, 1,151,487,072 B vision, 2,818,572,288 B mapped embedding,
  15,937,044,480 B pinned and 16,077,854,436 B residency.
- Global `vm.swapusage` rose from 3,495.44 MiB to 5,037.94 MiB (+1,542.50 MiB);
  `gpuq status` afterward showed 0.4 GiB top-unused. The CLI process exited
  normally. Its `time -l` output reported 0 swap-outs for the process, which
  does not negate the observed system-wide swap increase.
- Result: the model can load and generate when forced, but this does not meet the
  no-swap operating requirement. The normal 4 bpw admission guard remains
  enabled; do not bypass it under the current memory conditions. No force-load
  flag or other source change was retained.

## Persistent force-load override (2026-10-19)

- User ran `KAPLUMBA_FORCE_LOAD=1` against the release CLI and received the normal
  admission rejection. Cause: the environment override used for the preceding
  forced-load experiment had been temporary and was removed before rebuilding.
- Implemented the explicit override in `TextModel::load_from_dir`: only the
  literal value `1` bypasses `plan.check()`. The context limit, estimate, and
  diagnostics remain unchanged; the CLI prints that the load may cause system
  swap or fail. The default remains fail-closed.
- Updated R5 and T14 to specify the opt-in semantics and explicitly exclude
  forced runs from zero-swap acceptance. `cargo fmt --all -- --check`,
  `cargo build --release -p kaplumba-cli --features web`, and `git diff --check`
  pass. Did not load the model again: the prior force run increased system swap
  by 1,542.50 MiB, and no subsequent memory-clear interval was observed.
