# Implementation notes: 4 bpw coherence and memory pressure

## 2026-10-20 — Follow-up 15.8 target and coverage correction

- User stopped product coding and confirmed the short ordinary-decode 15.8
  tok/s target, bit-identical outputs, unchanged memory safeguards and bandwidth
  measured separately, then requested thorough feasibility tests. See
  `spec/4bpw-decode-15_8/`. This raises R13/T15 from15.7 to15.8; historical
  measurements below remain unchanged. The target remains unmet.
- Audit correction: the focused raw row/column equality test at
  `rate4_colmajor_bit_exact.rs:674` currently contains only128x1024,
  1024x1024 and5376x5376. The two FFN shapes named in the earlier T15 entry
  were exercised in a different synthetic/CPU-reference benchmark; that entry
  overstates this specific raw row/column test's coverage. Full real-shape
  direct coverage and sensitivity are required in the follow-up spec.

## 2026-10-20 — 15.7 tok/s target and interrupted 16k pair

- User requested a 15.7 tok/s decode target while preserving the existing
  4 bpw quality/coherence guarantees. The target is specified for the established
  31-token prompt / 200-token greedy CLI benchmark, with three interleaved
  source/repack pairs and exact token-ID equality. The user confirmed this
  target is short-context only; R12's existing 16k characterization remains
  required.
- Existing verified short-context medians are source `13.177` and repack
  `12.780 tok/s`; the repack needs about 23% over its median to reach 15.7.
  Historical 15.7–16 tok/s results elsewhere in the repository describe the
  3 bpw path and are not evidence for this target.
- The only opt-in 4 bpw column-major Ishizuki candidate is disabled: its full
  decode stage comparison diverges at Q after RoPE beyond the R4 logit tolerance,
  and its earlier projection microbenchmark was slower. Do not enable it as a
  shortcut to the target.
- The interleaved 16k sequence was A1/B1/A2; B2 was interrupted and emitted no
  application metrics. `/usr/bin/time -l` ended with `signal: Invalid argument`;
  no throughput, memory-footprint, or swap conclusion can be drawn from B2.
  There was no live model process afterward. The temporary tokenizer example was
  removed; `/tmp/kaplumba-16k-prompt.txt` remains available.
- At the start of this follow-up, `scripts/gpuq status` reported 0.3 GiB
  top-unused and 2,052 MiB swap. Firefox was quit under the user's prior explicit
  force-load authorization; later `gpuq status` showed 2.2 GiB top-unused and
  1,972 MiB swap, with Firefox processes visible again. No further model run
  had been started at that point.

## 2026-10-20 — T15 exact-order column-major K4 checkpoint

- Added an opt-in K4 column-major GEMV that reads the repacked column-major
  tiles directly while retaining the row-major W2 kernel's K tile visitation,
  per-lane multiply/add grouping, and reduction order. Dispatch remains gated by
  `KAPLUMBA_K4_COLMAJOR_W2_EXACT`; default routing is unchanged.
- Focused raw-FP32 and finalized-FP16 output comparisons match bit-for-bit for
  128x1024, 1024x1024, 5376x5376, 5376x21504, and 21504x5376. The deliberate
  shift sabotage failed at 1024x1024 with a raw K4 GEMV mismatch; restoring the
  shift made the test pass. The route identity test passes with the candidate
  flag and the default route remains the production fallback.
- Three interleaved full-model pairs measured fallback median/range
  `12.613 / 12.613–12.652 tok/s` and exact-order unroll-4 median/range
  `13.363 / 13.363–13.372 tok/s`. This is a measured gain, but remains below
  the 15.7 tok/s target; T15 stays open. Synthetic projection medians improved
  from 772 to 753 us (5376x5376), 1653 to 1391 us (5376x21504), and 1759 to
  1505 us (21504x5376).
- Source and repacked models emitted identical 200-token greedy streams; their
  canonical token-ID SHA256 is
  `09ce34cbbeddf63d7ac0d9b3874bfa5b08f496cea537ea3ede5c7d5f4643cee6`.
  The 16-step teacher-forced real-checkpoint comparison reported zero prefill,
  raw-logit, or softcap differences and no first divergent layer. These prove
  quality parity for the measured paths, not universal quality equivalence.
- A forced single-run diagnostic measured 13.406 tok/s with zero process swap
  and all 16,059,351,040 eligible weight bytes locked. `safe_context=0`, so this
  is not normal memory-admission evidence and cannot close the memory gate.
- Rejected variants: the two-output-tile kernel measured 12.979 tok/s in one
  forced run; the vec2/shuffle variant measured 13.156 versus exact-order 13.330
  in its interleaved comparison. Both were removed. Unroll-8 and direct MCG
  decoder specialization did not beat unroll-4 and were reverted. See
  `evidence/t15-exact4-speed.json`, `t15-exact4-ab3.txt`,
  `t15-exact4-projections.log`, and `t15-exact4-coherence.json`.
- Focused parity and route tests pass, as do `cargo fmt --all -- --check` and
  `git diff --check`. Existing compiler warnings are unrelated to this change.
- Next investigation: attribute the remaining decode time by projection and
  synchronization/launch overhead, then test only exact-order variants against
  the current three-pair result. Do not promote the opt-in route or claim T15
  complete until the 15.7 tok/s acceptance benchmark passes.

## 2026-10-20 — T12a requested-context cache-capacity clamp

- Root-cause audit found that admission capped cache growth at model/policy
  maximum while runtime `DecoderLayer::max_sequence_len` was clamped to the
  requested context. `planned_capacity` could therefore reserve an unreachable
  final rung (18,212 slots for a 16,384 request). The inspected 60-layer ledger
  priced this mismatch at 149,822,880 B (142.9 MiB); this is an admission
  estimate correction, not a physical memory saving or demonstrated swap cause.
- `admission.rs` now caps steady, initial, growth-transition, and reset KV
  capacities at `min(model_positions, policy_limit, request_context)`, keeping
  the geometric ladder but preventing it from exceeding runtime's bound. The
  new regression covers a 64-token request (including the 2-slot initial
  sliding cache) and the 16,384-token boundary.
- Verification: the focused test passes; all admission unit tests pass (11
  passed, one existing checkpoint-only test ignored). Removing the context cap
  caused the focused test to fail with `left: 5,425,452, right: 1,573,376` at
  the short-context steady allocation assertion. Restored and reran: pass.
  Formatting check passes. Test command:
  `cargo test -p kaplumba-engine --lib admission::tests:: -- --nocapture`.
- Correcting this changed legacy-context expected KV totals from
  `(53,585,452; 72,682,132; 109,982,128)` to
  `(50,348,032; 67,133,440; 100,704,256)` for 2k/4k/8k fixture contexts;
  all remaining transition and monotonicity tests pass.
- Code commit: `deb58be6`.

## Specification baseline — 2026-10-19

No implementation or test execution occurred while writing this specification.
This file records repository inspection, user-supplied evidence, platform
contracts, and commands for the future implementer.

### Confirmed user decisions

- Production target: `Gxma-4-bit-split-repacked`; row-major source is the oracle.
- Correctness and memory are both release blockers.
- Regenerate rather than repair the current repack in place.
- Full-logit parity, complete repack validation, load-time trust checks, greedy
  plus default-sampler coherence, and exact prompt/sampler isolation.
- Four-bpw default context 16k; 32k only when admission proves it fits.
- Hard gates: zero system swap growth, green pressure, >=20% physical headroom,
  no statistically significant speed regression.
- Embedding remains unpinned, vision excluded, FP16 KV unquantized and grown on
  demand; reset returns KV to baseline.
- `KAPLUMBA_FORCE_LOAD=1` remains diagnostic only.
- Spec only; no implementation was authorized in this phase.

### User-supplied failing run

Command:

```text
KAPLUMBA_FORCE_LOAD=1 ./target/release/kaplumba \
  --model ~/.kaplumba/models/Gxma-4-bit-split-repacked
```

Observed:

```text
descriptor             EXL3 4/8 bpw, MCG, column-major
requested context      32768
available              10,774,429,696 B
pre-existing swap      2,538,277,437 B
estimated weights      16,077,993,060 B
estimated KV           4,462,943,880 B
reserves                3,221,225,472 B
safe context           0
eligible lock bytes    16,059,351,040 B
locked bytes           15,682,142,208 B
failed/evictable          377,208,832 B
load time              18.443 s
```

The response to `Hey` was fragmentary multilingual/repetitive text. Do not infer
the root cause from this symptom alone. The run was forced after admission had
already shown the requested plan did not fit.

### Existing evidence that is insufficient

`spec/exl3-4bpw-integration/implementation_notes.md` records a one-token greedy
smoke comparison: both source and repacked returned token ID 33778 for
`Say ready.`. It explicitly says this is not a fixed-corpus/logit or 16k-memory
acceptance test. The same notes record real source-checkpoint projection tests
near `1.7–1.8e-4` error/RMS but do not prove the repacked full forward.

The current repacker at `crates/engine/src/bin/repack_model.rs:299-349` checks
only the first, middle, and last tile of each transformed tensor. Publication at
`:117-119` re-runs `inspect_model_dir`, which validates structure but not the
complete source/destination relationship. These facts motivate R2/R3; they do
not establish that the repacker is the bug.

### Current memory behavior

- `crates/engine/src/weights.rs:744-819` keeps packed EXL3 tensors as clean
  mappings, excludes the embedding from the arena, and documents why streaming
  all layer trellises without pinning previously collapsed decode.
- `weights.rs:1013-1135` builds page-rounded trellis lock ranges. It currently
  treats all eligible `.trellis` tensors together, so layer and vocabulary-head
  lock policy cannot be selected independently.
- `crates/engine/src/admission.rs:112-135` charges estimated weights, requested
  KV, and fixed 3 GiB reserves. `:178-241` follows the live growth ladder for
  its KV estimate. It does not yet consume an explicit chosen pin plan or charge
  a reset/growth transition as its own phase.
- `crates/engine/src/gpu_cache.rs:221-318` grows full KV exactly and preserves
  the live prefix. Existing `reset` clears contents while keeping capacity; the
  selected scope requires actual shrink-to-baseline after synchronization.
- `crates/engine/src/generate.rs:13-47` defines one global 32k default. The new
  16k default must be descriptor-specific so 3 bpw behavior does not change.

### Platform contracts

- Apple documents `MTLResidencySet` as a group of allocations Metal can move in
  and out of resident memory. `requestResidency()` asks Metal to prepare as much
  residency work as current conditions permit and may defer work when other apps
  compete. Source:
  <https://developer.apple.com/documentation/metal/mtlresidencyset> and
  <https://developer.apple.com/documentation/metal/mtlresidencyset/requestresidency%28%29>.
- Apple's `mlock(2)` manual says it locks physical pages and is limited by the
  minimum of system-wide wired-page and per-process `RLIMIT_MEMLOCK` limits. A
  failed call leaves the requested range unlocked. Source:
  <https://developer.apple.com/library/archive/documentation/System/Conceptual/ManPages_iPhoneOS/man2/mlock.2.html>.

Therefore Metal residency membership and successful physical page locking are
reported separately. Neither is used as a substitute for system pressure and
swap measurements.

### Reference status

`reference/omlx` is present and was inspected for memory-monitor and dynamic
cache patterns. It is an MLX graph/runtime and does not provide an EXL3
row-to-column repacker oracle for this format. Its memory monitor reinforces
phase-aware KV accounting, but the local Rust engine remains responsible for
exact allocation geometry. No code was ported.

### Commands for implementation

GPU status and model execution:

```bash
scripts/gpuq status
scripts/gpuq try -- env KAPLUMBA_CONTEXT_LIMIT=16384 \
  /usr/bin/time -l ./target/release/kaplumba \
  --model "$HOME/.kaplumba/models/Gxma-4-bit-split-repacked" \
  --prompt 'Hey' --max-new-tokens 200 --temperature 0 --metrics
```

Default sampler acceptance uses `--temperature 1` plus the shipped top-k 64 and
top-p 0.95 settings. Every source/repacked pair is serialized, preceded by a new
`scripts/gpuq status`, and accompanied by:

```bash
sysctl -n vm.swapusage
top -l 1 -n 0 | grep PhysMem
memory_pressure
```

Use a separate `CARGO_TARGET_DIR` in every worktree. Do not use `vm_stat`'s
`Pages free` alone and do not present `ru_maxrss` as total memory. A forced run
is diagnostic evidence and cannot satisfy memory acceptance.

### Workspace state

At spec creation, unrelated modifications existed in engine examples/tests and
server files, plus unrelated untracked evidence and UI files. Future work must
preserve them and stage only the files owned by each task.

## T1 — Baselines and evidence fixture

- Added `crates/engine/fixtures/4bpw_acceptance_corpus.json` with eight fixed
  semantic prompts, default sampler settings (temperature 1.0, top-k 64,
  top-p 0.95, seed 20261019), greedy seed, 200-token target, and deterministic
  synthetic token-ID sequences at exactly 1k/2k/8k/16k positions.
- Prompt/token-ID fixtures use explicitly named FNV-1a-64 over UTF-32 scalar
  values / little-endian u32 IDs. These are fixture-stability hashes, not
  cryptographic checkpoint identities. T3's manifest will use BLAKE3 for full
  checkpoint payload integrity.
- Recorded SHA-256s for `config.json`, `quantization_config.json`, index, and
  tokenizer config, plus safetensors/tokenizer file sizes for row-major source
  and current repacked target. Their five safetensors files sum to
  20,041,550,532 B each; the repack quantization metadata digest differs as
  expected.
  Metadata hashes do not attest to payload bytes; the existing repack remains
  untrusted until T2–T4 complete.
- Platform baseline: Apple M4 Pro, 24 GiB unified memory, arm64, macOS 27.0
  build 26A5425a, repository baseline `e121f654`.
- `cargo test -p kaplumba-engine --test acceptance_baseline -- --nocapture`:
  4 passed. Deliberately changed the FNV offset basis: the prompt-hash test
  failed on `greeting` (expected `34fcbe1d48c1a4b1`, observed
  `698eb57c51307042`). Restored it and the focused suite passed.
- Deliberately disabled nested metric/telemetry schema checks: the evidence test
  failed because it accepted a record missing `non_finite_count`. Restored the
  validator and all four tests passed. `cargo fmt --all -- --check` and
  `git diff --check` pass.
- No Metal device, model weights, or GPU lock was used.

## T2 — Complete streaming repack validation

- `repack_model.rs` now records each layer trellis's tile grid during repack and
  verifies the output shard before returning. Verification reopens both shard
  headers, requires matching tensor names/dtypes, checks transformed tensor
  shape/byte geometry, and compares every source tile to its exact transposed
  output tile. Untransformed tensors (including vision/head tensors) are
  compared byte-for-byte in 1 MiB chunks. Additional tile and file offsets use
  checked arithmetic. The existing decoded sample probes remain as a secondary
  semantic check.
- Added synthetic U16 safetensors fixtures with rectangular 2×3 tile grids for
  all integer rates 1–8, an 8,194-byte copied vision tensor, two-shard
  verification, truncated source and destination payloads, invalid geometry,
  first transformed-tile mismatch, and copied-byte mismatch reporting.
- `cargo test -p kaplumba-engine --bin repack_model -- --nocapture`: 12 passed.
  `cargo fmt --all -- --check` and `git diff --check` pass. No GPU/model was
  loaded.
- Transpose-index sabotage changed the verifier target formula to the source
  row-major formula. The all-rate rectangular fixture failed at
  `model.layers.0.rate_1.trellis`, source tile `(tk=0, tn=1)`, byte 0. Restored
  the correct column-major formula.
- Copy-verifier sabotage returned success before reading bytes. The copied-byte
  corruption fixture failed because verification incorrectly returned `Ok(())`;
  restored the streaming comparator and the focused suite passed.
- Initial test run exposed a malformed fixture (8,193 bytes described as U16);
  changed it to 8,194 bytes and shape `[4097]`. This was a fixture error, not a
  production format change.

## T3 — Versioned BLAKE3 repack manifest

- Added `crates/engine/src/repack_manifest.rs` and the workspace `blake3`
  dependency (resolved to 1.8.7). Manifest schema 1.0 records the source and
  destination EXL3 descriptors, repacker identity, sorted normalized relative
  paths with file sizes and BLAKE3-256 digests, source/destination shard and
  tensor counts, byte totals, per-tensor ranges/dtypes/shapes/transform/rate/
  codebook/layout/class, and totals for copied/transformed plus embedding,
  head, layer, and vision classes.
- `kaplumba-repack-manifest.json` is authenticated against the separate
  `kaplumba-repack-manifest.blake3` sidecar. Unknown JSON fields and unsupported
  schema versions fail closed. Manifest validation checks normalized paths,
  duplicate identities, digest shape, tensor dtype/shape/byte geometry,
  transformation shape relations, shard bounds, and aggregate totals.
- Repacking hashes every source and destination file. It validates the staged
  manifest and output descriptor before returning, then removes the owned temp
  marker, syncs the tree, repeats full manifest/file verification, structurally
  inspects the checkpoint, and only then atomically publishes. The owner marker
  and the manifest/sidecar themselves are excluded from checkpoint payload file
  identities; the manifest sidecar binds the manifest bytes separately.
- Tests: 7 manifest unit tests and 12 repacker tests pass. Coverage includes a
  known BLAKE3 empty-file vector, normalized and rejected paths, file mutation,
  sidecar tampering, unsupported major version, inconsistent totals, and
  copied/transformed/vision/embedding/head record round trips. `cargo fmt
  --all -- --check` and scoped `git diff --check` pass. No model or GPU was
  loaded.
- Sabotage: replaced the streaming BLAKE3 result with 64 zeroes; the known-vector
  test failed with the expected/observed digest mismatch. Bypassed destination
  file-list comparison; the payload mutation test failed because verification
  incorrectly returned `Ok`. Bypassed sidecar comparison; the valid-JSON
  whitespace tamper test failed because verification incorrectly returned
  `Ok`. Restored all three checks; final focused suites pass.
- The actual installed checkpoint was not regenerated in this CPU-only task.
  T3 unit fixtures validate manifest mechanics; T4 must enforce this manifest
  at model-load time before payload mapping or Metal setup.

## T4 — Fail-closed load-time manifest verification

- `inspect_model_dir` now reads EXL3 quantization metadata first and detects
  4-bpw column-major checkpoints from either the global layout or any
  per-tensor layout. It requires and verifies the manifest before reading
  `config.json` or safetensors headers. `Model::load_from_dir` already invokes
  `inspect_model_dir` before admission, `MetalContext::new`, and
  `TextWeights::load_dedicated`, so the failure reaches callers before Metal
  setup and mmap.
- Every such inspection streams BLAKE3-256 over every listed destination file,
  validates manifest sidecar/schema/format/file identities, compares all
  manifest tensor records against the safetensors headers and quantization
  descriptors, and recomputes up to eight deterministic tensor payload probes.
  Probe indices derive from the verified manifest digest. Errors identify the
  expected and observed values where applicable and include the exact
  regeneration command for the installed Gxma checkpoint.
- Added source and destination BLAKE3 digests for every tensor payload to the
  versioned relationship records; the repacker computes these while creating
  the manifest. `plan.md` records why these values are needed for deterministic
  load-time probes.
- Synthetic safetensors tests prove missing-manifest rejection before model
  config or payload files are accessed, plus valid probe acceptance, deterministic
  probe selection, stale payload/header rejection, descriptor/range/rate
  mismatch rejection, and tensor-probe digest rejection. Focused results:
  7 manifest tests, 12 repacker tests, and 23 safetensors tests passed (2
  existing real-checkpoint tests remain ignored without `KAPLUMBA_TEST_MODEL`).
  Formatting and scoped diff checks pass. No Metal device or model weights were
  loaded.
- Sabotages: bypassing the metadata preflight made the ordering test fail on
  missing `config.json` instead of the required missing-manifest diagnostic;
  bypassing tensor-record comparison made range and rate corruption return
  `Ok`; bypassing descriptor comparison made the format-corruption test return
  `Ok`; bypassing tensor-probe comparison made the probe corruption test return
  `Ok`. Each sabotage was restored and the final focused suites pass. T3 also
  sabotaged the shared file-digest comparison and observed the mutated-file
  fixture fail.
- Test temp directory names now use atomic per-process IDs instead of wall-clock
  nanoseconds. Parallel test runs intermittently collided on the timestamp-based
  names; the deterministic IDs remove that race.

## T5 — Production column-major projection parity

- Route inspection found that `ishizuki_gemv_pipeline` correctly avoided a
  column-major per-rate row slot only after this task's fail-closed branch was
  added. The optimized EXL3 decode kernels still indexed tiles as
  `tk * tiles_n + tn`, ignoring `LinearParams.perm_mode`. A real K4 q projection
  with column-major bytes and a 2-byte packed offset failed at normalized
  error/RMS `1.132` (gate `5e-3`), so merely selecting the EXL3 fallback was not
  sufficient.
- Fixed all optimized EXL3 GEMV families (integer rates 1–8, aligned and
  unaligned, generic and MCG-specialized, including NR0 variants) to use
  `tn * tiles_k + tk` when `perm_mode == 1`, retaining the existing row-major
  formula otherwise. Within-tile bit extraction and accumulation are
  unchanged. The K4 route now fails closed from the row-major Ishizuki slot to
  this layout-aware decoder. `gemv_dispatch_route_name` exposes the route chosen
  from the same pipeline tables for tests.
- Real-weight decode parity against `exl3::decode_tile` passed for layer 0
  q/k/v/o/gate/up/down at K4 in both row-major and repacker-produced
  column-major order, plus full-attention layer 5 q. Normalized error/RMS was
  `1.7e-4`–`1.8e-4` against the `5e-3` bound. Column-major q used a 2-byte
  packed offset. The real K8 head passed at `1.8e-4`.
- Real-weight prefill passed for q and down projections at 2 and 129 queries,
  in row-major and column-major layouts. For 129 queries, every GPU row was
  checked for output and CPU parity was checked at rows 0, 127, and 128 (the
  first full tile and the partial second tile). Checking all 129 rows against
  the scalar CPU oracle redundantly decoded the same weights 129 times and
  exceeded several minutes; sampling these boundary rows keeps the same tail
  coverage while making the test practical.
- The test's layout transform has a rectangular-grid round-trip test. Route
  identity covers row-major K4 Ishizuki, column-major K4 EXL3, unaligned K4
  EXL3, runtime-codebook fallback, and row-major K8 head. Route sabotage removed
  the column-major fail-closed return; the test failed with
  `got linear_gemv_ishizuki_k4_w2`. Codebook sabotage mapped Plain/Mul1 to MCG;
  the route test failed with `selected linear_gemv_exl3_k4_mcg`. Both were
  restored. The initial real-weight failure above also demonstrated that the
  numeric parity test diagnoses the column-major layout defect directly.
- Commands/results:
  - `scripts/gpuq try -- env KAPLUMBA_TEST_MODEL="$HOME/.kaplumba/models/Gxma-4-bit-split" cargo test -p kaplumba-engine --test rate4_8_real_weights_bit_exact four_bpw_layers_and_the_eight_bpw_head_decode_real_weights_exactly -- --ignored --exact --nocapture` — passed, 96.10 s.
  - Same command filtered to `four_bpw_layers_prefill_real_weights_exactly` — passed, 130.45 s.
  - Same command filtered to `eight_bpw_head_decodes_real_weights` — passed, 133.05 s. Peak `top-unused` fell to 0.1 GiB during this isolated head test; swap remained 2586 MiB.
  - `scripts/gpuq try -- cargo test -p kaplumba-engine --test rate4_colmajor_bit_exact production_route_never_sends_four_bit_column_major_weights_to_row_major_kernel -- --exact --nocapture` — passed after restoration, 18.99 s.
  - Layout round-trip unit test passed; real-weight test target compiled; scoped rustfmt and `git diff --check` passed.
- No full-model generation or full-model memory admission was run in T5. The
  route/parity checks use individual projection buffers and do not establish
  end-to-end token or logit coherence; T6 remains responsible for that.

## T6a — Full-model diagnostic harness

- Added `TextModel::forward_with_layer_taps`, an opt-in diagnostic forward that
  copies the last query row after each decoder layer into one fixed
  `[layer_count, hidden_size]` shared buffer. The copies are encoded in the same
  command stream and read after its existing completion boundary. Normal callers
  pass no tap buffer, allocate nothing extra, and add no synchronization.
- Added `TextModel::projection_route_ids` to report the currently selected
  decode GEMV route for every q/k/v/o/gate/up/down projection and the head.
- Added ignored `real_4bpw_coherence.rs`: tokenizes short cases (greeting,
  factual, arithmetic, structured, Unicode, instruction, multi-turn reference)
  plus exact 1k/2k/8k/16k prompt lengths; loads source and repacked models
  serially; records per-layer tap error, raw/capped logits, top-1 margin, and
  source/repacked route IDs to JSON. It rejects non-finite activation/logit
  values and applies the R4 softcapped-logit and greedy-margin bounds.
- `cargo test -p kaplumba-engine --test real_4bpw_coherence --no-run` passes.
  The generated corpus initially re-tokenized after every appended phrase and
  spent 41 s before the model load; batching 256 phrases per expansion reduced
  that to a handful of tokenization passes.
- Safe normal-admission probe (no `KAPLUMBA_FORCE_LOAD`), with
  `KAPLUMBA_CONTEXT_LIMIT=64`, stopped before Metal setup or payload mapping:
  available `11,330,174,976 B`, existing swap `2,711,879,680 B`, weights
  `16,077,993,060 B`, KV `57,687,040 B`, reserves `3,221,225,472 B`, estimated
  peak `19,356,905,572 B`. Even a 64-token request is inadmissible in the current
  policy. Therefore T6's full source/repack run is deferred until T8–T11 make
  normal admission safe; a force-loaded run would violate the spec's memory
  acceptance gate. The existing installed repack also predates T3/T4 manifest
  publication and must not be used; regenerate to a new sibling path first.
- T6a is harness infrastructure only. No whole-model parity, full-corpus
  coherence, or layer-tap sabotage claim is made yet. The sequencing dependency
  is recorded in `plan.md` and `tasks.md`; T6 remains open.

## T8 — Model-specific context policy

- Added `DEFAULT_4BPW_CONTEXT_LIMIT = 16384`; 3 bpw retains the 32768-token
  default. `model_context_limit(bits, max_position_embeddings)` applies the
  process override and model positional cap. The override is cached as an
  optional explicit value, not as a resolved default, so an earlier generic
  `GenerationConfig::default()` call cannot freeze the 3 bpw default for a later
  4 bpw model.
- Pre-load admission resolves the effective limit from inspected checkpoint
  quantization metadata. CLI generation and interactive chat receive that same
  resolved limit. Server loading status and the ready worker executor use the
  helper too. This makes source and repacked 4 bpw checkpoints equivalent as
  long as their validated metadata rate is the same.
- CLI help now describes both model defaults. Explicit overrides remain in
  `64..=32768`; invalid values fall back to the selected model default with a
  diagnostic, and model-declared positional capacity may lower the result.
- `cargo test -p kaplumba-engine --lib
  model_context_policy_uses_bpw_default_and_shared_override_bounds` passed. A
  deliberate selector sabotage made it fail with `left: 32768, right: 16384`;
  restored test passed. `cargo check -p kaplumba-cli -p kaplumba-server` and
  `git diff --check` passed. No model was loaded.

## T9a — Separate layer/head pin selection

- Added `WeightResidencyPlan` with independent layer-trellis and vocabulary-
  head selections. Both stay pinned by default; `KAPLUMBA_UNPIN_VOCAB_HEAD`
  exposes the head-unpinned candidate only for explicit A/B runs. Existing
  `KAPLUMBA_NO_PIN_TRELLIS` still disables both classes. `weight_pin_class`
  distinguishes `model.language_model.layers.*.trellis` and
  `lm_head.trellis`; non-trellis and unknown tensor names are excluded.
- Selected ranges still use the existing page-rounded, merged per-shard lock
  path, so adjacent ranges share one incremental `LlamaMlock` run. Overall
  `eligible_page_bytes` includes both classes, while `requested_page_bytes`
  reflects the selected plan and `disabled_page_bytes` reports the unselected
  remainder.
- `weight_pin_plan_separates_layer_and_vocabulary_head` passed. Sabotaging the
  head selector to reuse the layer flag failed with
  `assertion failed: !plan.pins(WeightPinClass::VocabularyHead)`; restored test
  passed. Existing `mlock_failure_latches_and_retains_successful_prefix`
  passed, as did `cargo check -p kaplumba-engine` and `git diff --check`.
- `scripts/gpuq status`: no active holder, 3.9 GiB top-unused, 2578 MiB swap.
  No checkpoint was loaded. This step does not establish that head unpinning or
  a smaller layer set passes throughput/page-in gates. T9 still needs required-
  hot preflight, class-specific accounting, and three interleaved head and
  candidate-layer A/B pairs at short and 16k context.

## T10 — Embedding and vision exclusion

- Expanded safetensors selection coverage to all eight supported vision name
  prefixes. Every vision entry is present in `excluded_vision` and absent from
  both the text tensor map and text shard lookup. Existing adjacency and
  page-rounding tests cover shared text/vision file pages and nonzero mapping
  offsets.
- Kept the defensive weight-loader skip for vision and added a second guard in
  `raw_view`, so an injected vision name cannot create a zero-copy Metal view
  or dispatch handle. The placement fixture injects a vision `.trellis` into a
  caller-provided selection and verifies that it contributes no arena bytes,
  pins, or residency views; the ordinary embedding test still proves mapped,
  zero-copy, unpinned placement.
- Real source checkpoint census (`KAPLUMBA_TEST_MODEL=~/.kaplumba/models/Gxma-4-bit-split`):
  20,041,212,740 B total, 18,889,725,668 B text, 1,151,487,072 B vision across
  356 tensors. The previous ignored census test expected stale 3 bpw-era totals;
  updated its model-specific assertions to the observed installed checkpoint.
  The real shared-page test measured 0 pages and 0 vision payload bytes sharing
  text pages.
- Fail-first checks: disabling the loader copy exclusion failed with
  `source_bytes` 6 vs 2; routing vision trellises into the pin classifier failed
  with `Some(Layer)` vs `None`; removing the raw-view exclusion failed with
  `InvalidSpan` for the injected vision name. Restored focused tests passed,
  including all-prefix selection, independent pin classification, loader
  placement, page-rounding boundaries, residency filtering, real checkpoint
  census, and real vision overlap. `git diff --check` passed. No model weights
  were mapped or inference run.

## T11 — KV transitions and reset shrinking (implementation checkpoint)

- Added checked FP16 cache allocation accounting and old-plus-new replacement
  peak accounting. The context transition helper charges both generations for
  either growth or reset direction and rejects invalid/overflowing arithmetic.
- `GpuKvCache::reset_to_capacity` rebuilds an oversized allocation at the
  original full-attention rung or sliding capacity 2, clearing position state.
  `TextModel::try_reset_gpu_caches` drains the forward queue before replacing
  buffers; the existing infallible wrapper preserves call-site API behavior.
  Logical host cache reset is factored so `TextModel::reset_caches` shrinks GPU
  state and resets host state together.
- Small-buffer verification: 9 `gpu_cache::tests` pass, covering exact buffer
  bytes and overflow, growth ladder boundaries, sliding-window migration,
  five grow/reset cycles, and an enqueued command-buffer/shared-event ordering
  barrier; the admission transition test passes. Scoped rustfmt check and
  `git diff --check` pass.
- Fail-first results: replacing reset with logical clearing only failed the
  capacity assertion (`left: 16`, `right: 2`). Removing the queue flush failed
  with `cache reset returned before earlier queue work completed: 9.792µs`.
  Both sabotages were restored and the focused tests passed afterward.
- This is an implementation checkpoint, not T11 acceptance closure: token
  equivalence across a model reset and physical memory staircase still require
  the model-loaded acceptance run. No model was loaded because host telemetry
  reported 3.9 GiB top-unused and 2578 MiB swap earlier in this session.
- Reset error plumbing follow-up: `ChatSession::reset` now returns the queue or
  cache error before clearing conversation state, and CLI `/reset` reports that
  failure instead of panicking. Seven `chat::tests` pass; CLI/server compile and
  scoped formatting checks pass.

## T12 — Physical admission (implementation checkpoint)

- Host snapshot now includes `sysctl -n hw.memsize`; reclaimable supply still
  comes from free, inactive, and purgeable `vm_stat` pages. Swap is reported for
  diagnostics and is never added to supply. Admission reserves 20% of physical
  memory plus 1 GiB for driver/scratch.
- KV estimation now charges the actual initial full-cache rung (512 by default)
  even when requested context is shorter, respects model/policy capacity caps,
  uses exact FP16 buffer geometry, and includes both old and replacement KV
  generations for the initial-to-requested transition. The estimate uses the
  selected layer/head pin flags and reports separate conservative pin-byte
  allowances; total text weights remain charged regardless of pin choice.
- Normal rejection emits an executable `KAPLUMBA_CONTEXT_LIMIT=N <binary>
  --model <path>` command when a positive safe context exists. Literal `1` is
  the only force-load bypass; the diagnostic reports estimated peak, supply,
  reserve, and safe context. Other values have no effect.
- Seven admission tests pass (one installed-checkpoint header-only test remains
  ignored unless configured), and CLI/server `cargo check`, scoped rustfmt, and
  `git diff --check` pass. The admission-threshold sabotage (`>` to `>=`) failed
  at the exact-fit assertion. Ignoring the layer pin selector failed with
  selected bytes `(1073758208, 0)` instead of `(0, 0)`; both were restored.
- T12 is not closed: selected pin page ranges now use the loader's per-shard
  page-union helper and feed the T9 wire-limit preflight. The transition
  estimate is still a conservative old-plus-new bound rather than a per-layer
  growth simulation; constrained pre-payload integration and a real checkpoint
  diagnostic remain pending. T9's measured required-hot pin policy also stays
  open. No model was loaded.

## T9 — Required packed-weight residency (implementation checkpoint)

- Added a page-accurate selected pin-range census from header metadata. It
  applies the same EXL3 alignment exclusion, outward page rounding, per-shard
  merging, and `KAPLUMBA_RESIDENT_WEIGHTS` copy behavior as the loader. The
  admission log reports selected layer and head page bytes separately.
- Before Metal setup or payload mapping, model loading now checks the selected
  page union against `RLIMIT_MEMLOCK`, `vm.user_wire_limit`, and
  `vm.global_user_wire_limit`. `KAPLUMBA_FORCE_LOAD=1` bypasses capacity checks
  only; it does not bypass this residency preflight.
- The loader now rejects the model if selected pages are only partially locked.
  It records and prints the precise shortfall, then returning the error drops
  the weight object and its shard mappings. Deliberately disabled classes and
  copied tensors remain explicit plan choices and do not count as failed locks.
- Tests: full `weights::tests` suite: 30 passed, 1 ignored; admission tests and
  CLI/server checks pass. The selected page union fixture covers separate layer
  and head pages plus merged same-shard accounting; the lock-budget test covers
  exact fit and each independent limit. Partial-lock injection now expects a
  `PinFailed` error. Removing that rejection made it fail with `locked_page_bytes`
  16384 vs `requested_page_bytes` 32768. Making the wire-limit comparison always
  accept failed with the expected missing `PinLimit` assertion. Both were
  restored. No checkpoint was loaded.
- On this host, `vm.user_wire_limit` and `vm.global_user_wire_limit` both report
  19,585,050,869 B and shell `ulimit -l` reports unlimited. These hard ceilings
  do not predict remaining per-user wire capacity; a partial kernel `mlock`
  failure is still possible and now fails the load instead of allowing degraded
  output. Current memory status was 3.5 GiB top-unused and 2546 MiB swap.
- T9 remains open for required-hot policy A/B evidence (three interleaved head
  and candidate-layer pairs at short and 16k), decode/page-in gates, and a full
  real-checkpoint lock census. The current default keeps both classes selected.
  Implementation checkpoint commit: `a81cfad5`.

## T3b — Preserve the copied row-major vocabulary head

- The first fresh debug repack completed its full source/destination hashing but
  failed its final loader-compatible identity check: `lm_head.trellis` was
  copied row-major while the new checkpoint-wide `layout: colmajor` made the
  loader expect column-major. `lm_head` is intentionally excluded from the
  transpose (`repack_model.rs::is_layer_trellis`) and the production head
  kernel consumes row-major storage.
- Fixed repacker metadata generation to add `tensor_storage.lm_head.layout =
  "rowmajor"` only when absent. Existing explicit per-head layouts are
  preserved; no tensor bytes or quantization values change.
- Added tests for missing and explicit head overrides and for resolving the
  `lm_head` descriptor as row-major despite a column-major checkpoint default.
  Sabotaging the override made the focused test fail with `left: Null, right:
  "rowmajor"`; restored `cargo test -p kaplumba-engine --bin repack_model`
  passes 14/14. No model was loaded.
- A valid staged head tensor is 1,409,286,144 payload bytes; the shard file is
  1,409,821,632 bytes including safetensors header. Each decode token streams
  the head once, so the implied average is 5,637–8,456 MB/s at 4–6 tok/s.
  This is derived weight traffic, not measured storage/page-in throughput.
  Older profiling of a different 6 bpw checkpoint measured head GEMV at
  4.048 ms and 261.8 GB/s active-kernel bandwidth; do not report that as a
  measurement of this 4/8 checkpoint. Head unpinning A/B and current-checkpoint
  read-rate evidence remain pending under T9 because host memory is below the
  14 GiB load threshold.

## T7 — Template and sampler coherence (verification checkpoint)

- Ran the four ignored `chat_render` cases against
  `~/.kaplumba/models/Gxma-4-bit-split`: marker IDs, first-turn prompt parity,
  multi-turn concatenation, and system-prompt role rendering all pass. This
  loads tokenizer assets only, not model weights.
- `cargo test -p kaplumba-engine --lib sampler::tests`: 7 passed, including
  top-k full-sort parity, top-p normalization, greedy argmax, fixed-seed 200
  draw repeatability, RNG clone/replay, and config validation.
- `cargo test -p kaplumba-engine --test web_sampling`: 7 passed, including
  top-p crossing-candidate boundary, min-p endpoints, penalty edge cases,
  greedy RNG preservation, and seeded/default sampling behavior.
- `device_sampler` compiles, but all 8 integration cases are marked ignored
  because they load the ~12 GiB model. They were not force-run under the
  current 3.5 GiB top-unused / 2546 MiB swap baseline. No cross-process CLI,
  interactive chat, server, or model token-output comparison was run; T7 stays
  open until those gates can run safely.

## T12 — Per-layer KV growth peak (implementation checkpoint)

- Replaced the conservative full-old-plus-full-new growth estimate with a
  simulation of model allocation order: sliding caches grow together at each
  prefill chunk boundary, then full caches grow one layer at a time. Each
  replacement peak includes the old cache set plus the newly allocated layer
  buffers while migration runs. Reset is separately priced as steady context
  buffers coexisting with the initial baseline buffers; admission uses the
  larger of growth and reset peaks.
- Aligned steady sliding-cache capacity with `TextModel::forward`'s actual cap:
  `sliding_window + PREFILL_CHUNK`, further limited by model/policy capacity.
  Before this correction the estimate admitted an unreachable sliding-cache
  ladder rung. The exact fixture totals at 2048/4096/8192 changed from
  55,568,400 / 74,665,080 / 111,965,076 B to 53,585,452 / 72,682,132 /
  109,982,128 B.
- Fail-first check: sabotaged the steady estimator to use the broader full
  context cap. `load_transition_simulates_growth_order_and_reset_overlap`
  failed at context 2048 with simulated allocation 53,585,452 B vs estimated
  steady allocation 55,568,400 B and capacities `[2443, 2048]`. Restored the
  matching sliding cap; the focused admission suite passes 8, with 1 ignored.
  The growth test also exercises interleaved, sliding-only, and full-only layer
  layouts over 64/1024/2048/4096/8192-token contexts.
- `cargo check -p kaplumba-cli -p kaplumba-server` passes. Scoped rustfmt and
  `git diff --check` pass. No model was loaded; current memory pressure still
  prohibits checkpoint acceptance and constrained pre-map measurement.

## 2026-10-20 — Forced source/repack A/B and decode-localization gap

- `~/.kaplumba/models/Gxma-4-bit-split-repacked` is an older untrusted
  directory: the installed-checkpoint admission test failed before Metal setup
  because `kaplumba-repack-manifest.json` is missing. Do not use this path for
  further validation. The staged replacement
  `Gxma-4-bit-split-repacked-verified-20261020` has both manifest files and was
  accepted by the loader's full manifest/file verification.
- Reclaimed only the ignored `target/debug` build cache (26 GiB reported by
  `du`) to create disk headroom; release artifacts and user files were kept.
  `cargo clean --profile dev` raised available disk from 17.7 GiB to 31 GiB.
- With explicit `KAPLUMBA_FORCE_LOAD=1`, a 200-token CLI run on the staged
  repack produced fragmented multilingual text at 14.0 tok/s. It locked all
  16,059,351,040 selected weight-page bytes; no selected page failed or remained
  evictable. System swap rose from 2,809 MiB to 3,556 MiB.
- The same forced CLI command on the row-major source returned
  `Hello! How can I help you today?` and stopped after 9 tokens. It also locked
  all 16,059,351,040 selected bytes. Source load was 8.55 s; repack load was
  36.09 s under the changing pressure. These are diagnostic runs only, not
  memory or performance acceptance measurements.
- Ran the ignored serialized T6 prefill/layer-tap test with the staged repack
  and source, force-loaded serially through `scripts/gpuq try`. It passed all
  11 prompts (14, 20, 27, 21, 19, 22, 29, 1024, 2048, 8192, 16384 input tokens):
  every prefill layer tap and raw/softcapped logit vector was bitwise identical,
  with no first divergent layer. Evidence: `/tmp/kaplumba-t6-force-evidence.json`.
- The route report shows source `layers.0.q_proj` selects
  `linear_gemv_ishizuki_k4_w2`; repacked selects
  `linear_gemv_exl3_k4_mcg`. Thus prefill parity does not test the decode GEMV
  path that differs between layouts. T6's current harness only executes one
  forward per prompt and fails to inspect the autoregressive decode positions
  where the CLI outputs diverge. Added T6b to replay source greedy tokens and
  capture each decode step before changing production kernels.
- During the 818.36 s comparison, peak system swap reached about 5.5 GiB. The
  test ended normally and released its GPU lock. No source or repacked model
  files were modified.
- Added and ran `source_greedy_decode_steps_localize_repacked_divergence` with
  force-load. It writes `/tmp/kaplumba-t6-decode-force-evidence.json` and fails
  at decode step 0: prefill top token is identical (`9259`, margin `2.34375`),
  but feeding it to the models produces layer-0 activation divergence at channel
  0 (5,375/5,376 channels differ, normalized RMS `0.9918`, max abs `21.96875`).
  The resulting softcapped logits have normalized RMS `1.0444`, max abs
  `48.609375`; next greedy tokens differ (`236888` vs `236855`) with source
  margin `4.046875`. This is a diagnosable R4 failure, not a near tie.
- The route report at the first q projection is source
  `linear_gemv_ishizuki_k4_w2` versus repacked
  `linear_gemv_exl3_k4_mcg`. This is the first production path discrepancy after
  exactly equal prefill. The failing step is autoregressive GEMV, not sampler or
  prompt rendering.
- A diagnostic `KAPLUMBA_OWN_GEMV=1` source run selects
  `linear_gemv_exl3_k4_mcg` for row-major K4 and remains coherent for `Hey`.
  Therefore the generic decoder works for row-major weights; the suspected
  defect is its `perm_mode=1` column-major fallback (or data/activation passed
  to that branch). Do not yet enable the slower `_colmajor_contig4_bench` kernel:
  the existing real-q microbenchmark measured 3,624 us candidate vs 838 us
  production, and its quality result alone does not prove full-model coherence.
### T6 decode-dispatch root cause (2026-10-20)

- Prefill is bitwise identical source versus repack across all 11 real-model
  prompt sizes, but teacher-forced decode first diverges at layer 0 after the
  source's first generated token. The force-loaded diagnostic reports final
  softcapped-logit normalized RMS 1.0444 and max absolute error 48.609375.
- Source row-major decode reaches the ordinary K4 GEMV dispatcher. Repacked
  column-major decode branches on `permutation_mode == 1` and directly calls
  `encode_gemv_fused3` for QKV and `encode_gemv_fused2_mlp` for gate/up. Both
  entry points dispatch `linear_gemv_ishizuki_k3_*` MSL kernels and do not accept
  a rate/codebook parameter. They therefore cannot decode K4 payloads correctly.
- The earlier per-projection K4 candidate benchmark did not cover this full
  model branch. Its direct projection CPU-reference check passed, while the
  full-model candidate-route smoke test remained incoherent because the fused
  K3 branch bypassed the ordinary K4 dispatcher.
- Intended correction: keep fused QKV and gate/up decode only for K3 MCG; for
  other rates/codebooks, use `encode_linear` per projection and the existing
  ordinary down-projection/finalize path. Extend route evidence and focused
  tests so the K4 branch cannot silently re-enter a K3 fused kernel.
- Memory status at investigation time was `0.4 GiB top-unused`, ~3.2 GiB swap;
  earlier a repack load failed closed when `mlock` was short by 275,333,120 B.
  Do not infer acceptance from the forced diagnostic run. A fresh serialized
  teacher-forced comparison is still required after the code fix and safe
  admission.

### T6 decode-stage isolation and fallback (2026-10-20)

- Added opt-in first-layer decode stage taps to `forward_with_layer_taps`:
  layer input, Q/K/V after rotary/norm, attention output, pre-FFN norm, gate,
  up, activation, and layer output. Copies stay in the existing command buffer;
  normal forward paths pass no stage buffer and do no diagnostic copies.
- Forced baseline after K3 QKV/MLP guards: stage 0 layer input, Q, K, V, and
  attention output are bitwise equal. First difference is `pre_ffn_norm`:
  5,376/5,376 values differ, normalized RMS 10.5921, max absolute 388.16.
  Gate/up then diverge. This isolated the remaining defect to the column-major
  O projection/post-attention residual/norm/transform sequence.
- With `KAPLUMBA_NO_POST_ATTN_DUAL_TRANSFORM=1` and
  `KAPLUMBA_NO_FINALIZE_O_DUAL_TRANSFORM=1`, source and repack compare exactly
  for all 9 teacher-forced `Hey` decode steps through end-of-turn: every captured
  stage and softcapped logit is bitwise equal, greedy IDs match, and violations
  are empty. Evidence: `/tmp/kaplumba-t6-no-o-dual-transform.json`. This was a
  diagnostic force-load, not a T14 memory acceptance run.
- The safe default now restricts decode fused QKV, O/post-attention transforms,
  and gate/up matvecs to K3 MCG with column-major layout. K4 follows ordinary
  per-projection GEMVs and separate residual/norm/transform dispatches. The
  default-path teacher-forced test then passed with the same exact result and no
  diagnostic disable flags. The first attempt guarded the obvious fused O
  entrypoint but still diverged because the generic O projection branch had a
  second post-attention/pre-FFN dual-transform fusion. Applying the same K3
  support predicate to both transform encoders closed that path. Final evidence
  is committed at `spec/4bpw-coherence-memory-pressure/evidence/t6-decode-default.json`
  (9 steps, zero stage/logit differences, zero violations); the original output
  remains at `/tmp/kaplumba-t6-k3-fusion-guards-default.json`.
- Guard test passes for K3 MCG and rejects K4, non-MCG, non-decode, and wrong
  layout. Sabotaging `fused_k3_o_post_attn_supported` to always return true made
  it fail with `assertion failed: !fused_k3_o_post_attn_supported(true, &k3,
  &k4, &k3)`; restored test passes. This is a dispatch predicate test, not a
  substitute for the real model comparison.
- A K4 colmajor candidate route was reached after the K3 guard, but its full
  model output matched the generic fallback's failure (layer0 normalized RMS
  0.4541, logit max 45.875). Forcing generic EXL3 GEMV on both checkpoints also
  retained the mismatch. Neither K4 GEMV route alone explains the decode defect.
- To run the real diagnostic, I closed Firefox and stopped `rust-analyzer` under
  the user's explicit force-load authorization. Once memory recovered, both
  model processes fully locked 16,059,351,040 B with zero evictable pages. The
  test still used `KAPLUMBA_FORCE_LOAD=1` because admission safe-context was 0;
  its result proves decode parity only, not the normal memory policy.
- After the T6c dispatch fix, reran the complete prefill corpus serially with
  `KAPLUMBA_FORCE_LOAD=1`, `KAPLUMBA_CONTEXT_LIMIT=16384`, and
  `scripts/gpuq try -- cargo test --release -p kaplumba-engine --test
  real_4bpw_coherence source_and_repacked_layer_taps_and_logits_match_serially
  -- --ignored --nocapture --test-threads=1`. It passed in 805.14 s. All 11
  inputs (7 short, then 1,024/2,048/8,192/16,384 tokens) have bitwise-equal
  layer taps, raw logits, and softcapped logits; max absolute error and
  differing-value counts are zero. Evidence:
  `spec/4bpw-coherence-memory-pressure/evidence/t6-prefill-default.json`.
  Both source and repacked weights fully locked 16,059,351,040 B with zero
  evictable pages. Admission safe-context remained 0, so this is forced
  coherence evidence only; it does not satisfy T14 or prove speed.
- A first 200-token CLI comparison appeared to diverge, but it used a stale
  `target/release/kaplumba`: `cargo test --release` had rebuilt the engine test
  binary without relinking the CLI. Discard that output as invalid evidence.
  Rebuilt the CLI with `cargo build --release -p kaplumba-cli` and repeated the
  exact greedy prompt on both checkpoints. Both generated 200 IDs and their
  token-ID line SHA-256 values match:
  `be5f1efcd39a5c1359ad4ecb559b3d6e3ddd1f24453fb4d6f6621a7aa9d4c8dd`.
  Both runs fully locked 16,059,351,040 B with zero evictable weight bytes;
  admission safe-context was still 0, so this remains forced diagnostic
  evidence. Machine-readable record:
  `spec/4bpw-coherence-memory-pressure/evidence/t7-cli-200-exact.json`.
- Added `KAPLUMBA_T6_DIAGNOSTIC_PROMPT` so this exact CLI prompt could be replayed
  through prefill and teacher-forced decode taps. The source/repacked prefill and
  all 16 decode frames are bitwise identical, with no violations; evidence is
  `spec/4bpw-coherence-memory-pressure/evidence/t6-sky-decode.json`. The prompt
  override unit test passed. Replacing its helper with a `None` result made the
  test fail (`left: None, right: Some("sky is blue?")`); restored behavior
  passes. Earlier 9-step `Hey` evidence remains valid but is narrower.
- The first `--benchmark` run exposed a 4,864 B packed-span mismatch
  (`22,024,960 B` supplied vs `22,020,096 B` expected). `QuantizedLinear` stores
  the tensor extent in 16-bit words, but buffer-backed GEMV/GEMM validators
  inferred the region from the end of the aligned shard view. Added sliced
  entrypoints for both dispatches and pass `packed_len * 2` bytes from model
  callsites, retaining old inference only when no explicit extent exists.
  Conversion/overflow tests pass. A synthetic shared-buffer GEMV test passes
  exact-span parity, rejects inferred trailing bytes and one-word-short spans;
  sabotaging `gemv_buffer_sliced` to ignore the supplied size failed with
  `packed buffer length 6178 does not match 6144`.
- After exact-span dispatch, one serial forced 2k/8-warmup/128-token A/B pair
  completed: source `9.224 pp/s`, `0.287 tg/s`; repack `9.199 pp/s`, `0.288
  tg/s`. Both locked 16,059,351,040 B with no evictable weight pages. Swap rose
  from 2,209,999,749 B to 2,351,893,053 B, and admission safe-context was 0.
  Record: `evidence/t6e-benchmark-forced-pair.json`. The pair verifies the
  benchmark path and suggests similar performance, but is invalid for the
  stable speed/memory gate and is only one pair.
- Ran three interleaved short-context greedy CLI A/B pairs (31 prompt tokens,
  200 generated tokens each) after the exact-span fix. Source/repack decode
  medians were `13.177/12.780 tok/s` (repack `-3.013%`); source range
  `12.780..13.189`, repack range `12.772..12.802`, MAD `0.012/0.008`.
  Prefill medians were `21.772/21.800 tok/s`; TTFT medians were
  `1.424715/1.425534 ms`; load medians `8.478/19.814 s`. Existing swap was
  roughly 2,227 MiB before and after; no growth was visible at gpuq's rounded
  MiB resolution. Machine-readable evidence:
  `evidence/t6-speed-short-three-pairs.json`. Decode's median delta is larger
  than the two MAD values, while the source range includes the repack median;
  this short sample does not cleanly establish speed neutrality. The R12 16k
  A/B set, real-footprint/swap gates, and normal admission remain open.
- Rechecked the opt-in `KAPLUMBA_K4_COLMAJOR_BENCH=1` kernel against the sky
  prompt after the O/post-attention fix. Prefill remains bitwise exact, but the
  candidate diverges from the first decode frame at layer 0 `q_after_rope`;
  nine steps exceed R4 max-logit tolerance (e.g. step 3 max abs `0.10449` vs
  `0.05`). Greedy IDs still match through the captured 16 frames, which is
  insufficient for R4. Evidence:
  `evidence/t6-sky-k4candidate-rejected.json`. Keep this candidate disabled;
  its earlier microbenchmark was also slower than production.
- Remaining: rerun the full real-model prefill corpus after the default guard,
  complete the full K4 200-token CLI/chat/server corpus, measure decode
  throughput at 16k against the row-major baseline, and finish
  T9/T11/T12/T14 acceptance. The 11-prompt prefill and one 200-token CLI prompt
  are complete; neither closes the fixed output corpus.
# T17 — Interactive chat forced admission and best-effort pinning (2026-10-21)

- `--chat` now passes a per-call forced-admission option to
  `TextModel::load_from_dir_with_force_load`; it does not mutate process-wide
  environment state. The existing terminal-without-prompt path sets
  `arguments.chat` before model loading, so it receives the same behavior.
- Admission override does not alter `WeightResidencyPlan`: layer trellises and
  vocabulary head remain selected for pinning. Forced loads also continue if
  the OS pin-budget preflight rejects the full requested set. The loader attempts
  the complete set; if `mlock` leaves a shortfall, forced mode warns with exact
  evictable bytes and continues. Non-forced loads retain the fail-closed path.
- First real `--chat` verification had `KAPLUMBA_FORCE_LOAD` unset and reached
  forced admission, but macOS refused the last 57,819,136 bytes (`errno=35`);
  before best-effort behavior was added, the loader correctly rejected the
  incomplete pin. The subsequent forced run, still with the env var unset,
  loaded in 28,348 ms and pinned all 16,059,351,040 eligible bytes (failed=0,
  evictable=0). Admission reported `safe_context=0`, requested=16,384, estimated
  peak=24,607,001,404 B, available=16,526,737,408 B. The process reached the
  interactive chat prompt and exited on stdin EOF. No app was closed.
- Failure-injection test `scripts/gpuq try -- cargo test -p kaplumba-engine
  --lib weights::tests::partial_lock_fails_closed_and_keeps_each_model_warning
  -- --exact --nocapture` passed. It exercises two strict failures (EPERM and
  ENOMEM) and a forced partial-lock success with exact one-page locked/one-page
  evictable accounting. `cargo test -p kaplumba-engine --lib admission::tests`
  passed 12 tests (one ignored checkpoint-only test); CLI `chat_flag_and_conflicts`
  passed; `cargo check -p kaplumba-cli`, release build, rustfmt checks, and
  `git diff --check` passed. Build output contains pre-existing warnings.
- This changes admission and residency policy only; it does not alter weights,
  math, cache representation, or generated token quality. If the OS leaves pages
  unlocked, paging can still lower speed or cause the load/generation to fail.
- Code/spec commit: `febd3f70`; task ledger closure follows separately.

## T9b — default vocabulary-head pin policy (superseded by T9c)

- Commit: `b1373b86dc182b0697c289144ebbcc2b674b6136`.
- User selected the first swap-reduction candidate: keep layer trellises pinned
  and leave the vocabulary head unpinned by default. No model load is authorized
  for this task.
- This temporary default was superseded by the user's correction in T9c.
- Expected gain is up to 1,409,302,528 B of reclaimable clean file-backed pages.
  This is a policy estimate, not a measured reduction in swap. Speed and page-in
  behavior remain unverified until the required interleaved model A/B runs.
- `cargo test -p kaplumba-engine --lib
  weights::tests::vocabulary_head_is_unpinned_by_default_and_requires_explicit_opt_in
  -- --exact` passed without loading a model. Reversing the default made it fail
  at `!vocabulary_head_pin_enabled(true, false, false)`; restored test passed.
- `git diff --check` passed. `cargo fmt --check` reports existing formatting
  differences in unrelated server files and pre-existing sections of
  `weights.rs`; those unrelated hunks were not included.

## T9c — restore vocabulary-head pinning by default

- Commit: `31395cd1eb4a4d7d4e02264d74c4be0c4fe7d584`.
- User requested the vocabulary head be pinned again. The default is restored
  to pinning both transformer layer trellises and the vocabulary head;
  `KAPLUMBA_UNPIN_VOCAB_HEAD` remains an explicit A/B-only opt-out.
- Focused test `weights::tests::vocabulary_head_is_pinned_by_default_and_can_be_unpinned_explicitly`
  passes. Reversing the helper made it fail at
  `vocabulary_head_pin_enabled(true, false)`; restored test passed. `git diff
  --check` passed. No model was loaded. Commit hash follows below.
