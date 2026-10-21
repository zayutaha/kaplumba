# Implementation notes: 4 bpw decode at 15.8 tok/s

## 2026-10-20 — User authorized implementation through target

The user explicitly directed implementation and continued work until the
15.8 tok/s whole-model decode target is met. This supersedes the earlier
research-only boundary. Start with F2's already measured transform-row reuse;
do not promote it to default until production bit/coherence, memory, and
unprofiled A/B gates pass. Continue researching a new candidate if the measured
whole-model gain is insufficient. No production implementation is claimed yet.

### T4a — validated transformed-input offset API

- Commit `6bcdb7e4` adds
  `LinearKernels::encode_gemv_with_transformed_offset`; existing
  `encode_gemv` remains the offset-zero wrapper and is marked inline. The raw
  fallback is likewise retained at offset zero for existing users.
- Nonzero offsets are checked for `u16` alignment, checked `in_features*2`
  and offset addition, buffer extent, packed-weight 4-byte alignment, K4/MCG,
  column-major layout and the exact opt-in K4 route. The nonzero path explicitly
  binds the exact PSO so other env-selected GEMVs cannot consume the row.
  `pretransformed=false` writes its transform at the same checked offset.
- Focused checks:
  `cargo test -p kaplumba-kernels transformed_offset_tests --no-fail-fast`
  passed4/4, covering offset0/nonzero, short/misaligned/overflow, unsupported
  rate/codebook/layout/route and unaligned packed offsets. The GPU test command
  was run through `scripts/gpuq try` with the opt-in exact K4 flag:
  `KAPLUMBA_K4_COLMAJOR_W2_EXACT=1 cargo test -p kaplumba-engine --test rate4_colmajor_bit_exact exact_k4_reads_the_validated_transformed_row_offset -- --exact --test-threads=1 --nocapture`.
  It passed at128x128. A deliberate mutation binding the GEMV input at byte0
  instead of the requested256 failed at the bitwise output assertion; the
  mutation was reverted and the final source passed again. This proves the
  tested engine test reaches the changed binding. No model was loaded and no
  end-to-end performance or model-coherence result is claimed.
- Device status before the final test: no GPU holder, queue0, about0.6GiB
  top-unused, existing swap1772MiB. This small synthetic test did not load the
  checkpoint or change model memory admission.

### T4b — model wiring in progress

- Added an opt-in `KAPLUMBA_K4_TRANSFORM_REUSE=1` path, requiring the existing
  `KAPLUMBA_K4_COLMAJOR_W2_EXACT=1` switch. The default remains the existing
  recompute path. Route eligibility checks K4/MCG/column-major, packed offset
  alignment, no `KAPLUMBA_OWN_GEMV`, distinct complete input-sign vectors, equal
  projection input widths, actual producer availability, and no
  `input_transform` ablation. The request is cached once per process; descriptor
  checks avoid new per-projection environment locks.
- Q/K/V consumers now have offsets0, `2*K`, and `4*K` bytes; Gate/Up have0 and
  `2*K`. Only ordinary one-token K4 GEMV consumers use nonzero offsets. Shared
  transforms remain on the existing offset-zero path; absent V, cross-layer
  precomputed norm, unsupported descriptors, and prefill keep existing behavior.
  Existing precompute dispatch order keeps all consumers ahead of MLP scratch
  reuse and Down's offset-zero transform.
- Added checked byte-offset arithmetic and CPU tests for exact K4 descriptor
  selection and computed offsets. `cargo check -p kaplumba-engine` passes. The
  direct T4a GPU test passes after restoring two separate deliberate mutations:
  (1) GEMV reads row0 instead of row1; (2) input transform writes row0 instead
  of row1. Each produces a clear all-output bitwise mismatch. These prove the
  direct interface, not the model's QKV/MLP role mapping.
- Full16-step source/repack teacher-forced parity and a selected K-row mutation
  now pass under force-load. Normal memory admission and valid application
  performance remain outstanding; do not promote the route or claim a production
  tok/s result.

### T4b forced diagnostic screen — 2026-10-20

- The normal admission gate rejected the verified repack at context16384:
  estimated peak24,607,001,404B versus14,394,277,888B reclaimable,
  `safe_context=0`. Following the user's earlier force-load instruction, ran
  six31-prompt/200-token diagnostics with `KAPLUMBA_FORCE_LOAD=1`; none is valid
  acceptance or a normally admitted performance run. Each run pinned
  16,059,351,040B.
- Alternating order was baseline/reuse for three pairs. Rates: baseline
  13.442/13.361/13.312 tok/s; reuse13.484/13.405/13.409. Medians13.361 and
  13.409 (+0.36%, about0.27ms/token saved). This is far below the11.54ms/token
  required from the historical13.36 baseline and comparable to observed
  run-to-run spread. Do not call it a demonstrated speed improvement or target
  progress.
- All six repack streams were byte-identical at200 token IDs; a source-checkpoint
  run with reuse also matched. This is one greedy prompt, not full teacher-forced
  or layerwise quality proof.
- `vm.swapusage` stayed at1,772MiB, but top-unused remained0.6–0.9GiB and every
  load required the diagnostic override, so the screen cannot qualify memory or
  performance. Logs:
  `evidence/force-{baseline,reuse}-screen-{1,2,3}.log` and
  `evidence/force-source-reuse-screen-1.log`; each records `safe_context=0`.
- `rate4_colmajor_bit_exact` does not pass as a whole-file suite in either mode:
  with the exact route flag, a test explicitly asserting default routing fails;
  without it, the new offset test refuses to run. Both modes also report the
  existing `the_four_and_six_bpw_colmajor_kernels_match_the_cpu_reference`
  threshold failure (142/1024 K4 fp16 values differ by1 ULP). The focused exact
  offset test passes with its required flag; all4 kernel offset unit tests and
  all196 engine library tests pass. Do not claim the integration suite passes.
- T4b is correctness-qualified as an opt-in candidate. T4c remains open because
  the screens required force-load and the gain is not resolved against noise.

### T4b actual engine parity and mutation — 2026-10-20

- Ran `real_4bpw_coherence::source_greedy_decode_steps_localize_repacked_divergence`
  twice serially through `scripts/gpuq try`, with the fixed31-token prompt and
  `KAPLUMBA_FORCE_LOAD=1 KAPLUMBA_K4_COLMAJOR_W2_EXACT=1`: first with
  `KAPLUMBA_K4_TRANSFORM_REUSE=1`, then with reuse set to0. Each test loads the
  source checkpoint, captures16 greedy/teacher-forced decode steps, releases
  it, then loads the repack and verifies the same tokens. Both passed in253.14s
  and258.15s. No concurrent model processes.
- Candidate report has prompt_tokens31,16 steps,410 exact K4 route selections,
  no first divergent layer, no violations, and zero differing values in every
  per-layer tap, named stage, raw logit, and softcapped logit. Candidate and
  fallback evidence compare bit-for-bit after removing route-path fields;
  token IDs match. This covers sliding/full attention including absent V, actual
  ordinary GEMV consumers, and shared scratch lifetimes on this prompt.
- To prove the role offset matters through generation, changed the K projection
  offset from row1 to row0, rebuilt the release CLI, and ran the fixed31/200
  candidate. The resulting IDs first differ from baseline at generated token104.
  Restored the source offset to row1 immediately. Mutation log:
  `evidence/t4b-mutated-k-row.log`. Rebuild the release binary after restoration
  before any further CLI result.
- Evidence files: `evidence/t4b-force-candidate-coherence.json`,
  `evidence/t4b-force-fallback-coherence.json`,
  `evidence/t4b-force-coherence.log`, and
  `evidence/t4b-force-fallback-coherence.log`. Both model runs required
  `KAPLUMBA_FORCE_LOAD=1`, reported safe_context0 and pinned16,059,351,040B;
  system swap remained1,748MiB. This is strong functional evidence but fails
  normal admission. T4b code can be committed as a disabled candidate; T4c owns
  normal-memory/performance qualification.
- Marked the offset helpers `#[inline(always)]` so the existing offset-zero
  call path does not gain an extra Rust call from the API refactor. Final
  `cargo build --release --bin kaplumba` passed; `cargo fmt --all -- --check`
  passed; `cargo test -p kaplumba-engine --lib` passed196/196 (4 ignored);
  `cargo test -p kaplumba-kernels transformed_offset_tests --no-fail-fast`
  passed4/4; the focused actual Metal offset test passed. The larger
  `rate4_colmajor_bit_exact` file has the two known configuration/reference
  failures recorded above and was not represented as wholly green.

### F5 — direct adjacent 64-bit load rejected — 2026-10-20

- Probe: `research/ulong_pair_load.swift`; it clones the exact K4 production
  kernel and replaces the two adjacent `uint` expressions with a device `ulong`
  read, reinterpreted as low/high words. Lane0 retains its direct ring-wrap
  loads; every other lane uses the candidate. No MCG decode, float accumulation,
  K order, finalizer, or reduction changed.
- `scripts/gpuq try -- swift spec/4bpw-decode-15_8/research/ulong_pair_load.swift "$PWD"`
  passed all32,768 word-basis pairs, raw and finalized identity on12 synthetic
  shapes (including K tails), and real checkpoint Gate, Down, and K fixtures.
  The `KAPLUMBA_WORD_SABOTAGE=half-order` mutation failed at
  `bit=0 lane=1 previous=0 expected=1` (exit1); positive code was rerun before
  the mutation.
- Cold rotating 407–462MB working-set A/B used16 interleaved pairs plus8 A/A
  pairs per shape. Baseline/candidate medians in ms per projection:
  5376x4096:0.049239/0.050886 (−3.21%); 5376x21504:0.227821/0.232495
  (−1.95%); 21504x5376:0.234993/0.242765 (−3.18%). The negative deltas are
  consistently larger than the corresponding A/A variation. Reject F5.
- No product files changed for F5. Compiled instruction/register identity was
  not collected because qualified full-kernel timing already regressed. This
  reports no measured physical-bandwidth change.

### F6 — installed drafter is not loadable as a standalone model — 2026-10-20

- Attempted a single-model 31/200 fixed-prompt screen with
  `Drafter-eepos-exl3-6bpw` via `scripts/gpuq try`. It exited before GPU load:
  `invalid JSON: missing field text_config`. Checkpoint config identifies
  `architectures: [DFlashDraftModel]`, `model_type: qwen3`, five draft layers,
  `target_layer_ids: [1,12,23,35,46,57]`, and `num_target_layers:60`; current
  Engine `ModelConfig` expects the wrapped `text_config` schema and implements
  no DFlash forward path. No drafter output or acceptance ratio was measured.
- On-disk draft directory is1.1GB. Adding that resident draft to the target's
  admission estimate (24,607,001,404B at16k) gives a lower bound near25.7GB,
  already above the24GiB physical device before any draft KV/temporary buffers.
  The target itself currently requires `KAPLUMBA_FORCE_LOAD=1`, so a two-model
  run is not a safe candidate on this box. Reject F6 before dual-model loading.
- Evidence: `evidence/f6-drafter-output.log`. No product changes. A DFlash
  implementation and a changed memory budget would require their own scoped
  design; this did not qualify as a drop-in speed candidate.

## 2026-10-20 — Scope confirmation and project audit

The user confirmed ordinary decode, the fixed 31/200-token short benchmark,
15.8 tok/s, identical bits, unchanged memory safeguards and separately measured
bandwidth. The initial request was specification-only. Subsequent steering asks
for thorough feasibility testing to establish whether the proposed work is worth
implementing; bounded isolated probes are now authorized. Product integration
remains future work. No new probe or model result is claimed in this section.

### Baseline and evidence boundaries

- Audit base: `8ecc8bb1`; exact-order K4 checkpoint commit `76147b9f`.
  Existing server edits in `crates/server/src/{api.rs,assets.rs,worker.rs}`,
  untracked `scratch/`, and the three untracked prefill-research evidence files
  are unrelated and must stay out of this work's commits.
- Historical current-best K4 candidate: median 13.363 tok/s, range
  13.363–13.372, versus fallback 12.613, range 12.613–12.652 (three interleaved
  pairs). Evidence: parent `evidence/t15-exact4-speed.json` and
  `t15-exact4-ab3.txt`. Summary evidence does not preserve every raw run or the
  full binary/environment identity; reproduce it before final acceptance.
- Parent `t15-exact4-coherence.json` has 16 teacher-forced steps, 411 route
  entries, no first divergent decode layer and no violations. The separate
  200-token source/candidate stream identity is recorded in its speed ledger.
  These finite observations do not establish every possible input's quality.
- Coverage correction from source inspection: the focused row/column raw-FP32
  test at `crates/engine/tests/rate4_colmajor_bit_exact.rs:674–686` exercises
  only 128x1024, 1024x1024 and 5376x5376. The parent notes also named
  5376x21504 and 21504x5376, but those are in a different synthetic/CPU-reference
  microbenchmark, not that raw row/column assertion. Treat those two direct
  raw-equality coverage claims as unestablished until T2 runs them with sensitive
  mutations. No new tests were run to make this audit observation.

### Packed byte census

Installed source: `~/.kaplumba/models/Gxma-4-bit-split`.
Verified repack: `~/.kaplumba/models/Gxma-4-bit-split-repacked-verified-20261020`.
`quantization_config.json` identifies MCG, K4 layer payloads, K8 head with an
explicit row-major override, and column-major default. Text config has 50 sliding
and ten full-attention layers, hidden5376, FFN21504, vocabulary262144.

Read-only census command used:

```sh
jq '[.tensor_storage | to_entries[] |
  select(.key == "lm_head" or (.key | startswith("model.language_model.layers."))) |
  .value.stored_tensors | to_entries[] |
  select(.key | endswith(".trellis")) |
  {name:.key, bytes:.value.n_bytes}] |
  {count:length, bytes:(map(.bytes)|add),
   families:(group_by(.name|split(".")[-2]) |
     map({name:(.[0].name|split(".")[-2]), count:length,
          bytes:(map(.bytes)|add)}))}' \
  ~/.kaplumba/models/Gxma-4-bit-split-repacked-verified-20261020/quantization_config.json
```

Result: 411 matrices, 16,052,649,984 packed bytes per complete step.
Per-family values are in `plan.md`. This is neither total file size, physical
footprint nor physical DRAM traffic. The head is 1,409,286,144 bytes;
Gate+Up+Down total 10,404,495,360 bytes. The ten tied K/V layers have no separate
V weight pass. Metadata's logical shape alone does not override physical layout.

### Earlier instrumented profile, analyzed during the audit

Existing file `/tmp/kaplumba-t15-exact4-profile.txt` predates the request to stop
coding; no new model was loaded for this audit. SHA256:
`0067f774598a509b197e9e215d65bb6451eb97330eaf40a8b5834dad0b0c8855`.
Its recorded command enabled `KAPLUMBA_GPU_PROFILE=1`, `_DECODE=1`,
`KAPLUMBA_K4_COLMAJOR_W2_EXACT=1`, context16384 and force load.
The printed rate was 10.913 tok/s; it is distorted diagnostic timing and must
not replace the unprofiled 13.363 baseline or be used as an overhead subtraction.

Filtering one-row tables after the 31-token prefill excludes the earlier two
one-row warmups and yields 199 decode tables. Median attributed own times (ms):
Gate14.151, Up14.384, Down14.853, Q6.912, O6.748, K3.075, V2.698,
head5.417, attention2.845. Profile labels/stamps are not true matrix frequencies
or counts of actual dispatches. This ranks FFN as a candidate; it does not prove
its removable milliseconds or actual DRAM bandwidth. The raw file is ephemeral;
future acceptance needs newly archived complete logs.

### Concrete code findings

- `linear_repacked.metal:5396–5529`: exact K4 candidate, SG8, K visitation
  `sg + n*8`, unroll4, two words per lane, `ulong` extraction, scalar FP
  multiply/add expressions and ordered final reduction. Algebra gives shift20
  for every lane and permits the native-32 identity in `plan.md`.
- `linear_repacked.metal:58–77`: the K3 native-32 extractor already exists.
  It supplies a design precedent, not a directly callable K4 decoder: fields
  are separated by three bits rather than four.
- `linear.rs:1888–1942`: current exact K4 route is opt-in; unsupported
  column-major rates fail closed to the layout-aware EXL3 decoder.
- `model.rs:3762–3823`: fused QKV/QK/MLP/O support is explicitly K3 MCG.
  `model.rs:3180–3238` shows the ordinary K4 MLP path. Those guards prevented
  real corruption and must not simply be lifted.
- `linear.metal:507` writes finalized projection values to half.
  `elements.metal:324–333` reads half Gate/Up before GELU. Existing
  `linear.metal:2030–2067` applies GELU to float Gate/Up instead. A K4 fused
  finalizer therefore needs both pre-GELU half roundings; its source cannot be
  copied blindly from K3. The later half activation boundary must survive too.
- `model.rs:2824–2871` has separate Gate/Up input-transform offsets when their
  complete sign/scale vectors differ. Sign-only equality is insufficient.
- `generate.rs:1315–1331` divides actual `decode_steps` by `decode_duration`.
  Keep the CLI definition; do not import an emitted-token numerator from chat.
- `encoder.rs:280` already offers a decode-only submission threshold. Earlier
  `spec/decode-alu-rate-18t/implementation_notes.md` records neutral 50/2500
  measurements on K3. Its separate dispatch-ablation section bounds particular
  K3 utility work near0.95ms. Neither number establishes a current K4 saving.

### Reference provenance and applicability

- Read-only oMLX checkout exists at `reference/omlx`, commit
  `3f2d07e8dff257119329e0a2e9821df81182f05d`.
  `omlx/custom_kernels/bonsai/csrc/quantized.h:878–980` uses multiple output
  accumulators per SIMD group, reuses activation loads, and performs SIMD
  reduction. Its affine scale/bias quantization and reduction are different
  from EXL3; it establishes morphology to study, not bit-identical K4 math.
- Same checkout `omlx/patches/qwen35_verify_qmm.py:23–44` distinguishes split-K,
  huge-N multi-SIMD and multi-row matrix paths. It explicitly acknowledges
  numerical divergence. Its batched verification path is outside this scope;
  neither its reduction nor tile geometry is an accepted K4 port.
- Verified present read-only EXL3 checkout `/tmp/kaplumba-refs/exllamav3`, commit
  `a3bfbfd0d3c0cea67815146a19fcd2bb3f84709a` (MIT).
  `exllamav3/exllamav3_ext/quant/codebook.cuh:54–85` defines MCG multiply,
  mask/XOR and half addition; `:103–125` pairs decodes. CUDA-specific `lop3`
  cannot be assumed on Apple. The pinned file is also available at
  [the upstream source](https://github.com/turboderp-org/exllamav3/blob/a3bfbfd0d3c0cea67815146a19fcd2bb3f84709a/exllamav3/exllamav3_ext/quant/codebook.cuh).
- [Apple M4 Pro specifications](https://support.apple.com/en-ie/121553)
  establish273 GB/s as rated bandwidth, not a measured sustainable guarantee.
- [Apple counter documentation](https://developer.apple.com/documentation/xcode/analyzing-apple-gpu-performance-using-counter-statistics)
  describes isolated-pass counter collection. The
  [GPU performance guide](https://developer.apple.com/documentation/xcode/optimizing-gpu-performance)
  separates shader profiling, overlapping execution and isolated counters.
  A replay counter is not whole-model unprofiled bandwidth.
- [Apple MTLMathMode documentation](https://developer.apple.com/documentation/metal/mtlmathmode)
  describes potentially result-changing fast/relaxed transformations.
  Earlier `spec/decode-20tps-large-gain-research/second_audit.md` measured
  load-only rewrites changing compiled raw results under fast math. Changing
  baseline math mode to make two new kernels agree would change the contract.
- Working native capture/replay instructions and real nonempty counter exports
  already exist in `spec/decode-boost-30pct/evidence/t93-tooling/README.md`.
  `/usr/bin/gpucapture` and `gpudebug` still exist on this box. Discovery of
  executables is not a fresh successful capture or K4 limiter measurement.

### Rejected paths to avoid repeating without a new mechanism

Parent T15 records: changed-order contig4 failed full-model parity; two-output
tiling measured12.979 tok/s in one forced diagnostic; vec2 measured13.156 versus
13.330 exact-order in its interleaved comparison; unroll8/direct MCG spelling
did not establish a gain. None demonstrates 15.8. Historical K3 15.7–16 tok/s
results, 250 GB/s head/probe results, copy ceilings, and the withdrawn
96-byte/128-byte burst theory are not K4 acceptance evidence.

### Drafting checks and pending research

Scope/doc consistency, links, byte sums, unit arithmetic, task mapping and git
whitespace checks will be recorded after completion. No test coverage or
candidate speed claim is made merely by drafting requirements.
Append probe source hashes, exact commands, positive/mutation results, discarded
candidate timing, environment state and cleanup here as research proceeds.

## 2026-10-20 — F0 completed; continue new feasibility work

- User explicitly instructed continued new feasibility experiments after failed
  ideas. F0 is a completed research checkpoint, not a completed speed target or
  authorization to install its failed candidates. F1 is now specified.
- `research/feasibility.swift` reads all three production linear source parts
  in `combined_source()` order and compiles a baseline-only library separately
  from the candidate library. `elements.metal` is compiled separately for the
  real ordinary GELU step. CompileOptions remain default throughout. Probe
  clone identity checks distinguish source/library integration from arithmetic
  changes. The probe calls these PSOs directly; engine dispatch remains a future
  integration gate.
- All1024 ring basis bits ×32 lanes ×8 states agree on CPU and GPU. A wrong
  neighbor changes1536 mapped states. All65536 MCG states match independent
  CPU half-bit reconstruction; the state corruption changes65536 values.
  These protect extraction/MCG primitives, not the full model.
- Twelve GEMV shapes include real Q/K/V/O/FFN dimensions, small/tail cases,
  a256-byte packed-buffer offset and complete finite baseline writes. The
  original-body clone matches raw and finalized outputs. Native-32 extraction
  nevertheless changes18211 raw and43 finalized outputs on K5376/N21504;
  Down K21504/N5376 changes4999 raw and18 finalized values. GPU integer
  identity narrows the failure downstream; no disassembly proves the exact
  compiler reassociation. No native-32 performance timing was taken after failure.
- Fused finalizer is compared against actual separate projection finalizers,
  element-library GELU and linear input transform. Five widths each cover
  random, explicit half-transition/subnormal and signed-zero inputs. Half-edge
  failures are3/1024,38/5376 and175/21504. At index536 reference b5ef
  (−0.3708496) becomes b5f0 (−0.37109375). Preserve this real one-ULP failure;
  do not excuse it with the random/real-weight positives.
- Grouped Gate/Up matches raw outputs on five shapes, including K592 tail,
  and real layer0 packed weights with actual SUH/SVH and Down SUH. Activations
  are synthetic; this is not a real generated-activation or full-model result.
  The full combined real-weight fixture matches despite the separate adversarial
  finalizer failures. Both results are retained.
- Final16-pair rotating screen,462422016 packed bytes: separate median
  .451026ms, grouped .460643ms; paired gain median−2.00215%, range
  −7.77432…9.00974%. Eight A/A controls median .16948%, range
  −7.36636…8.31815%. Earlier positive screens were within similarly broad
  variation. No launch-grouping gain is established.
- Four actual selected-candidate mutation runs exit1: MCG65536 differing states,
  ring1536, omitted-half47 at width128, wrong-Up128 at K128/N128. The final
  unmutated complete run exits0 with `NATIVE32_QUALIFIED false`,
  `FINALIZER_QUALIFIED false`, `GROUPED_QUALIFIED true`. The last flag is a
  fixture equality result, not performance or production qualification.
- Raw logs: `evidence/f0-complete.log` and four `f0-sabotage-*.log` files.
  Tested shader additions: `research/f0-candidates.metal`. Probe source SHA256
  `302b7dc7e30c916fe4aa369c60e6460f8bfeb953babe996467c3248de07534a7`;
  executable `d90a3212ee9ee25abdebd2250aa43451078dcb044a6b7541454be9fb019525a9`;
  additions `739cfd3d8b3d71782673f4e65c7da7b2e8f427140a7ca06efad003cbc6bc763d`.
- Environment: Apple M4 Pro; macOS27.0 build26A5425a; Swift6.4
  (swiftlang-6.4.0.34.1). No full model loaded. Probe owns canonical nonblocking
  flock in-process and never starts an engine child. Buffers are bounded; largest
  rotating weight set462MB. `gpuq` reported approximately1.2GiB unused and
  1796MiB swap throughout the final sequence; ending `vm.swapusage` reports
  1796.31M used. Rounded status readings do not prove exact zero swap delta.
  Native DRAM counters were not collected. Product engine/kernel diff is empty.

Reproduce the final source (temporary executable directory must exist):

```sh
swiftc -O spec/4bpw-decode-15_8/research/feasibility.swift \
  -o /tmp/kaplumba-4bpw-158-research/feasibility
scripts/gpuq status
scripts/gpuq try -- env \
  KAPLUMBA_RESEARCH_SHADER=/tmp/kaplumba-4bpw-158-research/candidates.metal \
  /tmp/kaplumba-4bpw-158-research/feasibility "$PWD"
# Each invocation below must exit1 with its named equality failure.
scripts/gpuq status
scripts/gpuq try -- env KAPLUMBA_RESEARCH_QUICK=1 KAPLUMBA_RESEARCH_SABOTAGE=mcg \
  /tmp/kaplumba-4bpw-158-research/feasibility "$PWD"
# Repeat the same command with ring, rounding, then grouped; status before each.
# Restore by unsetting KAPLUMBA_RESEARCH_SABOTAGE and rerun the complete probe.
```

Current verdict: the initial roadmap cannot be sold as a demonstrated15.8
solution. Continue under F1; do not integrate the rejected variants or lower
acceptance. F0 checkpoint commit: `652313e8`; staged whitespace checks pass.

## 2026-10-20 — F1 preserves bits but adds cost; F2 specified

- `research/partial_partition.swift` and generated `research/f1-candidates.metal`
  preserve every SIMD group's original K4 visitation and arithmetic. Partitions
  1/2/4/8 launch256/128/64/32 threads, emit all8 partials, then perform the
  original ordered eight-add reduction in a second kernel.
- All four variants match the unmodified baseline raw FP32 and finalized FP16
  on twelve synthetic shapes, including real Q/K/V/O/FFN dimensions, K592 tail
  and a256-byte packed offset. Each partial slot is NaN-prefilled and checked
  finite. Baseline/probe clone matches. This is direct-PSO fixture evidence,
  not production dispatch/full-model coverage.
- Actual mutation runs exit1: partial+1 at P2/K128/N128 gives64 raw differences;
  swapping ordered reduction slots1/7 at P1 gives78. Logs preserved in
  `evidence/f1-sabotage-{partial,reduce}.log`; normal run is `f1-partial.log`.
- Sixteen ABBA pairs and eight A/A controls per shape/variant include BOTH
  kernels and rotating>=384MiB packed weights. Most medians are1–6% slower.
  Down/P1's+1.68% is not resolved against A/A (median−1.85%, range−7.97…0.00).
  No variant demonstrates a performance gain. Do not integrate or quote a
  token/s improvement. Real-weight/model expansion was not justified afterward.
- New F2 finding from actual source: K4 ordinary projection calls can redo
  transforms already produced at per-projection offsets. The precompute and
  ordinary consumer predicates diverge for unequal SUH vectors. F2 will verify
  the graph and measure reuse; this is not yet a demonstrated engine saving.
- Commands: `swiftc -O spec/4bpw-decode-15_8/research/partial_partition.swift -o
  /tmp/kaplumba-4bpw-158-research/partial_partition`; status then `scripts/gpuq try
  -- env KAPLUMBA_PARTIAL_SHADER=/tmp/kaplumba-4bpw-158-research/partial-candidates.metal
  /tmp/kaplumba-4bpw-158-research/partial_partition "$PWD"`. Repeat with
  `KAPLUMBA_PARTIAL_SABOTAGE=partial` or `reduce` and expect exit1. Probe records
  ownership in the engine's human-readable format and releases flock on exit;
  status confirms no live holder. No full model loaded or product source changed.
# F1 immutable checkpoint

Research sources, mutation evidence, timing results and F2 continuation were
committed as `f90d371e` (`spec/4bpw-decode-15_8: F1 reject partial split`).

## 2026-10-20 — F2: existing transformed rows are a qualified small mechanism

- Source: `research/transform_reuse.swift`; unchanged production linear,
  repacked, algebra and element libraries/default Metal compilation. No new
  kernel arithmetic, product edits, model loading or extra model-weight copy.
- Complete actual SUH-vector census across60 layers finds unequal QKV and
  Gate/Up vectors in every layer. Their ordinary K4 fallbacks repeat170 QKV
  and120 Gate/Up transforms after preparation. This is a graph/dispatch count,
  not290 removed projections or a measured application speedup.
- Same transform/finalizer PSOs with32/64/128/256/512/1024 threads match all
  output bits and prefix/suffix canaries at widths128,256,384,640,1024,5376,
  8192,16384,21504 with random, half-edge and signed-zero inputs. Actual device
  results contradict `linear.metal:465–474`'s claim that64 threads necessarily
  writes nothing at42 blocks. Do not change the default based on that fact:
  geometry alone has no replicated chain-level timing benefit.
- Fused input-norm QKV rows match standalone transforms of the stored half
  normed row at six widths, V present/absent and three fixtures. Real layer0
  Q/K/V widths8192/4096/4096 and layer5 Q/K widths16384/2048 match every raw
  FP32/final FP16 bit using their actual trellises/SUH/SVH. Real layer0 MLP
  matches Gate/Up raw/half, GELU activation, Down transformed input, Down raw
  and output half. Three input fixtures and geometry32/64/128/256 tested.
  Inputs/norm vectors are synthetic: no generated activations or model logits
  were tested. No claim of universal/all-model exactness is made.
- Actual final-source mutations exit1: missing transform grid produces256
  differences at width5376/g64; missing finalizer grid produces256; wrong Up
  input changes21504 Up raw values and5362 final Down half values; wrong QKV
  offset changes4096 K and4096 V raw values. Logs are
  `evidence/f2-sabotage-{missing,missing-finalize,offset,qkv-offset}.log`.
  Restored final confirmation exits0 through the complete positive/timing path.
- Long cold rotating sets: MLP520224768B, sliding QKV440401920B, full
  QK445906944B. Each timestamp covers the complete chain, including preparation,
  projection transforms/GEMVs/finalizers and MLP GELU/Down work.32 MLP rotations
  or16 QKV rotations per buffer;16 ABBA pairs and8 A/A controls per arm.
  No sum of independent percentages or cold microbenchmark equals app speed.

| Reuse-only chain | Screen1 paired gain | Screen2 paired gain | Screen2 median paired saving |
|---|---:|---:|---:|
| sliding QKV |3.2135% (1.8066…6.5407)|2.5784% (0.7942…4.4902)|5.6089us/layer|
| full QK |1.6431% (0.0360…3.7716)|1.3635% (−0.0843…3.8546)|3.1257us/layer|
| MLP |0.7048% (−0.5244…1.0982)|0.5433% (−0.2899…1.0017)|3.8593us/layer|

- Screen2 sliding A/A median−0.2027%, range−0.7900…1.1575%; all16 candidate
  pairs are faster in both sliding screens. Screen1 A/A median−0.4160%, range
  −1.4614…0.7563%. Narrow QKV is the clearest positive signal. Full QK and
  MLP remain small relative to control variation.64-thread geometry alone MLP
  median+0.0677% then−0.0016%; do not integrate geometry based on these numbers.
- Screen1 is `evidence/f2-long-repeated.log` (before adding a separate finalizer
  mutation selector; the normal arithmetic/timing path is unchanged). Screen2
  is `evidence/f2-confirmation.log`, final source SHA256
  `1bb522f03708530b9449ec1664cc6b30bcf46d6b07e7b92a6438a8375a973b7a`,
  executable `ec704d09c357f08118601b154f8357542c108192be80aba035d8a30c373f1e37`.
- Ending status: no live GPU owner, about2.0GiB unused, existing swap1788MiB;
  exact ending `vm.swapusage`1788.31M. No full-model memory acceptance was run.
  Reuse requires no additional scratch; production lifetime and memory behavior
  still require T4a/T4b/T11.15.8 tok/s and physical250 GB/s remain unproven.
- Revised plan prioritizes explicit validated transformed offsets and exact K4
  consumers; native-32 and fused-finalizer failures stay rejected. F3 will use
  native K4 observations for the larger residual gap. No default changed.

Reproduction (status before every GPU invocation; temporary executable):

```sh
swiftc -O spec/4bpw-decode-15_8/research/transform_reuse.swift \
  -o /tmp/kaplumba-4bpw-158-research/transform_reuse
scripts/gpuq status
scripts/gpuq try -- env KAPLUMBA_TRANSFORM_LONG=1 KAPLUMBA_TRANSFORM_ONLY64=1 \
  /tmp/kaplumba-4bpw-158-research/transform_reuse "$PWD"
# Independently repeat each selector; each invocation must exit1.
scripts/gpuq status
scripts/gpuq try -- env KAPLUMBA_TRANSFORM_QUICK=1 \
  KAPLUMBA_TRANSFORM_SABOTAGE=missing \
  /tmp/kaplumba-4bpw-158-research/transform_reuse "$PWD"
# Selectors: missing, missing-finalize, offset, qkv-offset.
# Restore by unsetting KAPLUMBA_TRANSFORM_SABOTAGE and rerun the long command.
```

F2 immutable checkpoint: `a7285375`, including source, final positive and four
mutation logs, measured priorities and the still-open F3 continuation.

## 2026-10-20 — F3: native K4 capture works; residual diagnosis

- `research/native_capture.swift` captures one actual unchanged K4 PSO dispatch
  using default Metal options and synthetic packed/input buffers. Canonical
  nonblocking GPU flock surrounds capture and separately wraps `gpudebug`
  replay. The child is the native debugger, never an engine child that would
  deadlock taking the same lock. No model loaded or product code changed.
- Gate K5376/N21504:1344groups; Down K21504/N5376:336; KV K5376/N4096:256;
  all256 threads/group. NaN-prefilled outputs become entirely finite/nonzero;
  exact function, shape, grid and first/last output bit checksums are logged.
- Compiler statistics from actual PSO:380 instructions,324 ALU,51 FP32,
  40 FP16,70 INT32,9 INT16,21 device loads,48 temporary/24 uniform registers,
  zero reported spilled bytes. These are compiler statistics, not dynamic
  instruction counts or proof that all cache stalls are absent.

| Native replay diagnostic | Gate | Down | KV |
|---|---:|---:|---:|
| instruction-throughput limiter |89.01%|85.40%|77.42%|
| integer/complex limiter |74.77%|78.89%|66.92%|
| total occupancy |39.76%|34.25%|36.20%|
| manager target |43.07%|47.20%|50.38%|
| tool GPU read bandwidth, GiB/s |161.06|177.85|136.58|
| MMU limiter |16.24%|16.90%|14.58%|
| last-level-cache limiter |23.42%|20.98%|21.45%|

- These default-state single-dispatch replays contain clock/cache transients.
  Their GPU/capture timings are not unprofiled projection times, and rates are
  not whole-model memory bandwidth. Exported native units are GiB/Second; do
  not compare their numbers directly with the250 decimal GB/s diagnostic.
  Limiter percentages overlap and must not be added or called a universal
  hardware ceiling. Supported inference: investigate removable instruction/
  integer work before assuming a DRAM-only bottleneck. F4 tests load exchange
  while keeping the ulong/FP code that F0 changed.
- Captures184/176/136MiB; one bounded synthetic projection each. Native sessions
  9/14/19 were explicitly terminated; final list says no active sessions. Ending
  GPU status no holder, around2.3GiB unused and1788MiB existing swap. Source
  SHA256 `f3cc1fac3a47d9cabd9c18a08d34487270ee0a1e37a9e363e1a5f902bf897924`;
  executable `14a68a748ff4c5bc47208c3d2c620ffe7cb8bde18314f3f47a0e6866df23d0f8`.
  `evidence/f3-*` archives capture/profile/counter text and native JSON. Large
  temporary traces are not committed and will be removed after export.
- Prior K3 diagnostics in `spec/decode-boost-30pct/evidence/t93-tooling/README.md`
  provided the capture/replay procedure. Prior K3 load-sharing experiments in
  `spec/decode-20tps-large-gain-research/second_audit.md:19–50` motivate F4 but
  use a different ring mapping. The16-bit multiply/LUT/unroll failures there
  remain negative evidence; do not repeat them unchanged.

```sh
swiftc -O spec/4bpw-decode-15_8/research/native_capture.swift \
  -o /tmp/kaplumba-4bpw-158-research/native_capture
scripts/gpuq status
scripts/gpuq try -- env MTL_CAPTURE_ENABLED=1 \
  /tmp/kaplumba-4bpw-158-research/native_capture "$PWD" gate \
  /tmp/kaplumba-4bpw-158-research/k4-gate.gputrace
scripts/gpuq status
scripts/gpuq try -- /tmp/kaplumba-4bpw-158-research/native_capture --replay \
  -t /tmp/kaplumba-4bpw-158-research/k4-gate.gputrace --timeout 60 \
  -c status -c 'profile run --gpu-state default --exec serial --embed'
# Read the returned session ID; do not reuse a fixed old ID.
# Through the same lock wrapper: go /performance/shaders; info comp0;
# go /performance/timeline/counters/integer_and_complex; info/fetch limiter;
# go /performance/timeline/counters/bandwidth; info/fetch gpu_read_bandwidth.
# Terminate that session before capturing/replaying down, then kv.
```

F3 immutable checkpoint: `14006764`.

## 2026-10-20 — F4: exact word exchange does not improve K4 speed

- `research/word_sharing.swift` and generated `research/f4-candidates.metal`
  test fixed SIMD-up with direct lane0 wrap, indexed SIMD, indexed local quad
  with direct boundary words, and uniform rotate-up. All retain the existing
  ulong state windows, original FP/K order and original eight-part reduction.
  Production-default libraries and an unchanged-body clone control are used.
- Each actual loader passes32768 GPU word-pair basis fixtures, covering1024
  individual ring bits ×32 lanes, with output sentinel initialization. All
  four variants match raw FP32 and finalized FP16 on twelve synthetic matrix
  shapes, including real projection dimensions, K592 tail and256-byte packed
  offset. Real layer0 Gate/Down/K weights with actual SUH/SVH and synthetic
  sine inputs match too. This is fixture equality, not production/model coverage.
- Seven actual final-source mutations exit1. Wrong fixed wrap fails at bit960/
  lane0; wrong quad boundary at bit64/lane4; rotate delta2 at bit0/lane1.
  Selected decode corruption in each of the four actual GEMVs changes64 raw
  outputs at K128/N128 and fails explicitly. Restored full run exits0. Files:
  `evidence/f4-sabotage-*` and `evidence/f4-word-sharing.log`.
- Cold sets>=384MiB,8 rotations per timestamp,16 ABBA pairs and8 A/A controls
  include the entire GEMV. Final-source repeated outcomes (positive=gain):

| Variant | KV K5376/N4096 | Gate K5376/N21504 | Down K21504/N5376 |
|---|---:|---:|---:|
| fixed up + wrap load |−16.970%|−9.712%|−13.308%|
| indexed SIMD |−2.371%|−0.786%|−4.283%|
| quad + boundary loads |−19.619%|−14.077%|−16.926%|
| fixed rotate |−0.152%|−0.106%|−3.250%|

- Rotate is unresolved/neutral on KV/Gate and slower on Down. No variant merits
  integration or a token-rate estimate. Fewer source-level loads did not imply
  fewer DRAM bytes or faster dispatch. The earlier three-variant exploratory
  run was superseded by the preserved four-variant restored run; reference-PDF
  tooling was complete before the final timing run.
- Primary API verification: downloaded current
  [Apple MSL specification](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf),
  revision2026-06-04, pp220–221/227–228, sections6.10.2/6.10.3. Indexed lane
  selection may vary, fixed up/rotate uses uniform delta1, and rotate wraps.
  All lanes execute the exchange before optional direct boundary replacement.
  Prior K3 mapping/source provenance remains in F3; no K3 mapping was applied
  to this32-word K4 ring. No AGPL code ported.
- Source SHA256 `9f66469ec37a553f0ccc49b7c8bcae1ee8a8ad25443aea2954430b5ed905353d`;
  executable `3025eba6dfe51420efd58714047492a9b40ef84e67caadd9b2a92930460effe6`;
  generated shaders `26ecbd5986124d4ec33289c7b5cd209385a350711f460ba181c8a2fa7633cf08`.
- Resulting spec: F2 buffer reuse is the demonstrated small mechanism worth an
  isolated integration screen, with unchanged32-thread utility geometry first.
  No mechanism tested here closes the11.5424ms target gap. Full model generation,
  sampling/memory regressions and15.8 tok/s are still unproven. Product engine,
  kernels, scripts and defaults have not changed during this research.

```sh
mkdir -p /tmp/kaplumba-4bpw-158-research
swiftc -O spec/4bpw-decode-15_8/research/word_sharing.swift \
  -o /tmp/kaplumba-4bpw-158-research/word_sharing
scripts/gpuq status
scripts/gpuq try -- env \
  KAPLUMBA_WORD_SHADER=/tmp/kaplumba-4bpw-158-research/word-candidates.metal \
  /tmp/kaplumba-4bpw-158-research/word_sharing "$PWD"
# Status before each mutation; each selector must exit1, then restore full run.
# KAPLUMBA_WORD_SABOTAGE selectors: wrap, quad-boundary, rotate-wrap,
# gemv-fixed, gemv-indexed, gemv-quad, gemv-rotate.
```

F4 immutable checkpoint: `57bb53c0`. Final audit: research sources/evidence and
all four specification documents retained; no engine/kernel/script diff since
the research checkpoint. No native debug sessions or live GPU owner remain.
Temporary executables, synthetic traces and downloaded reference PDF/text are
removed after preserving sources, hashes, text/JSON exports and mutation logs.
Recreate the temporary directory before reproduction. Unrelated server edits
and prefill research files remain untouched.

## 2026-10-20 — F7: private Metal storage is not a speed path

- `research/private_storage.swift` loads only layer0 Gate, Down and K trellis
  tensors from the verified repack; it does not instantiate the model. It copies
  each packed tensor with a Metal blit into an explicitly `.private` buffer and
  dispatches the same exact K4 column-major shader on shared/private weights.
  All three raw output buffers matched bit-for-bit; `storageMode` reported
  shared0/private2.
- Blit times were1.2015ms and0.7029ms for the two58,802,752-byte Gate/Down
  buffers, and0.0913ms for the11,010,048-byte K buffer. This is conversion
  overhead and duplicated allocation; do not extrapolate a full-model peak
  from three tensors.
- The GPU was already highly variable. Gate paired median was0.9035ms shared
  versus0.9089ms private, with paired gain range−28.4…+48.6%; A/A ranged
  −41.1…+40.6%. Down paired median was0.3272ms versus0.3147ms (private slower
  about0.95% by the script's gain convention); paired range−12.7…+19.1% and A/A
  roughly−2.0…+2.3%. K paired median0.04970ms versus0.04944ms, apparent private
  gain0.38%, while A/A reached−5.19…+2.02% and one private timestamp spiked to
 0.195ms. These measurements cannot resolve the sub-1% medians.
- F7 rejected: no stable projection gain, expected full-model duplicate during
  conversion, and no basis for a decode-rate claim. Do not port private
  placement. Raw run is `evidence/f7-private-storage.log`; script SHA256 and
  log SHA256 are recorded in the following checkpoint update.
- Reproduce: `scripts/gpuq status`; then
  `scripts/gpuq try -- swift spec/4bpw-decode-15_8/research/private_storage.swift "$PWD"`.
  The script itself acquires the canonical nonblocking GPU flock, and the
  command does not load a model.
- F7 commit: `c5b499b0`. Probe SHA256
  `0055093d5f6da9856d2a08f61148fcd02e7009cf6acbf9ca81160d324fbb9702`;
  evidence SHA256
  `bd160b9db3d3de700e0d7a0939c6f4e1c9b7a543b2f471c0e7f9627fb46aa6b5`.

## 2026-10-20 — F8: packed K4 MCG arithmetic is exact but slower

- `research/vector_decode.swift` clones the exact K4 column-major GEMV and
  replaces each eight-state scalar decode loop with a K4-specific packed
  decoder. It keeps the original64-bit window source and scalar activation
  multiply/add order. The production `extract_v_mcg_32` helper is K3-spaced
  (3-bit offsets); using it unchanged first produced128/128 raw differences on
  a128x128 fixture. The corrected isolated K4 helper uses four-bit-spaced
  shifts and the subsequent full run matched all bits.
- Restored comparator results: raw FP32 and finalized FP16 matched on synthetic
 128x128,592x256,5376x4096,5376x21504,21504x5376 with packed offset256, plus
  actual layer0 Gate, Down and K packed tensors. The mutation adds1.0 to one
  candidate decoded state.128x128 does not enter the four-tile unrolled loop;
  the592x256 fixture catches it with128 raw and4 finalized-half differences.
  The actual observed failure is in `evidence/f8-sabotage-selected-state.log`.
- Final restored paired medians: synthetic5376x4096−10.44%, synthetic
  Gate5376x21504−10.38%, synthetic Down21504x5376−1.88%; real Gate−1.11%,
  Down−1.51%, K−9.28% (gain positive means candidate faster). Some A/A runs
  contain large scheduling spikes, but all real projection medians are slower;
  no new K4 shader path is justified.
- Initial unrolled-loop pattern matching missed because Swift multiline-string
  indentation did not match source whitespace. After replacing by anchored
  state/accumulator markers, candidate compiled. No production file changed.
  Reproduce via `swiftc -O spec/4bpw-decode-15_8/research/vector_decode.swift
  -o /tmp/kaplumba-vector-decode`, then `scripts/gpuq status` and
  `scripts/gpuq try -- /tmp/kaplumba-vector-decode "$PWD"`. Mutation:
  `scripts/gpuq try -- env KAPLUMBA_VECTOR_DECODE_SABOTAGE=selected-state
  /tmp/kaplumba-vector-decode "$PWD"` exits1 with a packed-MCG comparator
  mismatch. Final restored full run exits0.
- Probe SHA256
  `235159de6c44bcc491eba32a2624614975559fbbc349a9d48fd83f654ac29a04`;
  positive evidence SHA256
  `462aa0aed63d5af2743e537dc7d3cdd02e9bc3e0cbd1bc2502a8f6597ffb9de1`;
  mutation SHA256
  `323f1d66e28331764d05a80d71899a1342ea66875c71f0a9bf10975020e0f8e0`.
- F8 commit: `b2ca0005`.

## 2026-10-20 — F9: exact MCG LUT loses on random state reads

- `research/decode_lut.swift` builds a65,536-entry /131,072-byte fp16 table on
  GPU by calling the same `decode_state_mcg` used by baseline. Every entry is
  finite after construction. Candidate clones the exact K4 GEMV, retains the
  64-bit state window and accumulation order, and replaces only the scalar
  state decode with `float(lut[state])`.
- Raw FP32 and finalized FP16 outputs matched on synthetic128x128,592x256,
 5376x4096,5376x21504,21504x5376 (packed offset256) and actual layer0 Gate,
  Down and K. Corrupting only the selected first state entry10570 in the table
  fails at128x128 with1 raw/128 finalized-half differences. Evidence:
  `evidence/f9-sabotage-entry.log`.
- Paired whole-GEMV medians: real Gate baseline0.22324ms/LUT1.14975ms
  (−80.59%), Down0.22898/1.15118ms (−80.13%), K0.04199/0.22470ms (−81.30%).
  Large synthetic projections showed the same roughly80% regression. The
  working set was not timing-limited by the table construction; each projection
  repeatedly reads random 16-bit entries. LUT rejected, no product change.
- Reproduce with `swiftc -O spec/4bpw-decode-15_8/research/decode_lut.swift
  -o /tmp/kaplumba-decode-lut`, then `scripts/gpuq status` and
  `scripts/gpuq try -- /tmp/kaplumba-decode-lut "$PWD"`. Mutation:
  `scripts/gpuq try -- env KAPLUMBA_DECODE_LUT_SABOTAGE=entry
  /tmp/kaplumba-decode-lut "$PWD"` exits1 on the first comparator.
- Probe SHA256
  `78477f9c251404a84671111d8c25ad12009f0eb4c0296723d594ca363c613da7`;
  restored evidence SHA256
  `e154881be8885eea8ccd195f8983cecfce0d51f97b70ce01a8e5b43d52e5807e`;
  mutation SHA256
  `df69c87dbe6ed6bf78db315b3c4f9d2a6339270c90ec08928a3323c1e37024bc`.
- F9 commit: `b5cde05a`; task/hash ledger update: `648eb36a`.

## 2026-10-20 — F10: one exact dispatch for Q/K/V is promising

- `research/fused_qkv.swift` derives a fused kernel from the production exact K4
  body. It flattens the Q/K/V output-tile grids. Every threadgroup selects one
  projection and local tile uniformly, then uses that projection's separate
  packed weights, transformed-input buffer, shape and output. Its body keeps the
  original loads, state decoding, accumulator order and threadgroup reduction.
  The comparison sequence includes three unchanged GEMVs plus three identical
  finalizers versus one fused GEMV plus the same finalizers.
- Synthetic Q256/K128/V128 and layer0 real Q8192/K4096/V4096 raw FP32 and
  finalized FP16 outputs are bit-identical using random half inputs. This is a
  projection-level identity check, not actual model activations/coherence.
  Routing V through K weights causes the synthetic V comparator to fail with
 128 raw/128 final-half differences (`f10-sabotage-route.log`).
- Three initial16-pair screens gave real layer0 paired medians+2.18%,+4.00%,
  +4.19%; two improved32-pair screens gave+5.59% and+6.45%. Final run medians
  are serial0.327375ms/fused0.295500ms, paired gain+6.45%, serial A/A−0.356%,
  fused A/A+0.034%. Its paired gain range−1.90…+69.50%; serial A/A had a
  +30.81% extreme and fused A/A ranged−8.51…+1.72%. Pair-level arrays are
  retained in `evidence/f10-fused-qkv-pairs.log`. Positive direction is
  repeatable, but timing is noisy and not a model-level gain.
- The final harness reuses preallocated serial shape buffers; before that fix,
  each serial projection allocated a small shape buffer during encoding. GPU
  timestamps exclude CPU setup but the cleaned harness removes this confound.
  It still does not load actual SUH-transformed model vectors, measure full
  generation, or prove memory admission. F10 justifies an opt-in product
  prototype and forced source/repack coherence checks; do not promote by
  default or claim the15.8 target.
- Reproduce: `swiftc -O spec/4bpw-decode-15_8/research/fused_qkv.swift
  -o /tmp/kaplumba-fused-qkv`, `scripts/gpuq status`, then
  `scripts/gpuq try -- /tmp/kaplumba-fused-qkv "$PWD"`. Mutation:
  `scripts/gpuq try -- env KAPLUMBA_FUSED_QKV_SABOTAGE=route
  /tmp/kaplumba-fused-qkv "$PWD"` exits1 on synthetic V selection.
- Probe SHA256
  `7d16b9808b486f1e07a5a52a9bb5e75c3e08652bda01bb3cb627e51c5ae64366`;
  final pair log SHA256
  `6c490ffcac5bfc05235eb55b7f365abcec222bf627660a05a0aa38f00b5acf2a`;
  mutation log SHA256
  `fa4fb0b4f61f3d3957181facaa7ee81438c32958cc8ad4d3dec5e8f872fb268a`.
- F10 commit: `98079b8a`; task/hash ledger update: pending.

## 2026-10-20 — F11a: port exact K4 QKV dispatch

- Added `linear_gemv_ishizuki_k4_fused_qkv_exact`, generated by
  `research/generate_fused_qkv.swift` from the production
  `linear_gemv_ishizuki_k4_colmajor_w2_exact_bench` body. The only shader
  changes are three-way selection of packed weights, transformed input rows,
  and raw outputs, plus flattening three output-tile grids. The exact inner
  arithmetic, K traversal, SIMD reduction and per-projection finalizers remain
  unchanged.
- Added `LinearKernels::encode_gemv_fused3_k4_exact`. It accepts three packed
  offsets and three transformed-row offsets, validates K4 dimensions, row
  bounds/alignment and four-byte packed alignment, dispatches the fused raw
  kernel once, then invokes the existing finalizer three times. It does not
  prepare transforms or change model routing; F11b owns that integration.
- `cargo test -p kaplumba-kernels --test fused_k4_qkv_exact -- --nocapture`
  passed with `KAPLUMBA_K4_COLMAJOR_W2_EXACT=1`: synthetic Q256/K,V128 raw FP32
  and finalized FP16 values match three serial calls bit for bit. The test also
  deliberately passes K weights as V and proves the resulting V output differs
  from serial V. Sabotaging the shader's V selection to use K made the test
  fail at `projection 2`, raw output 0 (serial bits1071606428 vs fused bits
 3240791841); restoring V selection made it pass again.
- The first test run exposed an undersized random K4 fixture (allocated half
  the required packed bytes); corrected from `K*N/8` to `K*N/4` u16 words
  before accepting the bitwise result. The final test uses separate Q/K/V input
  rows and nonzero, four-byte-aligned packed offsets.
- `cargo test -p kaplumba-kernels --lib linear::transformed_offset_tests --
  --nocapture` passed 6/6, including invalid dimensions, out-of-range rows and
  bad packed alignment. `cargo fmt --check` and `git diff --check` passed.
- Reproduction (focused GPU test only; no model loaded):
  `scripts/gpuq status`; then
  `scripts/gpuq try -- env KAPLUMBA_K4_COLMAJOR_W2_EXACT=1 cargo test -p
  kaplumba-kernels --test fused_k4_qkv_exact -- --nocapture`.
- Current candidate-screen machine state reported 0.3–0.5 GiB top-unused and
  ~1.7 GiB swap; no whole-model load or decode measurement was attempted. This
  kernel-level proof says nothing about model-level exactness, speed or target
  attainment.
- Generator SHA256 `36c2d32ece4e378f578c92928bb824fb14b1d6b329c99082365daabc38b933e3`;
  kernel source SHA256
  `9e687afc522e536aea381fe36bf49c0153a5348accca85a266acb71fc154f31b`;
  focused test SHA256
  `7e9aca69443d65b4eaaaa698683beaff6a23cd2f92fedd8bdd0fb175eba15b12`.
- F11a commit: `dec5a4b7`; task/hash ledger update: pending.

## 2026-10-20 — F11b: guard exact fused K4 QKV in the model

- Added `KAPLUMBA_K4_FUSED_QKV_EXPERIMENT` as an explicit off-by-default route.
  It requires decode, V, exact K4/MCG/column-major descriptors for Q/K/V,
  equal input widths, and either identical input-sign vectors or the enabled
  F2 three-row transform reuse. It refuses cross-layer precomputed norms so it
  never assumes transform rows that path did not prepare.
- Shared signs bind transformed offset0 for all projections. Distinct signs
  bind the existing rows at byte offsets0, `2*in_features`, and
  `4*in_features`. Packed weights, output signs/outputs and raw scratch remain
  projection-specific. Existing K3 fusion and ordinary fallback are unchanged.
- `cargo test -p kaplumba-engine --lib model::qkv_sign_tests -- --nocapture`
  passed 5/5. Coverage includes the flag, missing V, disabled transform prep,
  precomputed norm exclusion, K3, row-major V, and width mismatch. A deliberate
  mutation replacing the flag predicate with `true` failed the disabled-flag
  assertion at model.rs:275; restoring it passed all 5 tests. `cargo fmt
  --check` and `git diff --check` passed.
- This pure guard test does not prove the full model reaches the kernel. Do not
  call it a source/repack coherence test or speed result. F11c remains pending.
  At last GPU status: 0.5GiB top-unused, about1.7GiB swap; no model run attempted.
- F11b commit: `0d0779ef`; task/hash ledger update: pending.

## 2026-10-21 — F11c: forced route and 31/200 diagnostic screen

- Rebuilt `target/release/kaplumba` with the F11 route and added a trace label
  for `linear_gemv_ishizuki_k4_fused_qkv_exact`. A forced-load 2-token CLI
  probe on the verified repack printed that exact dispatch label. It proves
  reachability, not throughput; one decode token reported41.271 tok/s and is
  too short to use as a speed measurement (`evidence/f11c-route-trace.log`).
- Ran the serialized `real_4bpw_coherence::source_greedy_decode_steps_localize_repacked_divergence`
  test through `scripts/gpuq try`, with exact K4, transform reuse, and fused QKV
  enabled, against `Gxma-4-bit-split` and
  `Gxma-4-bit-split-repacked-verified-20261020`. Forced load was required:
  `safe_context=0`. Both checkpoints reported all16,059,351,040 requested bytes
  locked and no pin failures. The fixed `Hey` prompt is14 tokens; generation
  ended at EOS after10 tokens (9 decode frames). Prefill, every captured layer
  tap/stage, raw/softcapped logits, next-token choices and all generated IDs
  match exactly; report `violations=[]`, first divergent layer `null`.
  Raw log and JSON are `evidence/f11c-force-coherence.{log,json}`. This is a
  forced one-prompt coherence check, not the parent suite or memory acceptance.
- Interleaved three-pair fixed31-prompt/200-token fallback/fused CLI screen,
  both arms forced and using exact K4 plus transform reuse:
  fallback7.684/8.089/7.594 tok/s; fused8.297/8.011/8.415 tok/s. Arm medians
  are7.684 and8.297 (+7.98%); paired speed changes are+7.98%,−0.96%,+10.81%
  (median+7.98%). All runs completed200 tokens without EOS, and each captured
  baseline/candidate response text matched. This is a noisy forced-load screen,
  lacks an A/A arm, has a wide−0.96…+10.81% paired range, and is invalid for
  performance acceptance because admission said `safe_context=0`. It cannot
  be combined with the historical13.36 tok/s baseline as a valid trend. Even
  the candidate median is far below15.8. Per-run logs are retained as
  `evidence/f11c-bench-{baseline,candidate}-{1,2,3}.log`.
- Starting system swap was1708MiB, ended1676MiB; it did not grow in this screen.
  That does not cure rejected admission or make the forced timings acceptable.
- F11c status: actual reachability and forced coherence pass; normal-memory
  performance qualification remains pending. Do not promote the experiment.
- F11c diagnostic evidence/trace commit: `c99b5d88`; status/hash ledger update:
  pending.

## 2026-10-21 — F12a: one dispatch for three exact QKV finalizers

- Changed `encode_gemv_fused3_k4_exact` to use the existing
  `linear_finalize_simd3` pipeline after its fused GEMV. It binds the same
  three raw/sign/output buffer triples and exact per-output block counts as the
  existing K3 helper; finalizer arithmetic is unchanged. Fused QKV now encodes
  two dispatches total (one GEMV + one finalizer), versus six serial exact
  GEMVs/finalizers.
- Strengthened the focused test with distinct Q/K/V output-sign values and
  `MetalEncoder::dispatches_encoded()` assertions (serial6, fused2). The test
  passes with exact raw FP32 and final FP16 bits for all three outputs; the V
  weight-route mutation still fails its raw comparator.
- Finalizer mapping sabotage changed K's bound output-sign buffer to V's.
  The focused test failed with `projection 1 final FP16 bits`, proving the test
  detects a wrong finalizer route. Restoring K's sign binding made the same
  test pass. This failure is diagnostic and was intentionally not committed.
- Commands: `cargo fmt --check`; then
  `scripts/gpuq status`; then
  `scripts/gpuq try -- env KAPLUMBA_K4_COLMAJOR_W2_EXACT=1 cargo test -p
  kaplumba-kernels --test fused_k4_qkv_exact -- --nocapture`.
- This saves two dispatches in the opt-in route but has no model-level speed
  evidence yet. Rebuild and remeasure before making any performance claim.
- F12a commit: `23ba5cc9`; task/hash ledger update: pending.

## 2026-10-21 — F12b: direct finalizer grouping comparison

- Built old F11 code at commit `678c772f` in a detached temporary worktree with
  its own `CARGO_TARGET_DIR`, then removed the worktree and cleaned that target.
  Compared its three-finalizer QKV route against current F12a's single
  `linear_finalize_simd3` route. Both use identical fused K4 GEMV, model,
  prompt, exact K4 and transform-reuse flags; only finalizer grouping differs.
- Strict old/new alternation results (all fixed31 prompt / 200 generated,
  no EOS): old7.699,7.367,7.311 tok/s; new8.433,8.610,8.473 tok/s. Paired
  speed gains +9.5%,+16.9%,+15.9%, median+15.9%; arm medians7.367 vs8.473.
  All three captured response texts match exactly. This supports keeping the
  one-dispatch finalizer in the opt-in route.
- A/A fallback control in this period was7.593 then7.992 tok/s (+5.25%); the
  F12b paired signal exceeds it, but every F12b run still needed
  `KAPLUMBA_FORCE_LOAD=1` with `safe_context=0`. The measurement is diagnostic,
  not production qualification. The new arm median8.473 remains far below15.8.
  The earlier non-interleaved F12b runs are retained as exploratory evidence,
  not included in the paired estimate. F12a's separate fallback/candidate
  screen also had high cross-run drift and remains inconclusive for total-route
  speed.
- Final interleaved evidence:
  `evidence/f12b-interleaved-{old,new}-{1,2,3}.log`. Exploratory runs:
  `evidence/f12b-{old,new}-{1,2,3}.log`. F12a fallback/candidate runs and
  A/A controls: `evidence/f12a-bench-*.log`, `evidence/f12a-aa-*.log`.
- Reproduction used the fixed prompt from R1, `--max-new-tokens 200`,
  `--temperature 0 --metrics`, with each invocation serial through
  `scripts/gpuq try --`. Exact arm env is in each log's admission record;
  old binary SHA is retained in the temporary build only, source commit is
  `678c772f` and new source commit is `23ba5cc9`.
- F12b is complete as a forced diagnostic comparison; normal memory admission,
  A/A-clean repeated qualification, and the15.8 tok/s target remain open.
- F12b evidence commit: `e33e2f1c`; status/hash ledger update: pending.

## 2026-10-21 — T13: default exact-order K4 route

- The likely CLI regression cause was the opt-in gate:
  `KAPLUMBA_K4_COLMAJOR_W2_EXACT` selected the exact-order K4 column-major W2
  kernel, while the ordinary CLI left it unset. Historical fixed31/200 medians
  were12.613 tok/s for fallback and13.363 for exact.
- A release CLI run with the old opt-in flag measured13.397 tok/s on fixed31/200.
  A no-flag run measured13.663, but this result is **not valid evidence for the
  exact route**: at that point, a generic two-column shortcut could return
  before the exact selector. The log is retained as a preliminary timing only:
  `evidence/t13-default-cli.log`. Its command was:
  `scripts/gpuq try -- env -u KAPLUMBA_K4_COLMAJOR_W2_EXACT -u
  KAPLUMBA_NO_K4_COLMAJOR_W2_EXACT KAPLUMBA_FORCE_LOAD=1
  ./target/release/kaplumba --model "$HOME/.kaplumba/models/Gxma-4-bit-split-repacked-verified-20261020"
  --prompt 'Write a detailed explanation of why the sky is blue. Continue
  until the explanation is complete.' --max-new-tokens 200 --temperature 0
- After discovering the shortcut shadow, moved exact K4 selection ahead of the
  generic4/2-column shortcuts. The resulting release binary was rebuilt, but
  no traced full-model run has yet established which PSO the actual checkpoint
  used. The user's interactive transcript reports12.42 tok/s for9 generated
  tokens and12.99 tok/s for113 generated tokens; it has no `KAPLUMBA_TRACE_GEMV`
  output and is not comparable to the fixed31/200 benchmark. That load reported
  10,192,764,928B available, `safe_context=0`, and1,702,761,595B swap used.
  A later status showed only0.1GiB top-unused and3304MiB swap, so do not run
  another model until memory pressure clears.
- Focused route identity and direct K4 tests pass: raw FP32 and final FP16 values
  compare bitwise against row-major on128x1024,1024x1024 and5376x5376 fixtures.
  The transformed-row offset test passes with no enabling flag. These establish
  the kernel and selector behavior, not that the full CLI selected that PSO or
  achieved13.36 tok/s.
- Added `KAPLUMBA_NO_K4_COLMAJOR_W2_EXACT=1` as an explicit fallback control.
  Exact selection now requires K4/MCG and column-major descriptors. The route
  diagnostic exposed that non-MCG tensors could be mislabeled as the exact MCG
  pipeline; `ishizuki_gemv_pipeline` and route naming now keep those codebooks
  on their EXL3 path. K3/K8, admission, QKV fusion and transform reuse remain
  otherwise unchanged; reuse still requires its own opt-in.
- Focused validation passed: default and explicit-fallback route checks,
  production route boundaries (including Plain/Mul1 codebooks), exact raw/final
  K4 equality, validated transformed-row offset, kernel env-flag cache tests
  (2/2), engine QKV guard tests, `cargo fmt --all -- --check`,
  `git diff --check`, and `cargo build --release --bin kaplumba`. The route
  selector test was deliberately inverted: it failed with expected
  `linear_gemv_ishizuki_k4_colmajor_w2_exact_bench` but got
  `linear_gemv_exl3_k4_mcg`; restoring the selector made it pass.
- The preliminary13.663 run used `KAPLUMBA_FORCE_LOAD=1`: memory admission logged
  `safe_context=0`, estimated peak24,607,001,404B versus14,696,726,528B
  available. All16,059,351,040 requested bytes were locked; system swap was
  about1640MiB before and1632MiB after. This restores the previous speed under
  forced diagnostic conditions, not normal-memory acceptance. It is also not
  accepted as exact-route timing due to shortcut shadowing. The15.8 target and
  normal-admission gate remain open.
- T13 code/evidence commit: `62e336cf`. Follow-up ledger update records T13
  complete for default dispatch, fallback control, route-boundary checks, and
  bitwise kernel tests. Actual checkpoint trace, source/repack token identity,
  and controlled default-speed qualification remain in T14.
- After the correction, reran `cargo test -p kaplumba-kernels --lib
  linear::exact_k4_w2_route_tests -- --nocapture` (1/1), both default and
  `KAPLUMBA_NO_K4_COLMAJOR_W2_EXACT=1` focused route/equality test invocations
  (2/2 each), `production_route_never_sends_four_bit_column_major_weights_to_row_major_kernel`
  (1/1), env flag tests (2/2), `cargo fmt --all -- --check`, and `git diff
  --check`; all passed. Existing compiler warnings are unrelated unused code
  and Objective-C cfg warnings.

