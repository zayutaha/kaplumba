# Implementation notes: 4 bpw decode at 15.8 tok/s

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

