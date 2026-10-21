# Tasks: exact 4 bpw decode at 15.8 tok/s

Scope confirmed 2026-10-20. The user authorized implementation through the
15.8 tok/s whole-model target after F0–F4 feasibility research. Overall
acceptance remains unproven. Follow `plan.md` dependencies and keep failed
mechanisms rejected unless a new design independently qualifies.

Scope amendment 2026-10-21: the user directed that the exact-order K4
column-major W2 route remain enabled by default to restore the current-best CLI
rate. Keep a `KAPLUMBA_NO_K4_COLMAJOR_W2_EXACT=1` fallback. This does not pass
the normal-memory or15.8 tok/s acceptance gates; QKV fusion and transform reuse
remain opt-in.

- [x] **F0 — Test whether the proposed work is worth implementing**
  - Files: isolated research sources/evidence under this spec and its notes;
    temporary executables outside the repository. No product integration.
  - Intent: verify the native-32 extraction identity and actual compiled raw
    output, test the K4 rounding-preserving finalizer against the actual ordinary
    chain, demonstrate mutations fail, then measure qualified candidates with
    rotating buffers and paired controls. Investigate launch grouping only after
    those gates. Revise the plan using measured value and residual target gap.
  - Verify: independent CPU ring/MCG checks, GPU raw/final bit equality on real
    projection shapes/tails/offsets, wrong-state and omitted-half mutations,
    repeated paired timings/A/A and appropriate real-model evidence if needed
    and justified. Archive exact source/commands/results; clean up GPU sessions
    and temporary binaries. Overall15.8 target stays open unless demonstrated.
  - Outcome: native-32 and fused-finalizer candidates rejected on output bits;
    launch grouping is exact on tested fixtures but has unresolved/noise-level
    timing. Sources and raw positive/mutation logs preserved. No product path
    changed. Commit: `652313e8`.

- [x] **F1 — Test exact partitioning of the existing eight partial sums**
  - Files: isolated research source/evidence and these documents only.
  - Intent: partition existing SIMD groups across2/4 threadgroups, preserve
    every group's K/FP order, store all8 partials and repeat the original ordered
    reduction. Test smaller barrier/scheduling domains as a new mechanism.
  - Verify: raw/final equality on real shapes, tails, offsets and real weights;
    actual partition/reduction mutations fail; time both kernels together on
    cold rotating buffers with paired/A/A controls. Record bounded8*N*4-byte
    scratch cost. Reject mismatched or unresolvable variants and continue new
    research under the user's instruction. Commit: `f90d371e`.
  - Outcome: all four partition counts preserve raw/final output on twelve
    synthetic matrix shapes. Corrupted partial and reordered reduction runs
    fail (64 and78 raw differences at K128/N128). Both-kernel timing is mostly
    slower; no benefit is resolved against A/A. No real-model integration or
    real-weight expansion was justified after the performance failure.

- [x] **F2 — Test reuse of already computed K4 transforms and utility geometry**
  - Files: isolated research source/evidence and specification documents only.
  - Intent: ordinary K4 projection calls use `pretransformed=false` when input
    vectors differ, despite precomputed QKV/Gate/Up buffers. Test binding the
    correct existing per-projection offset to avoid repeated transforms. Also
    test32/64/128/256-thread geometry on unchanged SIMD-only transform/finalize
    PSOs, with full output/canary checks.
  - Verify: actual compiled PSO output identity on edge/signed-zero/random and
    real-weight fixtures; wrong-offset/missing-write mutations fail; benchmark
    the complete ordinary/candidate sequences and A/A. Any useful result still
    requires full-model token/logit/performance proof before integration.
  - Outcome: complete-vector census confirms290 repeated transforms per step.
    Real sliding/full QKV and MLP stage bits match; four actual mutations fail.
    Two long screens show sliding-QKV reuse gains3.21%/2.58% (16 ABBA pairs
    each); MLP/full-QK gains are smaller. Geometry alone is not qualified.
    Reuse merits an isolated integration screen, not default promotion or a
    claim of15.8 tok/s. Commit: `a7285375`.

- [x] **F3 — Diagnose the remaining gap with native K4 counters**
  - Files: bounded capture/replay research sources, native text/JSON exports and
    this spec's evidence/notes; no product integration.
  - Intent: capture actual unchanged K4 FFN/narrow PSOs, establish compiler and
    native limiter evidence, and select further work from the measured budget.
  - Verify: exact PSO/shape/grid identities, bounded capture, output checksum,
    finite counter values/units and no concurrent GPU owner. Collect/replay
    serially through the canonical lock. Do not call capture timing a new
    application baseline or assume a counter diagnoses all model work.
  - Outcome: actual Gate/Down/KV K4 captures and native replay exports retained.
    Instruction limiters77–89%, integer/complex67–79%; captured read rates
    137–178GiB/s are diagnostic, not unprofiled application bandwidth. Sessions
    terminated; sources/default unchanged. Commit: `14006764`.

- [x] **F4 — Test exact K4 neighbor-word sharing**
  - Files: isolated Swift/Metal research source/evidence and these documents.
  - Intent: use the proven K4 mapping j1=lane/j0=(lane+31)%32 to load one own
    word per lane and exchange predecessors, retaining the original ulong
    extraction and FP/reduction expressions. Compare uniform fixed SIMD-up with
    explicit lane0 wrap, indexed SIMD, and local quad exchange with direct
    boundary loads, plus uniform rotate-up with built-in wrap. This is a
    different K4 mapping from the old K3 experiments.
  - Verify: integer loader basis checks, wrap/boundary mutations, compiled raw
    and finalized output bits, clone control, tails/offsets/real weights. Never
    invoke a shuffle only in a branch that excludes a required source lane.
    Time only qualified variants with cold rotating complete kernels, long
    ABBA/A/A. Reject/record compiled arithmetic or speed failures.
  - Outcome: all four loaders pass32768 GPU word-basis pairs each, twelve
    raw/final synthetic shapes and three real projection fixtures. Seven
    actual wrap/boundary/GEMV mutations fail. Fixed/quad sharing is slower;
    indexed/rotate is neutral on Gate and slower on Down. No qualified speed
    gain. Preserve F2 reuse as the tested recommendation. Commit: `57bb53c0`.

- [x] **F5 — Test direct 64-bit adjacent-word loads**
  - Files: isolated `research/ulong_pair_load.swift` and `research/` Metal
    source/evidence only unless the variant qualifies; implementation notes.
  - Intent: replace two 32-bit adjacent-word source loads with one aligned or
    verified device-supported 64-bit load and half rotation, retaining the
    exact ulong extraction, MCG decode, FP operation order and lane31 ring wrap.
  - Verify: every-lane/boundary word fixtures, raw and finalized equality on
    real K4 shapes/tails/offsets, wrong-half and wrong-wrap mutations fail,
    compiled load/register identity and paired cold full-kernel/A/A screen.
    Cancel if output differs or the compiler does not reduce the load path.
  - Outcome: all32,768 word-basis pairs passed, with exact raw/final bits on
    12 synthetic shapes and real Gate/Down/K projection fixtures. Swapping the
    32-bit halves failed at lane1. Three 16-pair rotating screens were slower:
    −3.21% Gate, −1.95% wide Gate, −3.18% Down; each beats the A/A spread in
    the wrong direction. Cancelled; no product change. Shader instruction and
    register identity not separately inspected. Commit: `c6926430`.

- [x] **F6 — Screen exact draft-and-verify feasibility**
  - Files: `research/` evidence and implementation notes only.
  - Intent: measure the installed five-layer drafter's fixed-prompt agreement
    with the target stream and estimate whether exact batched verification could
    reach15.8 without exceeding the24GiB combined residency budget.
  - Verify: draft model runs alone through `scripts/gpuq try`; preserve target
    stream IDs; measure contiguous acceptance windows and draft tok/s; inspect
    multi-token target verification feasibility and calculate combined peak.
    Do not load both models until the memory estimate qualifies.
  - Outcome: standalone drafter load rejects `DFlashDraftModel` config before
    GPU admission (`missing field text_config`); it is not an autoregressive
    Qwen3 model accepted by this engine. Its checkpoint is1.1GB on disk, which
    would raise the target's estimated24.61GB peak to at least25.7GB, already
    above the24GiB device budget. Rejected before loading two models or changing
    product code. Exact DFlash integration is a separate large-scope feature.
    Commit: `b43e1e0b`.

- [x] **F7 — Screen private GPU storage for K4 weights**
  - Files: isolated `research/private_storage.swift`, evidence, and notes only.
  - Intent: test whether private Metal placement improves exact K4 weight reads
    over current shared, zero-copy pages. Preserve identical packed bytes and
    the exact K4 kernel.
  - Verify: actual Gate/Down/K outputs are bitwise equal, paired timings with
    A/A and buffer-size/copy-cost accounting; confirm Metal reports private
    storage and estimate the full-model replacement peak before integration.
    Reject if timing is within noise or memory cannot fit.
  - Outcome: shared/private output bits matched for all three real packed
    tensors; Metal reported storage modes shared=0/private=2. Private copy
    cost was0.70–1.20ms for each58MB FFN tensor and0.09ms for the11MB K tensor.
    The paired timings were unstable: Gate effectively flat, Down private about
    1% slower, K apparent sub-1% gain below A/A variation; Gate A/A spanned
    −41% to+41%. No evidence supports an end-to-end gain, and private storage
    would duplicate the full weight set during conversion. Rejected; no product
    change. Commit: `c5b499b0`.

- [x] **F8 — Screen packed exact MCG decode arithmetic**
  - Files: isolated `research/vector_decode.swift`, evidence, and notes only.
  - Intent: preserve the existing two-word K4 state window and every FP product/
    accumulator operation while batching eight independent MCG decodes into
    packed integer and half operations. No product integration in this task.
  - Verify: exact raw and finalized output bits on synthetic boundary/tail/
    offset fixtures and actual Gate/Down/K weights; a deliberate selected-state
    corruption fails the GPU comparator; paired whole-GEMV timings and A/A.
    Reject the mechanism if output differs or timing is not resolved beyond A/A.
  - Outcome: packed K4 helper exactly matched raw/final bits for synthetic
    128x128, 592x256, 5376x4096, 5376x21504, 21504x5376 (256-byte offset) and
    actual Gate/Down/K tensors. The selected-state mutation failed at
    592x256 (128 raw and4 final-half differences); the earlier128x128 shape
    did not enter the four-tile unrolled loop. Restored paired medians regressed:
    real Gate−1.11%, Down−1.51%, K−9.28%; large synthetic Gate/K about−10.4%.
    Rejected; no product change. Commit: `b2ca0005`.

- [x] **F9 — Screen exact MCG lookup table**
  - Files: isolated `research/decode_lut.swift`, evidence, and notes only.
  - Intent: trade K4 per-state integer decoding for reads from a complete 65,536
    entry binary16 table generated by the same Metal decoder; preserve the
    current 64-bit state extraction and floating-point accumulation order.
  - Verify: table coverage, exact raw/final bits on synthetic tails/offsets and
    real Gate/Down/K tensors, deliberate corrupted-entry failure, paired timings
    and A/A. Reject if table reads regress or do not resolve beyond A/A.
  - Outcome: generated and checked all65,536 finite table entries (128KiB);
    raw/final output bits matched on five synthetic shapes and real Gate/Down/K.
    Corrupting the first selected entry (state10570) failed the actual output
    comparator (1 raw/128 final-half differences). Table lookup regressed
    real Gate−80.59%, Down−80.13%, K−81.30%; timings are decisively slower.
    Rejected; no product change. Commit: `b5cde05a` (ledger `648eb36a`).

- [x] **F10 — Screen exact K4 QKV dispatch fusion**
  - Files: isolated `research/fused_qkv.swift`, evidence, and notes only.
  - Intent: fuse three K4 Q/K/V projection tiles into one dispatch while each
    threadgroup selects its projection and executes the unchanged exact kernel
    body against separate weight, input, and output buffers.
  - Verify: raw/final output bits match three serial exact dispatches on
    synthetic and real layer0 Q/K/V weights; corrupt projection selection and
    observe output failure; paired/A/A timing of the complete dispatch sequence.
    Reject if output differs or fusion does not beat serial beyond A/A.
  - Outcome: fused dispatch exactly matched raw/final outputs for synthetic Q
    256/K,V128 and actual layer0 Q8192/K,V4096; redirecting V to K failed with
    128 raw/128 half differences. Three initial paired medians were positive
    (+2.18,+4.00,+4.19%). Two32-pair runs measured+5.59% and+6.45% paired median
    (serial0.3274ms, fused0.2955ms); serial/fused A/A medians−0.36/+0.03%, but
    pair and A/A ranges retain clock/scheduling outliers. Worth an isolated
    product prototype and full-model coherence screen; not a qualified model
    speed claim. Commit: `98079b8a` (ledger update pending).

- [x] **F11a — Port the exact fused K4 QKV kernel API**
  - Files: `crates/kernels/src/linear_repacked.metal`, `crates/kernels/src/linear.rs`,
    focused kernel tests.
  - Intent: expose the F10 one-dispatch kernel while preserving separate
    weights, byte offsets, transformed-input rows, raw/final outputs and
    existing exact K4 reduction order. Do not change model routing yet.
  - Verify: Metal compile, synthetic and actual layer0 raw/final bit equality
    against three serial exact dispatches; malformed dimensions/offsets fail;
    a projection-route sabotage fails the test.
  - Outcome: synthetic Q256/K,V128 raw FP32 and finalized FP16 output bits
    match three serial exact K4 dispatches. Redirecting V weights through K
    fails at projection2 output0. Input-row and packed-offset boundary checks
    pass. Commit: `dec5a4b7` (ledger update pending).
- [x] **F11b — Add the guarded opt-in model route**
  - Files: `crates/engine/src/model.rs`, focused engine tests, spec notes.
  - Intent: route eligible decode layers through F11a only with
    `KAPLUMBA_K4_FUSED_QKV_EXPERIMENT=1`; retain existing default/fallback.
    Require V and exact K4 eligibility for all projections and valid shared or
    multi-transform rows. Preserve per-projection packed and transform offsets.
  - Verify: unit-test opt-in, V presence, exact rates/layouts, dimensions,
    precomputed-norm exclusion and prepared-row prerequisites; compile the model
    call site. Full route reachability is F11c.
  - Outcome: implemented with the old route as the default/fallback; the pure
    guard tests all eligibility and fallback conditions. Full route reachability
    is deferred to F11c. Commit: `0d0779ef` (ledger update pending).
- [ ] **F11c — Prove full-model fused-route coherence and speed**
  - Files: focused engine integration test, evidence, implementation notes.
  - Intent: prove the opt-in is reached on actual source/repack weights and
    measure its model-level effect without forced loading.
  - Verify: all 200 source/repack greedy IDs match; at least three interleaved
    screens with A/A; only proceed to final qualification with normal memory
    admission and zero swap growth.
  - Status: fused route reachability and forced 14-token/9-decode-step
    source/repack coherence pass with exact per-stage/logit equality. Three
    forced 31/200 pairs screen at +7.98% median (−0.96…+10.81% paired range),
    but are invalid for speed acceptance (`safe_context=0`, no A/A control).
    Normal-memory performance qualification remains pending. Evidence commit:
    `c99b5d88`.
- [x] **F12a — Fuse the exact QKV FP16 finalizers**
  - Files: `crates/kernels/src/linear.rs`,
    `crates/kernels/tests/fused_k4_qkv_exact.rs`, evidence and notes.
  - Intent: replace the three per-projection finalizer dispatches after F11a's
    fused K4 GEMV with the existing `linear_finalize_simd3` one-dispatch path.
    Preserve each raw/sign/output buffer and block count.
  - Verify: the existing focused test retains exact raw FP32 and final FP16
    equality against three serial K4 calls; deliberately misroute one finalizer
    and observe a diagnostic mismatch; count the dispatch sequence as2 versus6.
  - Outcome: exact raw/final bits pass; encoder reports2 candidate dispatches
    versus6 serial. Misrouting K finalization through V signs fails the FP16
    comparator at projection1. Model impact is still to be measured.
    Commit: `23ba5cc9` (ledger update pending).
- [x] **F12b — Isolate one versus three QKV finalizers**
  - Files: prior/current release binaries, benchmark evidence, implementation
    notes.
  - Intent: determine whether `linear_finalize_simd3` helps the fused QKV path
    after controlling the run-to-run spread.
  - Verify: interleave old F11 and new F12a candidate binaries on fixed
    31/200-token runs, include A/A, compare response text, and retain raw logs.
    Do not accept forced measurements as production speed.
  - Outcome: a clean alternating F11-old/F12a-new screen measured old
    7.699/7.367/7.311 and new8.433/8.610/8.473 tok/s; paired gains
    +9.5/+16.9/+15.9%, median+15.9%. All six 200-token response texts match.
    Earlier non-interleaved runs are retained but excluded. The runs were
    forced (`safe_context=0`), so this is diagnostic only and cannot qualify
    15.8 tok/s. Evidence commit: `e33e2f1c` (ledger update pending).

For each future step: implement only that step, run its focused checks and
required regressions, demonstrate a mutation failure before claiming coverage,
restore the mutation, update this checklist/notes immediately, and commit.
Record immutable implementation hashes in the ledger. A failed experiment is
recorded as rejected/cancelled with evidence; it does not close the speed gate.

- [ ] **T1 — Retain reproducible baseline evidence**
  - Files: `scripts/abbench`, existing metric exposure in
    `crates/engine/src/generate.rs` only if needed, and spec evidence.
  - Intent: freeze prompt/token counts, source/fallback/exact-candidate arms,
    build/environment identities, exact byte census, raw logs, cross-arm token
    IDs, medians/ranges/MAD, A/A and memory validity. Keep old CLI usage working.
  - Verify: parser fixtures for absent/duplicate/nonfinite metrics, no IDs,
    within-arm stability with cross-arm mismatch, early EOS, wrong token counts,
    failed load, exit 75, inherited flags, incomplete pinning and swap growth;
    mutate one acceptance field and observe rejection. Reproduce at least three
    serial/interleaved baseline rounds. Commit: pending.

- [ ] **T2 — Complete K4 numeric fixtures and correct coverage accounting**
  - Files: `crates/engine/tests/rate4_colmajor_bit_exact.rs`, existing CPU EXL3
    reference utilities, spec evidence/parent notes.
  - Intent: cover real sliding/full Q/K/V/O, Gate/Up, Down, K8 head, K tails,
    aligned/subview offsets, wrap and complete output writes. Existing direct
    K4 row/column raw comparison covers three shapes, not all real projections.
  - Verify: independent integer ring fixtures and raw-FP32/final-FP16 assertions;
    selected-kernel decode/store corruption fails with shape/index/bit details;
    restore and pass. Avoid using tolerance-only microbench output as raw
    equality evidence. Commit: pending.

- [ ] **T3 — Make production routing and fallbacks observable and sensitive**
  - Files: `crates/kernels/src/linear.rs`, `crates/engine/tests/` focused route
    fixtures, `real_4bpw_coherence.rs` where needed.
  - Intent: prove the actual K4 PSO runs for the descriptor under test; retain
    K3/K8 and unsupported-layout/codebook/offset fallbacks and exact extents.
  - Verify: deliberately wrong production selection fails an output test;
    direct candidate corruption fails through production dispatch; wrong-rate,
    codebook, query count, offsets and short extents reject/fall back correctly.
    Route-name assertions alone cannot complete this task. Commit: pending.

- [ ] **T4 — Capture K4 limiters and publish the feasibility budget**
  - Files: this spec's evidence/notes; a bounded Rust projection harness or
    existing tests only if required after implementation is authorized.
  - Intent: capture actual K4 FFN/narrow projections and K8 head PSOs, measure
    cold streaming control, count real dispatches/buffers, and reconcile the
    63.2911 ms target with fresh observations. Classify 250 GB/s honestly.
  - Verify: PSO/shape/offset/stride identity, nonempty finite counters and units,
    full timing spans, checksum sensitivity, warmup exclusion, no overlapping GPU
    owner or whole-model trace copy. Instrumented timing stays diagnostic.
    Record whether further kernel work has a plausible measured budget.
    Commit: pending.

- [x] **T4a — Expose validated transformed-input offsets**
  - Files: `crates/kernels/src/linear.rs`, focused buffer/route tests, callers
    only as needed for default offset0 behavior.
  - Intent: make an already prepared K4 input row bindable without changing its
    arithmetic. Check alignment, overflow/extent and route support before GPU
    encoding; preserve existing offset0 behavior.
  - Verify: offset0/nonzero raw identity, undersized/misaligned/overflowing rows,
    unsupported descriptors and pretransformed=false; corrupt selected offset
    and observe actual output failure. Commit: pending.
  - Outcome: added a checked offset GEMV entry point while preserving the
    offset-zero API; nonzero offsets require aligned/bounded K4 MCG column-major
    weights and the exact opt-in PSO. Transform writes and GEMV reads use that
    row; all existing callers keep offset zero. Four validation unit tests pass.
    A 128x128 actual Metal test proves transform-to-offset then exact GEMV is
    bitwise equal to a row-at-zero control. Forcing the GEMV binding to zero
    fails that test with a full-output mismatch. Commit: `6bcdb7e4`.

- [x] **T4b — Wire guarded K4 QKV and MLP transform reuse**
  - Files: `crates/engine/src/model.rs`, focused production-route and real-model
    coherence tests, specification evidence.
  - Intent: bind the proven per-projection rows and skip repeated transforms
    after their preparation. Keep finalizers/GELU/normalizations unchanged and
    leave the path opt-in. Verify shared/different vectors, missing-V/full/SWA,
    scratch lifetime, source/repack route and stage/logit/token identity, plus a
    wrong K-row mutation. All source/repack/candidate/fallback diagnostic runs
    required force-load; no default promotion. Commit: `d63dd726`.
  - Outcome: 16 teacher-forced source/repack steps pass with no violations or
    differing layer/stage/logit values; 410 repacked projections use the exact
    K4 route. Captured candidate and fallback JSON compare bit-for-bit. A real
    K-to-Q-row mutation changes the 200-token stream at token104. These prove
    correctness under forced diagnostics, not normal memory admission. Commit:
    `d63dd726`.

- [ ] **T4c — Qualify transform reuse memory and end-to-end performance**
  - Files: this spec's evidence and notes; no product edits unless the route
    passes its acceptance gates.
  - Intent: establish normally admitted memory and whether reuse produces a
    repeatable unprofiled application gain; keep the route disabled by default
    unless all gates pass.
  - Verify: normal admission, pinned weights, no swap growth, A/A and at least
    ten interleaved source/current/reuse 31/200 runs with exact IDs. Geometry32
    first; test64 only if separately justified. Current forced screen is
    diagnostic only: baseline median13.361, reuse13.409 tok/s (+0.36%). Commit:
    pending.

- [ ] **T5 — Implement an isolated native-32 K4 extractor candidate**
  - Gate: F0 rejected the tested spelling; do not repeat it unchanged. Recover
    the required compiled FP contract or propose a new qualified mechanism first.
  - Files: `crates/kernels/src/linear_repacked.metal`, focused K4 tests.
  - Intent: replace only integer window extraction using `plan.md`'s K4
    identity; retain two loads and the existing FP/K/reduction contract.
    Keep candidate separate and disabled.
  - Verify: all ring basis bits/lane/state positions and independent MCG half
    arithmetic; actual GPU raw/final equality on real shapes, tails, signed
    zeros, rounding-sensitive and real checkpoint activation fixtures. Wrong
    word/shift/MCG multiplication mutations must fail, then restored checks pass.
    Record actual PSO instruction/register observations. Commit: pending.

- [ ] **T6 — Route and measure the native-32 candidate**
  - Files: `crates/kernels/src/linear.rs`, `real_4bpw_coherence.rs` if required,
    spec evidence/notes.
  - Intent: expose an explicit candidate control with safe fallback and measure
    whether native-32 changes cold projection and full-model time.
  - Verify: production mutation/route identity, source/repack teacher-forced raw
    logits, 200-token equality, three-pair screen followed by ten paired runs if
    it qualifies. Reject inexact or noise-level changes; preserve negative data.
    Commit: pending.

- [ ] **T7 — Qualify K4 Gate/Up launch grouping**
  - Files: `crates/kernels/src/linear_repacked.metal`, `linear.rs`,
    `crates/engine/src/model.rs`, focused K4 fusion tests.
  - Intent: group independent exact Gate/Up GEMVs with distinct input scales and
    outputs, preserving the verified per-projection FP/reduction order; disabled
    outside an explicit K4 candidate route.
  - Verify: raw equality for shared/different complete input vectors, separate
    buffers/subviews, tails and offsets; wrong tensor, wrong up-input offset and
    candidate output mutation fail. Check actual route and real-model logits
    before performance screens; record register/occupancy and combined latency.
    Commit: pending.

- [ ] **T8 — Qualify the K4 rounding-preserving finalizer**
  - Gate: F0 rejected the cast-only proposal on half-boundary fixtures; a
    corrected compiled-arithmetic design is required before integration.
  - Files: `crates/kernels/src/linear.metal`, `linear.rs`,
    `crates/engine/src/model.rs`, focused K4 fusion tests.
  - Intent: combine Gate/Up finalization, GELU and down-input transform while
    explicitly preserving FP16 Gate, Up, activation and transformed-input values.
    Reuse existing bounded buffers and retain ordinary fallback.
  - Verify: stage-by-stage bit equality against the complete ordinary K4 chain,
    adversarial FP16 boundary values and independent sign/scale vectors; removing
    each required conversion is a separate failing mutation. Run real-checkpoint
    teacher-forced comparisons, token identity and paired performance screen.
    Commit: pending.

- [ ] **T9 — Investigate K4 QKV/QK grouping if the residual budget warrants it**
  - Files: `linear_repacked.metal`, `linear.rs`, `crates/engine/src/model.rs`,
    focused QKV tests and spec evidence.
  - Intent: reduce independent projection launches while retaining K4 arithmetic,
    separate transformed inputs and full-attention tied K/V behavior.
  - Verify: raw/final equality, independent vector magnitudes, missing-V/tied-V,
    full/sliding shapes, offset/tensor mutations, production route, teacher-forced
    logits, exact tokens and interleaved end-to-end screen. Document cancellation
    if the measured benefit cannot clear A/A noise. Commit: pending.

- [ ] **T10 — Address only measured residual utility/submission costs**
  - Files: `crates/engine/src/model.rs`, `crates/kernels/src/{encoder.rs,linear.rs,linear.metal}`
    only for a measured candidate, focused tests, spec notes.
  - Intent: select one proven remaining bottleneck at a time; do not re-enable
    K3 O fusion, change reduction order, or assume larger command buffers win.
  - Verify: measured upper bound, exact half boundaries and scratch lifetime,
    mutation-sensitive output/ordering test, EOS/reset/error-path regressions,
    A/A and paired application benefit. Amend scope/task breakdown before any
    larger subsystem change. Record cancellation when no candidate qualifies.
    Commit: pending.

- [ ] **T11 — Qualify combined quality and memory behavior**
  - Files: existing `crates/engine/tests/` coherence, sampling, reset/memory
    suites; spec evidence.
  - Intent: establish the combined candidate's exact source equivalence across
    the parent corpus, greedy and shipped fixed-seed sampling, reset and 16k.
  - Verify: independent raw/final tests plus actual-route corruption failure,
    every captured per-layer/raw/softcap bit, 200-token streams, RNG/stopping,
    no NaN/Inf, 3 bpw control, full pinning, pressure/headroom, zero swap growth
    and bounded fixed scratch. Commit: pending.

- [ ] **T12 — Measure the complete candidate against the 15.8 gate**
  - Files: spec raw evidence and notes; existing benchmark harness.
  - Intent: run at least ten valid interleaved source/current-best/candidate
    rounds and an A/A control with unprofiled release binaries.
  - Verify: median >=15.8, ranges/MAD/paired uncertainty, identical complete IDs,
    exact completed-forward counts, normal admission and valid per-run memory
    telemetry; publish observed/unavailable 250 GB/s diagnostic separately.
    If unmet, keep acceptance and parent T15 open. Commit: pending.

- [x] **T13 — Make the exact K4 route default and retain a fallback**
  - Files: `crates/kernels/src/linear.rs`, `crates/engine/src/model.rs`,
    `crates/engine/tests/rate4_colmajor_bit_exact.rs`, implementation notes.
  - Intent: select exact-order K4 column-major W2 by default, with
    `KAPLUMBA_NO_K4_COLMAJOR_W2_EXACT=1` as the explicit old-fallback control.
    Keep K3/K8/unsupported dispatch and memory admission unchanged; keep QKV
    fusion and transform reuse opt-in.
  - Verify: `exact_k4_w2_route_tests` 1/1; default and explicit-fallback route
    identity plus bitwise GPU equality 2/2 in each mode; production routing
    boundaries 1/1; env flag tests 2/2; formatting and diff checks pass. The
    deliberate selector mutation failed with the wrong EXL3 fallback route, as
    recorded in implementation notes. Full-model token identity and traced CLI
    speed remain T14 acceptance items.
  - Commit: `62e336cf`.

- [ ] **T14 — Prove the final default and close only satisfied requirements**
  - Files: spec evidence and all four handover documents; parent spec links/status.
  - Intent: record final default-binary performance, exactness, memory and
    TTFT/prefill/load/reset/short-and-16k/3-bpw regressions.
  - Verify: ten final interleaved source/default and best/default comparisons
    with the final executable identity, >=15.8 median, prior quality/memory gates,
    relevant formatting/check/clippy/tests for touched crates and a mutation-log
    audit. Update parent R13/T15/T16 only for actually demonstrated criteria;
    leave unresolved memory/quality/performance tasks open. Commit: pending.

## Specification ledger

- 2026-10-20: user confirmed the proposed scope; project/reference/evidence audit
  performed; this four-document spec drafted. No implementation, new tests,
  probes, or model runs during drafting. Documentation commit: recorded in git
  history; no implementation task is marked done.
