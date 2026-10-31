# Tasks: 4 bpw long-context decode stability and TTFT

Complete one task at a time. Update this checklist and
`implementation_notes.md` before committing each completed task.

- [x] **T0 — Confirm scope and define acceptance**
  - Files: `spec.md`, `plan.md`, `tasks.md`, `implementation_notes.md`.
  - Intent: define verified 4 bpw target, short-turn TTFT bound, 16k/32k decode
    stability, exactness, and memory gates before implementation.
  - Result: user confirmed the 16k/32k comparison contexts. Specification commit:
    `2e57dd56`; this checklist records the completed step.

- [x] **T1a — Audit current TTFT/decode code paths and repair the probe**
  - Files: `chat.rs`, `probe_chat_ttft.rs`, implementation notes.
  - Intent: verify resident-prefix reuse and first-token ordering; repair the
    stale source assertion that expected an older sampler condition.
  - Verify: the focused TTFT probe passes after the assertion is updated, then
    deliberately remove the actual first-token callback and confirm failure.
  - Result: the original TTFT probe failed at its sampler-string assertion
    because production now checks both greedy mode and neutral advanced
    sampling. Updated the assertion to match the current condition. All 3 probe
    tests pass. Replacing the actual first-token `on_text(&chunk)` callback with
    a no-op made `test_token_1_streamed_before_decode_loop` fail with its
    intended diagnostic; restored production call and reran 3/3.
  - Commit: `7719c97c`.
- [ ] **T1b — Freeze runtime baseline when safe admission permits**
  - Files: benchmark fixtures/harness if needed; this spec's evidence and notes.
  - Intent: measure 31/200, 16k and 32k paths and capture OS memory telemetry.
  - Verify: unprofiled baseline plus route, TTFT, physical-footprint, and swap
    data. No forced run counts as acceptance.
  - Current gate: latest gpuq status reports 1.1 GiB top-unused and 2,173 MiB
    system swap; do not
    model-load until safe headroom returns. T2 static/measurement work proceeds.
- [x] **T1c — Check the 32k decode roofline against confirmed targets**
  - Files: `evidence/roofline.md`, implementation notes, this checklist.
  - Intent: calculate the best possible exact K/V read cost from the verified
    model geometry and Apple’s rated bandwidth before spending time on kernel
    candidates.
  - Verify: byte counts cross-check model census and full-attention config;
    derive the upper rate bound and compare it with R3/R4.
  - Result: the 15.8 tok/s short target and a ≤2% 32k drop cannot both hold
    under the 273 GB/s roofline; evidence and assumptions are documented.
    Commit: `e8852711`.
- [x] **T1d — Exercise 32k full-attention dispatch in the GPU differential probe**
  - Files: `crates/engine/tests/attention_decode_flash_matches_split.rs`, notes.
  - Intent: cover the production 32k full-attention shape and detect accidental
    fallback to the scalar path in the flash comparison.
  - Verify: run through `scripts/gpuq try`, require finite outputs, ≤5e-3
    fp16 difference, and nonzero path difference; temporarily bypass flash and
    confirm the test fails.
  - Result: 32,768 keys / 13 splits passes; maximum observed fp16 difference
    is 0.000488. Bypassing the flash dispatch fails with `flash path appears to
    have been bypassed`; restored route passes. Commit: `33833ba0`.
- [x] **T2a — Measure TTFT through first visible output**
  - Files: `crates/engine/src/chat.rs`, `crates/engine/tests/probe_chat_ttft.rs`.
  - Intent: start timing at turn entry, include cache restoration, and record
    after the callback that flushes the first non-empty text chunk.
  - Verify: chat unit tests and TTFT probe pass; delaying output is detected by
    the callback-duration assertion; moving timestamp before callback makes it
    fail. No model/GPU allocation is needed.
  - Commit: `dc4c6be5`.
- [x] **T2c — Add opt-in TTFT phase breakdown**
  - Files: `crates/engine/src/chat.rs`, focused timing tests, implementation
    notes.
  - Intent: under `KAPLUMBA_CHAT_TTFT_PROFILE=1`, report restore, render/setup,
    prefill, first-token selection, detokenization, time from selection to
    visible chunk, flush, and total TTFT. Keep diagnostics off by default.
  - Verify: no-model helper tests and source/ordering checks; show disabling the
    profile removes only diagnostics, then measure its overhead in A/A runs.
    Full-model overhead check waits for safe admission.
  - Result: added opt-in `KAPLUMBA_CHAT_TTFT_PROFILE=1` phase timing to the
    engine turn path and tests for the callback timing and profile output gate.
    Commit: `13f8ff88`.
- [x] **T2d — Separate first-token selection and detokenization timing**
  - Files: `crates/engine/src/chat.rs`, `probe_chat_ttft.rs`, task notes.
  - Intent: ensure profile labels isolate the sampler call and include each
    detokenizer step through the first non-empty text chunk.
  - Verify: no-model timing tests, source gate for the detokenization phase, and
    fail-first sabotage of the phase counter. Full-model overhead A/A waits for
    safe admission.
  - Result: first-token timing now brackets only argmax/sampling; detokenizer
    push/finish time is accumulated until the first visible chunk. Focused tests,
    probes, and full engine library suite pass. Commit: `c6c0a74c`.
- [ ] **T2b — Measure warm short-turn TTFT**
  - Files: machine-readable evidence and implementation notes.
  - Intent: check whether 15–30 token turns with resident model/KV meet the
    300 ms median / 350 ms maximum target.
  - Verify: 10 repeated turns with first-visible-byte timing and phase data,
    plus exact token/logit equality and OS memory telemetry.
  - Gate: full-model measurement waits for safe admission headroom.
  - Diagnostic only: ten force-loaded turns measured median 1428.5 ms and
    maximum 1461 ms at 24–26 rendered rows. Existing profile attributes
    1396.736 ms to projections at 27 rows. Raw logs are under `evidence/`.
    This does not close normal-admission, exactness, or timing-overhead gates.
- [ ] **T3 — Remove the measured long-context decode bottleneck**
  - Files: only the cache/attention/encoder modules identified by T1 profiling.
  - Intent: keep 16k/32k decode at the short-context rate without quantization
    or output changes.
  - Verify: actual selected production route, independent exact-output checks,
    boundary and wrap/growth cases, and sabotage failure.
- [ ] **T4 — Establish clean long-context A/B results**
  - Files: machine-readable evidence and implementation notes.
  - Intent: compare short, 16k, and 32k under normal admission with interleaved
    A/A controls and OS physical-memory/swap telemetry.
  - Verify: at least 10 samples per context, token identity, range/MAD, footprint,
    swap and pressure records. Do not count force-loaded runs as acceptance.
- [x] **T5r — Research prior K3 fix and draft exact K4 prefill design**
  - Files: this spec's four documents, `evidence/prefill-feasibility.md`, and
    existing forced-diagnostic logs.
  - Intent: honor the user's specification-only instruction; study the actual
    K3 result and negative experiments, derive K4 extraction and a bounded
    small-query candidate family, and retain the absolute <300 ms target.
  - Review: checkpoint shape/count census; source-to-production dispatch trace;
    524,816 read-only integer extraction comparisons; independent latency/FLOP
    arithmetic and current Apple/reference documentation. No new model run,
    product code, kernel, probe, test, or default change in this task.
  - Result: K3 MRHS reached 313–592 ms; current K4 falls back to the 128-row
    GEMM. Smaller tiles plus specialization are a plausible experiment, not a
    demonstrated <300 ms result. Larger rendered batches remain an explicit
    feasibility risk. Specification/research commit: `758a2c97`.

**T5 implementation is authorized.** Conditional research arms may be retired
with measured reasons in their task entry; the absolute TTFT and exactness gates
may not be waived. T5a tokenizer-only tests passed: 4/4 existing chat-render
tests using the installed checkpoint tokenizer; no model was loaded. The
candidate fixture evidence is being frozen in T5a.

- [x] **T5a — Freeze content-token and complete-rendered fixtures**
  - Files: `crates/engine/tests/k4_small_prefill_exact.rs`, this checklist,
    implementation notes, and authorization/status text in `spec.md`/`plan.md`.
  - Intent: use the installed tokenizer/production renderer to freeze 15/20/
    25/30 content-token prompts, exact first/next-turn IDs and actual row counts;
    include both sides of 32 and identical starting histories for A/B.
  - Verify: installed 4 bpw tokenizer gives 15/20/25/30 content IDs; frozen
    first-turn rows are 28/33/38/43, next-turn deltas 29/34/39/44, and
    system-template rows 36/41/46/51. Blake3 digests cover every ordered
    rendered ID. The 32k exact-fit/one-over cases pass for every next-turn
    delta. Deliberately changing the expected first digest failed at the
    rendered-token assertion; restoring it passed. Existing `chat_render`
    tests pass 4/4. Tokenizer-only; no model/GPU load.
  - Result: frozen fixture probe and implementation authorization status.
    Implementation commit: `96e4f1f7`.
- [x] **T5b — Qualify isolated K4 extraction with baseline geometry**
  - Files: `crates/kernels/src/linear.metal`, `crates/kernels/src/linear.rs`,
    `crates/kernels/tests/tile_mma_variants.rs`, plan and notes.
  - Intent: add off-by-default 128x64 K4/MCG two-word extraction control and
    explicit actual-variant reporting through production `encode_gemm`. The
    new decode is gated within the existing MMA kernel to avoid duplicating its
    long, exact accumulation body; small geometries remain later tasks.
  - Verify: independent legacy-window CPU reconstruction for 2,097,152 states
    and their MCG half results; raw FP32/final FP16 against baseline at query
    tails 1/7/31/33/127/129 and all eight manifest projection shapes; packed
    offset with prefix/suffix guards, lane-zero ring wrap, and ineligible
    fallbacks. Corrupt lane-zero wrap and force dispatch fallback; both tests
    must fail, then restore and rerun. K3/K8 paths retain their selection.
    Metal compilation errors fail the test rather than skip it.
  - Result: all exactness, fallback, default-off and opt-in environment tests
    pass. The two deliberate mutations failed as expected. No model was loaded;
    no speed claim is made. Implementation commit: `cb270201`.
- [x] **T5c — Qualify 32x64/two-group tile**
  - Files: `linear_prefill_k4.metal`, `linear.rs`,
    `tile_mma_variants.rs`, plan and notes.
  - Intent: retain sixteen MMA chains per group, reduce padded rows to 32,
    carry query-tile metadata into the actual grid, and mask each tail row.
    Add only fixed 4 KiB activation staging (plus the unchanged 9 KiB weight
    staging), independent of prompt length.
  - Verify: Q=1/7/15/16/17/31/32/33/39/40/41/63/64/65 plus all eight manifest
    shapes at Q=33; production dispatch id; raw FP32 and finalized FP16 bits;
    packed offset and guards; ineligible fallback. Apple Shader Validation on
    the candidate's exact-sized input. Wrong query-tile stride, K-chunk
    progression, omitted live rows, output overrun, route fallback, and
    `query <= queries` input-mask mutations each failed before restoration.
  - Result: targeted Shader Validation and all focused MMA-variant tests pass;
    8 passed, 1 intentionally ignored. Shader Validation caught the existing
    baseline's unconditional A-fragment tail read; test comparison now gives
    the legacy baseline explicit zeroed padding while the candidate still uses
    an exact-sized input allocation. No model was loaded and no performance
    result is claimed. Implementation commit: `86ebc4e1`.
- [x] **T5d — Compare 32x64/four-group geometry**
  - Files: same kernel/wrapper/tests; paired shape evidence and notes.
  - Intent: isolate eight chains per group versus the T5c sixteen-chain shape;
    do not infer improvement from register count alone.
  - Verify: actual variant plus exact bits against the baseline on production
    shapes; offset one packed fragment, demonstrate failure, restore and retest.
    Defer interleaved timing to T5f.
  - Result: variant 7 uses a 32x64 tile over four SIMD groups in a 2x2
    query/output layout, eight FP32 accumulator chains per group, 4 KiB fixed
    A staging and 9 KiB fixed B staging. Exact raw FP32 and finalized FP16
    bits pass at Q=1/7/15/16/17/31/32/33/39/40/41/63/64/65 and all eight
    manifest projection shapes. Follow-up `8ff46901` distributes its 16 weight\n    fragments across all four groups, reducing packed extraction from 8 to 4\n    fragments per SIMD group; exactness was rerun after this change. The packed\n    N-fragment +1 mutation failed raw
    equality at Q=1; restored candidate passed. Apple Shader Validation and the
    full MMA variant suite pass (9 passed, 1 intentionally ignored). No model
    or timing benchmark was run; candidate remains forced-test-only pending
    T5f weighted A/B measurements. Implementation commit: `84c7ac71`.
- [x] **T5e — Compare 32x32/four-group geometry**
  - Files: same kernel/wrapper/tests; paired shape evidence and notes.
  - Intent: test twice the N-grid and 5120 B staging, especially N=2048/4096;
    keep K sum and decoder identical to T5c/T5d.
  - Verify: dispatch/grid, raw/final bits, tails and offsets; raw overrun and
    wrong-output-column mutations fail. Measure the possible chain-count loss
    in T5f. Result: raw/final bits and tight-input Shader Validation pass on
    query tails and all eight projection shapes. Raw overrun failed the row-1
    canary; swapping output halves failed raw bits at Q=1. Restored full suite:
    10 passed, 1 intentionally ignored. Commit: `a0a863a5`.
- [x] **T5f — Establish weighted, interleaved feasibility**
  - Files: temporary `crates/engine/examples/k4_prefill_probe.rs`, evidence,
    implementation notes.
  - Intent: measure all eight projection shapes with manifest multiplicities,
    complete chains, actual fixture sizes and bounded rotating weight regions.
  - Verify: at least 10 paired A/B samples and A/A controls, no timed pipeline
    creation, equal initial state, median/range/MAD and weighted sum. A useful
    candidate exceeds max(5%, A/A spread); approximately 260 ms projection time
    is a planning budget, not an acceptance claim. Record negative arms.
  - Result: 6,720 measurements cover 8 checkpoint projection shapes, 12 exact
    rendered query sizes and 10 interleaved reps. The four-position A/A spread
    is 0.28%. 32x64/4SG improves weighted projection time 32.9–61.8%, but still
    takes 498 ms at Q=28 and 844–871 ms at Q=33–51, so <300 ms fails. 2SG is
    slower than baseline at Q≥33; 32x32/4SG loses to 32x64/4SG. Results:
    `evidence/k4-prefill-results.md`. Probe removed. Commit: `1f912cea`.
- [x] **T5g1 — Measure one-word-per-lane K4 extraction if warranted**
  - Files: selected experimental kernel and exactness/shape probes, notes.
  - Intent: share the preceding ring word via SIMD shuffle with lane-zero wrap;
    compare with the identical geometry's two-word version.
  - Verify: state/staged/raw/final bits, varied tiles/offsets, wrap sabotage,
    paired speed and register/resource data. Retire the arm if it loses.
  - Result: exactness and lane-zero wrap sabotage passed in the temporary
    variant. Interleaved weighted measurements showed the shuffle arm 2–3%
    slower than the same 32x64/4SG two-word decoder; it was removed. Evidence:
    `evidence/k4-prefill-probe-with-shuffle.csv`. Recorded with T5f in
    commit `1f912cea`.
- [x] **T5g2 — Reduce only invalid tail-fragment work if warranted**
  - Files: selected experimental kernel and tail/shape probes, notes.
  - Intent: skip wholly invalid 8-row fragments without skipping valid K work
    or barriers. Consider a ≤16-row tile only if measurements justify it.
  - Verify: Q=7/8/9,15/16/17,31/32/33,39/40/41,47/48,63/64/65;
    tight input bounds, stale scratch poisoning and live-row/tail sabotages.
    Measure the extra weight-sweep cost rather than assuming padding savings.
  - Result: exact raw/final bits pass for Q=1,7,8,9,15,16,17,28,29,31,32,33,
    39,40,41,43,47,48,51,63,64,65 and all eight projection shapes at Q=33.
    Reversing the live-fragment predicate failed exactness at Q=9; restored
    test passed. Weighted A/B: +2.7–4.4% at Q=33–39, −4.2–10.9% on other
    fixture sizes; no size clears the 5% benefit gate. Kept forced-only as a
    diagnostic for tile composition. Results: `evidence/k4-tail-results.md`.
    Implementation/evidence commit: `a76d2f6d`.
- [x] **T5g3 — Measure one-pass 64-row K4 tile**
  - Files: K4 Metal kernel, Rust dispatch metadata, exactness tests, temporary
    projection probe, evidence and implementation notes.
  - Intent: avoid the second full weight sweep when rendered Q exceeds 32 by
    testing a 64x64 tile over eight SIMD groups; include T5g2 invalid-fragment
    pruning, retaining full-K accumulation order and bounded staging.
  - Verify: exact raw/final bits, Q=7/8/9, 15/16/17, 28/29, 31/32/33, 39/40/41,
    43/47/48/51/63/64/65, all eight projection shapes, packed offsets and
    fallbacks; sabotage a live row and prove failure. Run at least ten
    interleaved weighted A/B/A controls across all frozen rendered counts.
    Advance only if gain exceeds max(5%, A/A spread); no model load before the
    separate safe-memory gate.
  - Result: raw/final bits pass at the 22 query boundaries and all eight shapes
    at Q=33. Inverting the live-fragment predicate made the test fail at Q=9;
    restored test passed. Full tile variant suite: 12 passed, 1 ignored.
    Weighted gain peaks at 4.9% for Q=33, below the 5% gate; Q=38–51
    regresses up to 12.8%, and Q=28/29 regresses 34.6%. Retire the 64-row arm;
    32x64/4SG remains the fastest measured candidate. Full table and A/A data:
    `evidence/k4-wide-results.md`. Commit: `4884b693`.
- [x] **T5g4 — Test double-buffered K4 chunk pipeline**
  - Files: experimental K4 Metal kernel, Rust dispatch metadata, exactness
    tests, temporary weighted probe, evidence and implementation notes.
  - Intent: overlap next-chunk K4 decode and activation staging with current
    MMA using fixed ping-pong stages; preserve full-K order and raw/final bits.
  - Verify: boundary and eight-shape exactness, live-row/ping-pong index
    sabotage, actual variant dispatch, pipeline resource values, 10 interleaved
    weighted A/B/A samples at all frozen Q values. Candidate stage size is
    18,432 B; retire if resource/throughput data show the occupancy cliff.
    Advance only beyond max(5%, A/A spread). No model load or default change.
  - Result: exact raw/final bits passed at 22 Q boundaries, packed offset and
    all eight shapes at Q=33. Forcing the ping-pong index to stage 0 failed raw
    equality at Q=1; restored candidate passed. Full-chain weighted timing was
    29–51% slower than the 32x32 single-stage control and 46–103% slower than
    32x64/4SG; A/A median absolute deltas 0.84/1.10%. Its 18,432 B staging
    crosses the occupancy cliff. Retire and remove source. Full table:
    `evidence/k4-db-results.md`. Expanded fallback tests caught two diagnostic
    ids missing the K4-only gate; adding them made K3/MCG use the baseline.
    Full tile suite after fix: 12 passed, 1 ignored. Commit: `47464697`.
- [x] **T5g5 — Measure KCHUNK=32 on the best K4 tile**
  - Files: forced K4 Metal kernel, Rust dispatch metadata, exactness tests,
    temporary weighted probe, evidence and implementation notes.
  - Intent: isolate whether halving KCHUNK/staging helps the 32x64/4SG route;
    keep two-word K4 decoding and full K order unchanged.
  - Verify: boundary and eight-shape raw/final bit equality, actual variant and
    fallback identity, K-chunk transition sabotage, pipeline resources, 10
    interleaved weighted A/B/A samples at all frozen query counts. Advance only
    beyond max(5%, A/A spread). No model load/default change.
  - Result: exact raw/final bits passed at 22 Q boundaries, packed offset and
    all eight shapes at Q=33. Doubling the loop increment failed raw equality
    at Q=1; restored test passed. Weighted medians show 0–2.9% slower across
    all sizes, versus 0.73/1.01% A/A median absolute deltas. Retire and remove
    K32 code; full tile suite: 12 passed, 1 ignored. Results:
    `evidence/k4-k32-results.md`. Commit: `93d78e86`.
- [x] **T5g6 — Measure wider-N K4 tile for short rendered batches**
  - Files: K4 Metal candidate, Rust pipeline/dispatch metadata, exactness and
    fallback tests, temporary weighted probe, evidence and implementation
    notes.
  - Intent: test 32x128/8SG with KCHUNK=32 to halve N threadgroups and improve
    activation reuse while keeping fixed staging below 16 KiB.
  - Verify: raw FP32 and finalized FP16 bit equality at the T5 query boundaries,
    all eight shapes, packed offsets and fallback routes; sabotage the actual
    K-step/dispatch path and confirm failure; report selected-pipeline resource
    limits; interleaved weighted A/B/A across Q=28,29,33,51. Retire unless gain
    exceeds max(5%, A/A spread). No model load or default change.
  - Result: 32x128/8SG KCHUNK32 passed raw/final bits for the 22-query boundary
    set, packed offsets, and all eight shapes at Q=33. Halving its output-column
    base failed at Q=1; restored code passed. Its 10-rep weighted medians were
    4.27%, 6.17%, 3.76%, and 5.72% slower at Q=28,29,33,51; A/A spread was
    2.65%, 1.03%, 0.62%, and 0.45%. Retire and remove the candidate. Results:
    `evidence/k4-wide-n-results.md`. Commit: `c7f33c04`.
- [x] **T5g7 — Measure KCHUNK=128 on the best K4 tile**
  - Files: forced K4 Metal kernel, Rust pipeline/dispatch metadata, exactness and
    fallback tests, temporary weighted probe, evidence and implementation
    notes.
  - Intent: halve K-loop iterations/barriers on 32x64/4SG while preserving
    KCHUNK=64 as the baseline and keeping the candidate off by default.
  - Verify: report device threadgroup-memory limit and selected pipeline's
    static staging/maximum threads; raw/final bit equality at query boundaries,
    all eight shapes, packed offsets and fallback routes; sabotage the actual
    K-stage path and confirm failure; interleaved weighted A/B/A at Q=28,29,33,
    51. Retire on resource failure, any mismatch, or gain below max(5%, A/A
    spread). No model load or default change.
  - Result: M4 limit=32,768 B; pipeline static staging=26,624 B, max threads=1024,
    dispatch=128. Exact raw/final bits passed 22 query boundaries, packed offsets,
    and all eight shapes at Q=33. Half-K-loop sabotage failed at Q=1; restored
    passed. Weighted medians were 70.89%, 72.67%, 33.43%, and 47.79% slower for
    Q=28,29,33,51; A/A deltas 1.48%, 0.41%, 0.67%, 0.82%. Retire/remove.
    Results: `evidence/k4-k128-results.md`. Commit: `bdd5569e`.
- [x] **T5g8 — Measure direct 32-bit K4 state extraction**
  - Files: K4 Metal candidate, dispatch metadata, arithmetic and GPU exactness
    tests, temporary weighted probe, evidence and implementation notes.
  - Intent: remove 64-bit window assembly/shifts from K4 state extraction while
    preserving each exact 16-bit state, MCG conversion, and full K order.
  - Verify: generic-vs-32-bit CPU extraction over every lane/state and seeded
    word pairs; actual dispatch and raw/final GPU bit equality at query
    boundaries, offsets, tails and all eight shapes; fail-first extraction
    sabotage; 10-rep weighted interleaved A/B/A at Q=28,29,33,51. Retire unless
    gain exceeds max(5%, A/A spread). No model load or default change.
  - Result: CPU extraction matched 2,097,152 lane/state cases. GPU raw/final bits
    passed 22 query boundaries, offsets, and all eight shapes at Q=33. Changing
    the `shift > 16` gate to `shift > 20` failed at Q=1; restored passed.
    Weighted changes were −0.66%, −0.18%, +0.45%, +1.22%; A/A deltas were
    3.54%, 1.64%, 0.80%, 0.79%. Retire/remove. Results:
    `evidence/k4-direct32-results.md`. Commit: `870dd0d8`.
- [x] **T5g9 — Measure paired half2 K4 MCG conversion**
  - Files: K4 Metal candidate, dispatch metadata, CPU conversion tests, GPU
    exactness tests, temporary weighted probe, evidence and implementation
    notes.
  - Intent: process the two states already paired by the K4 loop with one
    elementwise half2 add, preserving scalar MCG conversion bits and K order.
  - Verify: scalar-vs-half2 FP16 equality for all 65,536 states and random
    pairs; actual dispatch, raw/final GPU bit equality at query boundaries,
    offsets, tails and all eight shapes; sabotage the paired lane/result mapping
    and confirm failure; 10-rep weighted A/B/A at Q=28,29,33,51. Retire unless
    gain exceeds max(5%, A/A spread). No model load or default change.
  - Result: candidate pipeline compiled; GPU raw/final equality passed 22 query
    boundaries, packed offsets, and all eight Q=33 shapes. Wrong paired-state
    shift failed raw equality at Q=1, restored passed. Weighted candidate
    changes were +0.81%, +0.47%, +1.31%, +0.49% at Q=28,29,33,51 against
    2.07%, 0.85%, 0.57%, 1.10% A/A deltas. Retired/removed; no candidate or
    default change remains. Results: `evidence/k4-half2-results.md`, raw rows:
    `evidence/k4-half2-probe.csv`. CPU exhaustive scalar-vs-half2 enumeration
    was not separately retained; the actual GPU path was checked bitwise on
    random packed states. No model was loaded. Evidence commit: `65e3dcfc`.
- [x] **T5g10 — Measure K4 32x128/8SG tile at KCHUNK64**
  - Files: K4 Metal candidate, dispatch metadata, exactness and fallback tests,
    temporary weighted probe, evidence and implementation notes.
  - Intent: measure the untested midpoint between the exact but slower
    32x128/8SG KCHUNK32 and KCHUNK128 candidates. Reuse KCHUNK64 and test whether
    halving output-column threadgroups improves projection throughput without
    exceeding the 32 KiB threadgroup-memory limit or spilling accumulators.
  - Verify: report pipeline static memory/thread limit; actual dispatch and raw
    FP32/final FP16 equality at query boundaries, offsets, tails, and all eight
    shapes; sabotage a high output fragment; 10-rep GPU-timestamped weighted
    A/B/A at Q=28,29,33,51. Retire unless gain exceeds max(5%, A/A spread).
    No model load or default change.
  - Result: pipeline resources were 21,504 B static / 32,768 B device limit,
    with 1,024 max threads (256 launched). GPU exactness passed 22 boundaries,
    offsets and all eight Q=33 shapes. `sgid >> 2` output-map sabotage failed at
    Q=1; restored passed. Weighted candidate changes were +3.85%, +3.85%,
    +1.85%, +2.73%; A/A deltas were 0.93%, 0.54%, 0.54%, 0.79%. Retired and
    removed. Results: `evidence/k4-32x128-k64-results.md`; no model loaded.
    Evidence commit: `9c41f5a8`.
- [x] **T5g11 — Cancelled KCHUNK48 experiment**
  - Files: `plan.md`, `tasks.md`, `implementation_notes.md`.
  - Intent: close the proposed KCHUNK48 follow-up after user direction to stop
    further KCHUNK/tile-shape splitting and try a different optimization class.
  - Verify: confirm no candidate code remains in the production kernel/dispatch
    or test files; no model or GPU benchmark was run for KCHUNK48.
  - Result: cancelled before implementation; no code/test/benchmark. Plan and
    mapping updated. Commit: `c9621d5a`.
- [x] **T5g12 — Retire K4 MRHS m32 after failed speed gate**
  - Files: K4 Metal kernel and wrapper, production-route probe/tests,
    `spec/4bpw-long-context-ttft` evidence and implementation notes.
  - Intent: evaluate one-output-column/32-query scalar-FMA accumulation with
    K4/MCG column-major weights, reusing each weight across a complete 32-row
    turn. Keep it forced-only; never modify default routing.
  - Verify: actual candidate selection through the production entry point;
    raw FP32 and finalized FP16 bit equality across Q tails, offsets and all
    eight projection shapes; sabotage row accumulation and observe failure;
    remove the implementation immediately if exactness fails. Only after
    exactness passes, run paired GPU A/B/A. No model load under the current
    memory gate.
  - Spec amendment: `25650e6a`.
  - Result: exact raw FP32/final FP16 equality passed at Q=1/7/31/32/33 on
    128x128 and Q=1/4 on 5376x2048, including 16-byte packed offsets. Adding
    1.0 to decoded weights made the fail-first test fail at Q=1; restoring it
    passed. Ten paired Q28 GPU-timestamped A/B/A samples on 5376x4096 gave
    median gain -35.0% versus 7.2% A/A spread. Candidate code was removed;
    no full-model run. Evidence: `evidence/k4-mrhs-results.md`. Commit:
    `31c24aa5`.
- [x] **T5g13 — Direct-A 64x64/8SG K4 tile feasibility**
  - Files: K4 Metal kernel, variant dispatch/pipeline registration, tile
    exactness/timing probe, spec evidence and implementation notes.
  - Intent: remove the one-use 8 KiB activation stage from T5g3's 64x64/8SG
    candidate by loading identical transformed activation fragments directly
    from the existing buffer. Keep forced-only.
  - Verify: raw/final exact bits at Q tails and all eight shapes; fail-first
    activation row-stride mutation; selected variant identity; ten GPU-stamped
    interleaved A/B/A samples at Q=33,34,39,43,51. Retire below max(5%, A/A
    spread). No model load/default change.
  - Spec amendment: `9d60e273`.
  - Result: exact raw FP32/final FP16 bit equality passed across Q tails and all
    eight K4 projection shapes at Q=33; changing the activation row stride
    failed at Q=7. Ten GPU-timestamped A/B/A pairs per Q, reusing fixed fixtures,
    measured checkpoint-weighted gains of 20.71%, 21.47%, 26.03%, 19.93%, and
    19.85% at Q=33/34/39/43/51. This first result reused fixed packed buffers
    and is superseded for speed qualification by T5g17's cache-distinct probe;
    exactness remains valid. No model run or default change.
    Evidence: `evidence/k4-direct-a-results.md`. Commit: `771a93ee`.
- [x] **T5g14 — Direct-A 32x64/4SG K4 short-batch feasibility (retired)**
  - Files: K4 Metal kernel, variant dispatch/pipeline registration, tile
    exactness/timing probe, spec evidence and implementation notes.
  - Intent: test removing the one-use 4 KiB activation stage from the current
    Q=28/29 route, forced-only.
  - Verify: raw/final exact bits across query tails and all eight shapes,
    fail-first row-stride mutation, selected route identity, and ten GPU-stamped
    A/B/A pairs each at Q=28 and 29. Retire below max(5%, A/A spread). No model
    load/default change.
  - Spec amendment: `da66e9d4`.
  - Result: exact raw/final bits passed across Q tails and all eight shapes;
    wrong row stride failed at Q=7. Two weighted ten-pair A/B/A runs gave Q28
    gains +5.67% then -0.66% (A/A spread 3.88%, then 7.07%), and Q29 gains
    +5.50% then +5.99% (A/A spread 4.47%, then 6.59%). Neither repeated result
    exceeded max(5%, A/A spread), so the candidate was removed. Evidence:
    `evidence/k4-direct32-a-results.md`. Commit: `6e25c8ad`.
- [x] **T5g15 — Check 64-row Direct-A at Q=28/29 (retired)**
  - Files: timing/exactness probe, spec evidence and implementation notes.
  - Intent: measure the existing T5g13 kernel against T5d on the short-batch
    sizes without changing either kernel or runtime defaults.
  - Verify: Q28/29 bit-identical outputs across all eight shapes, selected
    variant identity, and ten weighted GPU-stamped A/B/A pairs. Retire below
    max(5%, A/A spread); no model load/default change.
  - Spec amendment: `4e048405`.
  - Result: Q28/29 raw FP32 and final FP16 bits matched the 32x64/4SG route
    across all eight shapes and dispatch identity was correct. Ten weighted
    A/B/A samples showed -20.66% and -22.72% gains (slower), with A/A spreads
    12.33% and 6.03%. Candidate removed from short-batch consideration; existing
    Q33–51 qualification remains. Evidence: `evidence/k4-direct64-short.md`.
    Commit: `60a83e1c`; exactness/timing probe: `05c2a2ae`.
- [x] **T5g17 — Revalidate Direct-A with cache-distinct packed weights**
  - Files: weighted GPU probe, evidence, tasks and implementation notes.
  - Intent: remove cross-sample packed-weight cache reuse from T5g13/T5g15 timing.
  - Verify: new packed buffer per timed A/B/A sample, same shapes and weighting;
    Q28/29 64-vs-32 and Q33/34/39/43/51 64 Direct-A vs tail baseline. Preserve
    exactness and dispatch identity; require gain > max(5%, A/A spread). No
    model load/default change. Synthetic results do not close T5h.
  - Spec amendment: `1473a3e2`.
  - Result: each A/B/A arm used a newly generated packed buffer. The direct-A
    route regressed 17.24%/16.81% at Q28/29. At Q33/34/39/43/51 it improved
    15.50%/13.72%/17.84%/14.25%/17.82%; multiplicity-weighted shape A/A
    spreads were 4.11%/2.99%/4.01%/4.70%/5.27%. Short-route weighted A/A
    spreads were 1.70%/1.69%. The long-Q synthetic gate passes; no default
    change/model run and T5h remains open. Evidence:
    `evidence/k4-direct-a-cache-distinct.md`. Commit: `2b517781`.
- [x] **T5g18 — Recheck 32x64 Direct-A with cache-distinct weights (retired)**
  - Files: K4 Metal kernel, forced dispatch/pipeline, exactness and weighted
    cache-distinct probes, evidence and implementation notes.
  - Intent: resolve whether the one-use 4 KiB activation stage is worth removing
    on the actual Q=28/29 route.
  - Verify: all query tails/eight shapes, fail-first row-stride mutation,
    dispatch identity, and ten A/B/A samples per shape/Q with unique packed
    weights per arm. Retire and remove if gain does not exceed max(5%, weighted
    A/A spread). No model load/default change.
  - Spec amendment: `861c8951`.
  - Result: raw/final bits matched at Q=28/29 across all eight shapes; wrong
    activation row stride failed at Q=28 K=5376 N=2048. Cache-distinct weighted
    gains were 4.37%/4.77%, with weighted A/A spreads 1.95%/1.35%. Both miss
    the 5% floor, so the candidate code was removed. Full tile suite after
    removal: 14 passed, 4 ignored. Evidence: `evidence/k4-direct32-a-cold.md`.
    Commit: `83eac25a`.
- [x] **T5g19 — Cache-distinct 32x64 route vs K4 baseline**
  - Files: forced exactness/timing probes, evidence and implementation notes.
  - Intent: determine whether the best short-Q K4 tile's measured gain over
    128x64 survives distinct weight buffers per timed arm.
  - Verify: Q28/29 exact raw/final bits on all eight shapes, variant identity,
    and ten cache-distinct weighted A/B/A pairs at Q=28/29/33/34/39/43/51.
    Require gain > max(5%, weighted A/A spread). No model load/default change.
  - Spec amendment: `5f036f20`.
  - Result: Q28/29/33/34/39/43/51 gained 23.91–59.58%; every gain exceeded
    both 5% and weighted A/A spread (8.00–15.18%). Exact raw/final-bit and
    dispatch checks passed at Q28/29 across all eight shapes. This qualifies
    the route for full-model A/B only; no default or TTFT claim. The focused
    exactness test passed; full `kaplumba-kernels` suite passed (79 passed,
    5 ignored). Evidence: `evidence/k4-32x64-vs-128x64-cache-distinct.md`.
    Commit: `9a176f93`.
- [x] **T5g20 — Temporary production A/B selector**
  - Files: `crates/kernels/src/linear.rs`,
    `crates/kernels/tests/tile_mma_variants.rs`, this task and implementation
    notes.
  - Intent: route the already exact K4 32x64/4SG candidate through the actual
    production eligibility gate for T5h model diagnostics; default stays on
    baseline and K3/K8 are untouched.
  - Verify: subprocess selector test proves candidate dispatch; deliberate
    wrong-selector mutation fails; full kernel suite passes. Remove this
    temporary selector and test after T5h evidence collection.
  - Result: `KAPLUMBA_K4_32X64_4SG=1` selects the candidate on eligible K4
    shapes and falls back to the existing K3 route. A deliberate baseline
    return failed with expected variant 7/actual 5; restored selector passed.
    Full kernel suite: 79 passed, 5 ignored. Default remains unchanged.
    Commit: `39da6ebc`.
- [x] **T5g21 — Q36 one-tile 64x64 comparison**
  - Files: `crates/kernels/tests/tile_mma_variants.rs`, cache-distinct
    evidence, tasks and implementation notes.
  - Intent: determine whether 64x64/8SG Direct-A avoids the second query tile
    and improves rendered Q=36 over the 32x64/4SG route.
  - Verify: exact raw/final bits, actual dispatch identity, eight checkpoint
    shapes, ten unique-weight A/B/A pairs and gain > max(5%, weighted A/A
    spread). No model load/default change.
  - Result: exact raw/final bits and dispatch matched at Q36 on all eight
    shapes. Cache-distinct weighted gain was 23.98% with 6.14% weighted A/A
    spread (12.94% max shape spread); all shapes improved. Flipping one
    candidate raw bit made the exactness test fail at Q36 K=5376 N=2048;
    restored test passed. Full kernel suite passed (82 passed, 6 ignored).
    Evidence: `evidence/k4-direct-a64-vs-32x64-q36.md`. Commit: `47b313fa`.
- [x] **T5g22 — Q36 48x64/6SG Direct-A experiment**
  - Files: K4 Metal kernel, forced variant/pipeline registration, eight-shape
    exactness and cache-distinct weighted probe, evidence, tasks and notes.
  - Intent: test a forced-only 48x64/6SG Direct-A tile at rendered Q=36
    against the exact 64x64/8SG Direct-A route; default dispatch remains
    unchanged and no environment selector is added.
  - Verify: exact raw FP32/final FP16 bits and actual dispatch on all eight
    shapes; deliberate activation row-stride sabotage fails; at least ten
    cache-distinct interleaved A/B/A samples per shape with checkpoint
    weighting; if repeated ten-sample results straddle the 5% gate, expand to
    thirty samples per shape. Retain only if gain exceeds max(5%, weighted A/A
    spread).
    Run synthetic GPU tests only after `scripts/gpuq status` and through
    `scripts/gpuq try --`; do not load the model. Remove all candidate code
    and evidence if the usefulness gate fails.
  - Result: raw FP32/finalized FP16 bits and dispatch match on all eight
    shapes. Increasing candidate activation row stride by one failed the raw
    comparison; restored test passed. Q=49 and ineligible-layout requests
    select the baseline. Three 10-pair probes straddled the 5% floor, so the
    amended plan expanded to 30 cache-distinct pairs per shape. Two correctly
    targeted 30-pair runs measured 5.06% and 5.74% weighted gain, against
    1.59% and 1.89% weighted A/A spread; both pass the gate. Metal Shader
    Validation passed. The full kernels crate passed 82 tests,
    7 ignored; formatting and diff checks passed. No model was loaded. Candidate
    remains off by default and is not a full-model TTFT result. Evidence:
    `evidence/k4-direct-a48-vs-direct-a64-q36.md`. Commit: `37253097`.
- [x] **T5g23 — Hot-protocol short-query sweep**
  - Files: test-only weighted probe, machine-readable results, evidence,
    implementation notes, and this checklist.
  - Intent: measure the already exact K4 variants in the T5f hot protocol at
    actual short-turn row counts and tile boundaries. Do not add a dense FP16
    arm because its 4x weight traffic changes the memory regime. No model load,
    new kernel, default dispatch change, or full-chat TTFT claim.
  - Verify: Q=14/16/20/24/26/28/29/32/33/36/48/49/64 across all eight shapes;
    two rotating packed buffers per shape; ten interleaved A/B/A samples plus
    A/A controls; per-shape median/range/MAD, checkpoint-weighted totals,
    computed-row accounting, actual dispatch identity, exact raw/final bits,
    and a fail-first route mutation. Use `scripts/gpuq status` and
    `scripts/gpuq try --`.
  - Result: Q14–32 weighted gains were 58.93–64.16%, with 1.04–2.36%
    weighted A/A spread in the restored run; all raw/final bits and dispatch
    IDs matched across eight shapes. Deliberate route sabotage failed with
    expected/actual variants 7/5; restored sweep passed (1/1). Larger Q results
    varied between runs and do not qualify a larger-query default. Evidence:
    `evidence/k4-hot-q-sweep.md` and `.log`. Commit: `32cebac8`.
- [x] **T5g24 — Select the short K4 tile for interactive CLI chat**
  - Files: `crates/cli/src/main.rs`, this spec's plan/tasks/notes, and chat
    route evidence.
  - Intent: enable the already bit-exact K4 32x64/4SG route for `--chat` and
    bare interactive chat; preserve the explicit baseline override and all
    eligibility gates. One-shot CLI, server, K3/K8, and single-token decode
    remain on their existing route.
  - Verify: unit test for chat-only activation and baseline precedence; clean
    build/format; forced-default `--chat` smoke with coherent output; use
    `scripts/gpuq status` and `scripts/gpuq try --`. This does not satisfy the
    separate <300 ms T5h acceptance.
  - Result: rebuilt the release CLI; with both kernel selectors unset,
    default `--chat` returned the same first-turn text at 932 ms TTFT (Q14).
    The helper unit test passed and preserves `KAPLUMBA_K4_SMALL_PREFILL` as
    the explicit baseline override. This does not satisfy T5h. Evidence:
    `evidence/k4-hot-q-sweep.md`. Commit: `32cebac8`.
- [x] **T5g25 — Reject a 16-row K4 tile at first-turn Q**
  - Files: `crates/kernels/src/linear_prefill_k4.metal`,
    `crates/kernels/src/linear.rs`, `crates/kernels/tests/tile_mma_variants.rs`,
    evidence, implementation notes, and this checklist.
  - Intent: test a forced-only 16x32/two-SIMD-group K4 tile at Q14/16 against
    the exact 32x64/4SG route; remove it if it fails the speed gate.
  - Verify: all eight shapes, ten interleaved A/B/A samples, exact raw/final
    bits, dispatch identity, and fail-first mutation. Candidate lost at both Q
    values; kernel/pipeline/variant/probe removed. Full evidence is retained in
    `evidence/k4-16x32-q14.log` and `evidence/k4-16x32-fail-first.log`.
  - Commit: `cba83305`.
- [ ] **T5h — Prove <300 ms first-visible latency and exactness**
  - Files: temporary production-chat A/B probe, machine-readable evidence,
    notes. Remove temporary hooks after collecting evidence.
  - Intent: at least ten unprofiled turns in each frozen size/history bucket;
    complete rendered deltas, resident short/16k/near-32k histories, exact
    initial logits and generated IDs for greedy and fixed-seed default sampling.
  - Verify: median <300 ms, maximum ≤350 ms, visible-output timing, full phase
    diagnostics in separate runs, equal KV/page state and OS memory telemetry.
    Forced loads remain diagnostic. Any failing bucket keeps T5 incomplete.
- [x] **T5g28 — Reject KCHUNK128 on 16x64**
  - Files: K4 Metal kernel, `linear.rs`, `tile_mma_variants.rs`, evidence,
    implementation notes.
  - Intent: compare forced-only 16x64/KCHUNK128 with 16x64/KCHUNK64 at Q14/Q16
    and remove it if the kernel loses the speed gate.
  - Verify: exactness passed at Q14/Q16 over all eight shapes with offset/guard;
    dispatch mutation failed as expected. Two A/B/A runs lost by 65–76%.
    Candidate removed. Evidence: `evidence/k4-16x64-k128-*`.
  - Commit: `c77390ec`.
- [x] **T5g29 — Measure 16x64 at ordinary rendered query sizes**
  - Files: `crates/kernels/src/linear.rs`,
    `crates/kernels/tests/tile_mma_variants.rs`, test evidence, notes.
  - Intent: expose the existing forced-only tile through Q32 and measure
    Q24/Q28/Q32 against 32x64/4SG; automatic dispatch remains unchanged.
  - Verify: exact raw/final bits and dispatch identity across eight checkpoint
    shapes, rotating packed buffers, ten interleaved A/B/A samples, fail-first
    route assertion, and the `max(5%, weighted A/A)` gate at every Q.
    No model load or default change.
  - Result: exactness passed at Q24/Q28/Q32; Q33 fell back, and deliberate
    selector restriction failed at the expected dispatch assertion. Two runs
    showed candidate gains of -3.9%/-2.8% (Q24), -2.1%/+0.7% (Q28), and
    +1.8%/-8.1% (Q32), each within or below A/A spread. Removed the temporary
    widened eligibility and probe. Evidence:
    `evidence/k4-16x64-q24-q28-q32.md`. Commit: `30b97954`.
- [x] **T5g30 — Test register-resident K4 weight fragments**
  - Files: `crates/kernels/src/linear_prefill_k4.metal`,
    `crates/kernels/src/linear.rs`, `crates/kernels/tests/tile_mma_variants.rs`,
    evidence and implementation notes.
  - Intent: forced-only 32x64/4SG candidate; decode exact K4/MCG FP16 operands
    into SIMD matrix-fragment registers rather than a 9 KiB shared B tile.
  - Verify: Q24/Q28/Q32 exact raw/final bits over eight projection shapes,
    actual dispatch and failure injection, then two rotating-buffer weighted
    A/B/A runs clearing `max(5%, weighted A/A)` at each Q. Remove if it fails.
  - Result: exactness passed at all tested Q/shapes; dispatch sabotage failed
    as expected. Candidate was 5.8–9.3% slower in both weighted runs. Removed
    kernel, pipeline, selector and test; post-cleanup tile suite passed 17/17
    with 9 ignored. Evidence: `evidence/k4-register-b-results.md`. Commit:
    `fc71956e`.
- [x] **T5g31 — Measure tail skipping at Q24**
  - Files: `crates/kernels/tests/tile_mma_variants.rs`, evidence and notes.
  - Intent: compare existing exact forced-only 32x64/4SG tail-skip with
    32x64/4SG at Q24, where it can skip a wholly invalid 8-row fragment.
  - Verify: all eight checkpoint shapes, rotating weights, exact raw/final
    bits, actual dispatch, fail-first selection mutation and two ten-sample
    weighted A/B/A runs clearing `max(5%, weighted A/A)`. No model/default.
  - Result: exact outputs/dispatch passed; both runs lost 3.2–3.3%, within the
    5.5–6.3% A/A spread. The deliberate fallback mutation failed as expected.
    Removed the temporary probe; full suite passed 17/17 (9 ignored). Evidence:
    `evidence/k4-tail-skip-q24.md`. Commit: `2cb56d7e`.
- [x] **T5g32 — Evaluate a 24-row K4 tile**
  - Files: K4 Metal kernel, `linear.rs`, tile-variant tests, evidence and notes.
  - Intent: forced-only 24x64/6SG tile for exact Q24 row coverage; leave normal
    dispatch unchanged.
  - Verify: exact raw/final bits across eight projection shapes, packed offset
    and guards, actual dispatch and fail-first mutation, then two ten-sample
    weighted rotating-buffer A/B/A runs. Retire unless both clear
    `max(5%, weighted A/A)`.
  - Result: exactness passed at Q24 across all eight shapes; Q25 fell back and
    deliberate selector restriction failed with observed/expected variants
    1/16. Two weighted runs gained 13.85%/14.02% against 4.79%/3.77% A/A.
    Full tile suite passed 18/18 (10 ignored). Candidate remains forced-only;
    no model-level result. Evidence: `evidence/k4-24x64-q24.md`. Commit:
    `ecd7ccb5`.
- [x] **T5g33 — Measure 48x64 Direct-A at frozen prompt sizes**
  - Files: `crates/kernels/tests/tile_mma_variants.rs`, evidence and notes.
  - Intent: compare existing exact 48x64/6SG Direct-A with 64x64/8SG Direct-A
    at Q33/Q34/Q36/Q38/Q39/Q41/Q43/Q44/Q46; verify Q51 falls back; no default.
  - Verify: all eight checkpoint shapes, raw/final bits, packed guards,
    dispatch identity, fail-first mutation, rotating buffers and two ten-sample
    weighted A/B/A runs. Retain only query sizes clearing
    `max(5%, weighted A/A)`.
  - Result: exactness and Q51 fallback passed. No Q33–Q46 size cleared the
    threshold in both runs. Q34/Q39/Q46 passed only run 1; every other query
    missed at least one run. Fail-first selector mutation failed as expected
    (observed fallback 1, expected 13). Candidate remains unpromoted; no
    default change or model load. Full tile suite 18 passed, 11 ignored;
    formatting passed. Evidence: `evidence/k4-direct-a48-frozen-run{1,2}.log`,
    `evidence/k4-direct-a48-fail-first.log`, `evidence/k4-direct-a48-suite.log`.
  - Commit: `38140f9a`.
- [x] **T5g34 — Evaluate 16x64/8SG accumulation distribution**
  - Files: K4 Metal kernel, `linear.rs`, `tile_mma_variants.rs`, evidence,
    plan and implementation notes.
  - Intent: compare a forced-only 16x64/8SG layout with T5g26's exact 16x64/4SG
    route at Q14/Q16; reduce per-group accumulator count without changing
    arithmetic, K order, output shape or scratch footprint.
  - Verify: exact raw/final bits across eight shapes, query tails, packed
    offsets/guards, dispatch identity, fail-first selector mutation, rotating
    weights, two weighted A/B/A runs, and the `max(5%, weighted A/A)` gate at
    both Q values. No model load/default routing change.
  - Result: exactness passed at Q14/Q16; Q17 fell back. Fail-first mutation
    failed as intended (observed 1, expected 17). Two weighted runs gained
    5.997%/7.624% at Q14 (A/A 5.949%/4.957%) and 6.054%/10.857% at Q16
    (A/A 5.593%/4.710%). Full suite: 18 passed, 11 ignored; formatting and
    diff checks passed. Keep forced-only; weighted projection chain remains
    416–428 ms at Q14 and 307–318 ms at Q16, so <300 ms TTFT is not achieved.
    Evidence: `evidence/k4-16x64-8sg-{run1,run2}.log`,
    `evidence/k4-16x64-8sg-fail-first.log`,
    `evidence/k4-16x64-8sg-suite.log`.
  - Commit: `1b5dac80`.
- [x] **T5g35 — Evaluate KCHUNK32 on 16x64/8SG**
  - Files: K4 Metal kernel, `linear.rs`, `tile_mma_variants.rs`, evidence,
    plan and implementation notes.
  - Intent: compare forced-only KCHUNK32 with T5g34's 16x64/8SG KCHUNK64 route
    at Q14/Q16; retain K accumulation order and all arithmetic exactly.
  - Verify: raw/final bits across eight shapes, query tails, packed offset and
    guards, actual dispatch, fail-first selector mutation, rotating buffers,
    two weighted A/B/A runs and the `max(5%, weighted A/A)` gate. No model load
    or default routing change.
  - Result: exactness passed at Q14/Q16; selector sabotage failed with
    observed fallback 1, expected 18. KCHUNK32 lost at both sizes in both runs:
    Q14 -5.338%/-5.376%; Q16 -2.653%/-7.292%. Removed kernel, pipeline,
    selector and probe. Full tile suite after cleanup: 18 passed, 11 ignored;
    formatting and diff checks passed. Evidence:
    `evidence/k4-16x64-8sg-k32-{fail-first,run1,run2,clean-suite}.log`.
  - Commit: `2772321d`.
- [x] **T5g36 — Evaluate 24x64/8SG exact-row tile**
  - Files: K4 Metal kernel, `linear.rs`, `tile_mma_variants.rs`, evidence,
    plan and implementation notes.
  - Intent: compare a forced-only 24x64/8SG tile with T5g32's exact 24x64/6SG
    route at Q24; reduce per-group accumulator footprint on the real rendered
    batch size.
  - Verify: raw/final bits, packed offsets/guards, output bounds, actual
    dispatch, fail-first mutation, two weighted rotating-buffer A/B/A runs and
    the `max(5%, weighted A/A)` gate. No model load/default routing change.
  - Result: exactness passed across eight shapes with offset/guards; Q25
    fallback passed. Fail-first dispatch failed with observed 1, expected 19.
    Two weighted runs measured -1.401% (A/A 4.657%) and +1.890% (A/A 6.569%),
    so the candidate did not qualify and was removed. Full suite after cleanup:
    18 passed, 11 ignored. Evidence: `evidence/k4-24x64-8sg-{fail-first,run1,
    run2,clean-suite}.log`.
  - Commit: `bc994ada`.
- [x] **T5g37 — Recheck 64x64 tail at Q24**
  - Files: `crates/kernels/tests/tile_mma_variants.rs`, evidence and notes.
  - Intent: compare the existing exact 64x64/8SG tail route with 24x64/6SG at
    Q24; test whether one sweep plus empty-row skips reduces first-turn work.
  - Verify: exact raw/final bits, offset/guards, bounds, actual dispatch,
    fail-first route mutation, two weighted rotating-buffer A/B/A runs, and
    the `max(5%, weighted A/A)` gate. No model load/default change.
  - Result: exact raw/final bits passed at Q24 across all eight shapes with
    offset/guards; fail-first mutation failed with observed fallback 1, expected
    variant 10. Two weighted runs lost 69.381% and 70.915% (A/A 4.185%/6.373%).
    Removed the timing probe; retained Q24 exactness coverage. Full suite:
    18 passed, 11 ignored; formatting passed. Evidence:
    `evidence/k4-64x64-tail-q24-{fail-first,run1,run2,clean-suite}.log`.
  - Commit: `5729015c`.
- [x] **T5g38 — Evaluate Direct-A on 24x64/6SG**
  - Files: K4 Metal kernel, `linear.rs`, `tile_mma_variants.rs`, evidence,
    plan and implementation notes.
  - Intent: compare a forced-only Direct-A clone with the staged 24x64/6SG
    route at Q24; remove threadgroup activation staging without changing the
    K4 arithmetic or output partition.
  - Verify: raw/final bits, guarded offset, bounds, actual dispatch, fail-first
    route mutation, two weighted rotating-buffer A/B/A runs and
    `max(5%, weighted A/A spread)`. No model load/default change.
  - Result: exactness passed at Q24 over all eight shapes with offset/guards;
    Q23/Q25 fell back. Fail-first route mutation failed with observed fallback
    1, expected 20. Two weighted runs gained 8.998%/8.551% against A/A
    4.891%/6.640%. Full tile suite: 18 passed, 12 ignored; formatting passed.
    Keep forced-only. Candidate chain is 482.712/482.981 ms, so TTFT remains
    above 300 ms. Evidence: `evidence/k4-24x64-direct-a-{fail-first,run1,
    run2,suite}.log`.
  - Commit: `de222189`.
- [x] **T5g39 — Evaluate KCHUNK128 on Q24 Direct-A**
  - Files: K4 Metal kernel, `linear.rs`, `tile_mma_variants.rs`, evidence,
    plan and implementation notes.
  - Intent: compare forced-only KCHUNK128 against T5g38's Direct-A KCHUNK64
    at Q24; test whether fewer loop barriers pay off with no activation stage.
  - Verify: exact raw/final bits, bounds, packed offset/guards, dispatch,
    fail-first mutation, two weighted rotating-buffer A/B/A runs and the
    `max(5%, weighted A/A)` gate. No default routing/model load.
  - Result: exactness passed; weighted speed regressed 6.165% and 3.406%
    (A/A spreads 4.030% and 7.036%). Candidate removed. Post-cleanup tile suite:
    18 passed, 12 ignored. Evidence:
    `evidence/k4-24x64-direct-a-k128-{fail-first,run1,run2,clean-suite}.log`.
  - Commit: `7596229d`.
- [x] **T5g27 — Reject 16x128 output reuse**
  - Files: K4 Metal kernel, `linear.rs`, `tile_mma_variants.rs`, evidence,
    implementation notes.
  - Intent: compare forced-only 16x128/8SG with the measured 16x64/4SG route at
    Q14/16 and remove it if it misses the speed gate.
  - Verify: after fixing a K-fragment indexing error, corrected exactness
    passed at Q14/16 with offset/guards; two A/B/A runs lost by 3.1–3.6% at
    both Q values. Kernel/pipeline/selector/test removed. Evidence:
    `evidence/k4-16x128-results.md` and `evidence/k4-16x128-q14*.log`.
  - Commit: `8d60313a`.
- [x] **T5g26 — Evaluate a wider 16-row K4 tile**
  - Files: `crates/kernels/src/linear_prefill_k4.metal`,
    `crates/kernels/src/linear.rs`, `crates/kernels/tests/tile_mma_variants.rs`,
    evidence and implementation notes.
  - Intent: compare forced-only 16x64/4SG with the current 32x64/4SG route at
    Q14/16; keep exactness and K accumulation order unchanged.
  - Verify: eight shapes, ten interleaved A/B/A samples, rotating weights,
    raw/final bits, dispatch identity, fail-first mutation and the 5%/A-A gate.
    No model load. Candidate cleared the synthetic gate at Q14/Q16 but remains
    forced-only pending end-to-end A/B. Evidence: `evidence/k4-16x64-results.md`.
  - Commit: `32a68dac`.
- [ ] **T5i — Enable only a fully qualified route and close T5**
  - Files: `linear.rs`, eligible route/regression tests, notes and task status.
  - Intent: enable the measured exact winner after T5h passes, preserve a
    baseline override, and retain existing ineligible routes.
  - Verify: default/override dispatch via production, K3 MRHS and K8 head,
    single-token decode and large-prefill A/A regression controls, existing
    focused suites and model exactness. A default-route sabotage must fail.
    This closes T5 only; T3/T4/T6 require their own acceptance evidence.
- [ ] **T6 — Close integrated acceptance and parent-spec links**
  - Files: tasks, implementation notes, parent spec cross-references/evidence.
  - Intent: prove all user targets together and preserve the 4 bpw parent gates.
  - Verify: short ≥15.8 tok/s, 16k/32k decode stability, TTFT, exactness, normal
    admission and no new swap, focused regression suite, and clean diff.
- [x] **T5g42 — Compare the short 16x64/8SG candidate against chat's current route**
  - Files: `crates/kernels/tests/tile_mma_variants.rs`, evidence, implementation notes.
  - Intent: determine whether the exact T5g34 variant 17 beats the current chat T5g24 32x64/4SG variant 7 at Q14/Q16.
  - Verify: two independent ten-sample weighted A/B/A runs over all eight checkpoint shapes, explicit dispatch and raw/final bit equality, gain above max(5%, weighted A/A) at both queries in both runs; no model load/default change.
  - Result: Q14 gains +35.839%/+34.146%; Q16 +34.766%/+35.319%. Weighted A/A spreads were 2.830%/1.975% at Q14 and 3.347%/2.829% at Q16. All per-sample raw/final output bits matched. Full focused suite passed 18 tests, 13 ignored. Candidate remains forced-only; no model load because top-unused was 0.6 GiB and swap 4213 MiB. Evidence: `evidence/k4-chat-vs-16x64-8sg-{run1,run2,suite}.log`.
  - Commit: `287a09e9`.
- [x] **T5g43 — Test KCHUNK128 on 16x64/8SG**
  - Files: `crates/kernels/src/linear_prefill_k4.metal`, `crates/kernels/src/linear.rs`, `crates/kernels/tests/tile_mma_variants.rs`, evidence and implementation notes.
  - Intent: reduce K-loop overhead on the exact 16x64/8SG winner enough to cross the 300 ms projection budget.
  - Verify: exact raw/final bits and tails/offsets over eight shapes; fail-first dispatch; two weighted A/B/A trials versus variant 17 at Q14/Q16; every run clears max(5%, weighted A/A) and projection total is <300 ms. Retire on any miss. No model/default change.
  - Result: after correcting prefetch coverage from two to four 16-value segments per group, raw/final bits matched at Q14/Q16 across all eight shapes; fail-first dispatch sabotage failed as expected (observed ID 22 vs 21). Candidate lost 18.394%/19.378% in trial 1 and 20.349%/20.852% in trial 2 at Q14/Q16, so it missed both speed and <300 ms gates. Removed kernel/dispatch/probes. Clean suite: 18 passed, 13 ignored. Evidence: `evidence/k4-16x64-8sg-k128-{exactness,fail-first,run1,run2,clean-suite}.log`.
  - Commit: `ea91f73c`.
- [x] **T5g44 — Test Direct-A loading on the 16x64/8SG short tile**
  - Files: `crates/kernels/src/linear_prefill_k4.metal`, `crates/kernels/src/linear.rs`, `crates/kernels/tests/tile_mma_variants.rs`, evidence and implementation notes.
  - Intent: remove the per-tile activation copy and barrier from the best short-query candidate without changing any arithmetic.
  - Verify: exact raw/final outputs, guards, and fail-first dispatch at Q14/Q16 across all eight shapes; two weighted A/B/A trials versus variant 17; every run clears max(5%, weighted A/A), and both weighted projections are <300 ms. Retire on any miss. No model/default change.
  - Result: exact raw/final bits passed across all shapes and Q14/Q16, including packed offsets and guards; fail-first dispatch failed as expected (observed 23, expected 22). Direct-A lost 25.041–26.431% at Q14 and 22.180–22.859% at Q16 in two trials. Removed kernel/dispatch/probe. Clean suite: 18 passed, 13 ignored. No model loaded. Evidence: `evidence/k4-16x64-8sg-direct-a-{exactness,fail-first,run1,run2,clean-suite}.log`.
  - Commit: `24acbf95`.
- [x] **T5g45 — Test compact B staging on the 16x64/8SG tile**
  - Files: `crates/kernels/src/linear_prefill_k4.metal`, `crates/kernels/src/linear.rs`, `crates/kernels/tests/tile_mma_variants.rs`, evidence and implementation notes.
  - Intent: reduce threadgroup B staging from 9,216 to 8,192 bytes with no arithmetic change.
  - Verify: exact raw/final outputs and guards Q14/Q16 over all eight shapes; fail-first dispatch; two weighted A/B/A trials versus variant17; each run clears max(5%, weighted A/A) and both Q totals <300 ms. Retire on miss. No model/default change.
  - Result: exact raw/final bits passed Q14/Q16 across eight shapes with offsets/guards; fail-first dispatch failed as expected (24 vs 23). Q14 gains were +4.754% (A/A 3.949%) and +5.661% (A/A 5.964%); Q16 +6.925% (A/A 5.699%) and +4.079% (A/A 4.146%). Only Q16 totals fell below 300 ms (287.802/293.735 ms); both Q14 totals remained ~396 ms. Gate failed; removed candidate. Clean suite: 18 passed, 13 ignored. Evidence: `evidence/k4-16x64-8sg-b64-{exactness,fail-first,run1,run2,clean-suite}.log`.
  - Commit: `be01d8ef`.
- [x] **T5g46 — Test 16x128/16SG K4 tile for short queries**
  - Files: `crates/kernels/src/linear_prefill_k4.metal`, `crates/kernels/src/linear.rs`, `crates/kernels/tests/tile_mma_variants.rs`, evidence and implementation notes.
  - Intent: double N tile width while retaining two MMA accumulators per SIMD group by using 16 groups.
  - Verify: exact outputs/guards and fail-first dispatch Q14/Q16 over eight shapes; two weighted A/B/A trials vs variant17; each clears max(5%, A/A) and projections <300 ms at both Q. Remove on miss; no model/default change.
  - Result: exact raw/final bits passed across Q14/Q16 and eight shapes with offsets/guards; fail-first caught variant 25 vs 24. Weighted gains were −21.316%/−20.647% at Q14 and −26.465%/−26.420% at Q16. Removed candidate kernel/dispatch/probe. Clean suite: 18 passed, 13 ignored. No model loaded. Evidence: `evidence/k4-16x128-16sg-{exactness,fail-first,run1,run2,clean-suite}.log`.
  - Commit: `d7d1dee7`.
- [x] **T5g47 — Test BSTRIDE80 on 16x64/8SG**
  - Files: `crates/kernels/src/linear_prefill_k4.metal`, `crates/kernels/src/linear.rs`, `crates/kernels/tests/tile_mma_variants.rs`, evidence and implementation notes.
  - Intent: test whether more shared-memory bank rotation improves weight staging enough to offset 1 KiB extra threadgroup memory.
  - Verify: exact output/guards and fail-first dispatch Q14/Q16 across eight shapes; two weighted A/B/A runs versus variant17; every run clears max(5%, A/A) and both projection totals <300 ms. Remove on miss. No model/default change.
  - Result: exactness and fail-first passed (observed 25 vs expected 24). Q14 gains +3.771%/+3.575%, projection totals 401.851/407.106 ms; Q16 gains +4.008%/+4.177%, totals 305.376/303.915 ms. A/A spreads: 2.790%/5.004% at Q14 and 5.330%/3.826% at Q16. Candidate missed the gain and 300 ms gates; removed kernel/dispatch/probe. Clean suite: 18 passed, 13 ignored. Evidence: `evidence/k4-16x64-8sg-b80-{exactness,fail-first,run1,run2,clean-suite}.log`.
  - Commit: `fd9de4bc`.
- [x] **T5g48 — Test alignment-safe packed ushort-pair K4 loads**
  - Files: `crates/kernels/src/linear_prefill_k4.metal`, `crates/kernels/src/linear.rs`, `crates/kernels/tests/tile_mma_variants.rs`, evidence and implementation notes.
  - Intent: combine each trellis word's two adjacent 16-bit loads into one packed pair load without assuming 4-byte tensor alignment.
  - Verify: exact raw/final outputs at Q14/Q16 across all eight shapes, 2-byte and 32-byte offsets plus guards; fail-first dispatch; weighted A/B/A trial vs variant17; all runs clear max(5%, A/A) and both totals <300 ms. Remove on miss; no model/default change.
  - Result: exactness passed, including the 2-byte offset, and fail-first dispatch caught variant 24 vs expected 23. First weighted run gained only +0.822% at Q14 (415.776 ms) and +1.490% at Q16 (305.831 ms), below the 5%/noise gate; A/A spreads were 6.913% and 5.992%. Candidate removed without a second trial. Clean focused suite result recorded in evidence. No model loaded.
  - Evidence: `evidence/k4-16x64-packed-word-{exactness,fail-first,run1,clean-suite}.log`.
  - Commit: `fa5238f3` (evidence and implementation notes).
- [x] **T5g49 — Test 32x128/8SG K4 prefill tile**
  - Files: `crates/kernels/src/linear_prefill_k4.metal`, `crates/kernels/src/linear.rs`, `crates/kernels/tests/tile_mma_variants.rs`, evidence and implementation notes.
  - Intent: double output width while distributing one 16-column fragment per SIMD group, reducing per-group accumulator pressure and output tiles per projection.
  - Verify: raw/final exactness and fail-first dispatch at Q14/Q16 over all eight shapes with packed guards; two weighted A/B/A runs versus variant 7; every run clears max(5%, A/A), both weighted projection totals <300 ms. Remove on miss; no model/default change.
  - Result: exact raw/final outputs and fail-first dispatch passed (sabotage observed 26 vs expected 25). Candidate lost in both trials: Q14 −8.107%/−7.498%; Q16 −7.795%/−7.399%. Projection totals 473–597 ms; candidate removed. Clean suite: 18 passed, 13 ignored. No model loaded.
  - Evidence: `evidence/k4-32x128-8sg-{exactness,fail-first,run,clean-suite}.log`.
  - Commit: `190e703b` (evidence and implementation notes).
- [x] **T5g50 — Test BSTRIDE64 on the chat 32x64/4SG tile**
  - Files: `crates/kernels/src/linear_prefill_k4.metal`, `crates/kernels/src/linear.rs`, `crates/kernels/tests/tile_mma_variants.rs`, evidence and implementation notes.
  - Intent: reduce the chat kernel's B staging footprint from 4.5 KiB to 4 KiB while keeping the same tiling and exact arithmetic.
  - Verify: raw/final exactness, packed-offset guards, and fail-first dispatch at Q14/Q16 across all eight shapes; two weighted A/B/A runs versus variant 7; every run clears max(5%, A/A) and both projection totals <300 ms. Remove on miss; no model/default change.
  - Result: raw/final exactness and fail-first passed (sabotage observed 27 vs expected 26). Gains were +2.738%/+3.977% at Q14 and +3.411%/+3.084% at Q16, below threshold. Candidate projections remained 527.749–542.301 ms (Q14) and 459.693–462.844 ms (Q16). Candidate removed. Clean suite: 18 passed, 13 ignored. No model loaded.
  - Evidence: `evidence/k4-32x64-b64-{exactness,fail-first,run1,run2,clean-suite}.log`.
  - Commit: `96e13bd4` (evidence and implementation notes).
- [x] **T5g51 — Test KCHUNK128 on the chat 32x64/4SG tile**
  - Files: `crates/kernels/src/linear_prefill_k4.metal`, `crates/kernels/src/linear.rs`, `crates/kernels/tests/tile_mma_variants.rs`, evidence and implementation notes.
  - Intent: halve prefetch/barrier phases per projection by processing 128 K values per staged chunk on the actual chat route.
  - Verify: raw/final exactness and fail-first dispatch at Q14/Q16 over all eight shapes with packed guards; two weighted A/B/A runs versus variant 7; every run clears max(5%, A/A) and both projection totals <300 ms. Remove on miss; no model/default change.
  - Result: raw/final exactness passed and fail-first caught variant 28 vs expected 27. Both runs regressed sharply: Q14 −39.100%/−40.991%; Q16 −52.381%/−55.017%. Candidate removed. Clean suite: 18 passed, 13 ignored. No model loaded.
  - Evidence: `evidence/k4-32x64-k128-{exactness,fail-first,run1,run2,clean-suite}.log`.
  - Commit: `b3760b62` (evidence and implementation notes).
- [x] **T5g52 — Test forced-only K4 MRHS scalar-FMA exactness**
  - Files: `crates/kernels/src/linear_prefill_k4.metal`, `crates/kernels/src/linear.rs`, `crates/kernels/tests/tile_mma_variants.rs`, evidence and implementation notes.
  - Intent: test the 3 bpw MRHS weight-reuse idea against K4/MCG column-major tiles without changing default routing.
  - Verify: production-entry dispatch identity and raw FP32/final FP16 bit equality at Q14/Q16 over all eight shapes with packed guards; fail-first selector mutation. If any exactness gate fails, remove candidate immediately without model/timing run. If exact, continue weighted timing only after correctness.
  - Result: production entry dispatched variant 28, then raw FP32 bit equality failed at Q14, K=5376, N=2048. Per R13, candidate was removed immediately; no final-output, timing, or model run was performed. Clean suite: 18 passed, 13 ignored. No default route changed.
  - Evidence: `evidence/k4-mrhs-m16-{exactness-failure,clean-suite}.log`.
  - Commit: `f6c096c0` (evidence and implementation notes).
- [x] **T5g53 — Add an off-by-default 16x64/8SG chat selector**
  - Files: `crates/cli/src/main.rs`, `crates/kernels/src/linear.rs`,
    `crates/kernels/tests/tile_mma_variants.rs`, implementation notes.
  - Intent: expose the already bit-exact T5g42 variant 17 for explicit chat
    testing at rendered query counts ≤16, leaving default routing unchanged.
  - Verify: CLI tests preserve the chat fallback and explicit baseline;
    production-entry child-process tests prove variant 17 selection at Q15,
    variant 7 fallback at Q17, raw/final equality and fail-first behavior. Run
    the existing eight-shape Q14/Q16 exactness and offset/guard probe.
  - Result: CLI route test passed; env dispatch and Q15 raw/final parity passed;
    Q17 correctly fell back to variant 7; the existing eight-shape Q14/Q16
    exactness probe passed. The first env-dispatch run caught an unregistered
    switch with a clear panic; the flag was registered and the rerun passed.
    No model loaded and no default changed.
  - Commit: `49247792` (code), `676e7017` (notes/status).
- [ ] **T5g54 — Qualify 16x64/8SG on the actual interactive TTY path**
  - Files: this spec's evidence and implementation notes; release binary.
  - Intent: find out whether variant 17 brings the user's bare interactive
    `--model` path to ≤400 ms while preserving output exactly.
  - Verify: use `scripts/gpuq try --`; capture at least 10 unprofiled TTY TTFT
    samples for both current route and candidate using the same 15–16 rendered
    rows, plus decode and memory/swap telemetry. Compare token IDs/logits.
    Separate diagnostic phase profiles from acceptance runs. At least 10
    candidate samples must have median ≤400 ms and max ≤450 ms; forced-load
    runs are diagnostic only. No default change in this task.
  - Diagnostic result so far: candidate 16x64/8SG produced 638, 657, 613, and
    651 ms for `hlo`; the last sample with SIMD row transforms was 578 ms.
    These were forced-admission diagnostics and do not qualify. The attempted
    `KAPLUMBA_MAX_DISPATCHES_PER_BUFFER` variations did not alter prefill,
    because `generate.rs` sets `KAPLUMBA_PREFILL_MAX_DISPATCHES` to 1024; the
    previous apparent batching sweep is invalid. Full 10-sample comparison
    remains open.
- [ ] **T5g55 — Qualify SIMD-group row transforms for K4 prefill**
  - Files: `crates/kernels/src/linear.metal`, `crates/kernels/src/linear.rs`,
    `crates/kernels/tests/tile_mma_variants.rs`, plan and implementation notes.
  - Intent: adapt existing SIMD-group 128-value input/final transforms to
    multiple K4 prefill rows, behind an off-by-default selector, preserving
    every operation and output bit.
  - Verify: production route and fallback identity; exact raw FP32/final FP16
    bits at Q=1/7/14/15/16/17/31/32 over all eight shapes, offsets and guards;
    fail-first query stride, sign base and shuffle-lane mutations; cache-distinct
    weighted A/B/A. Do not load the model unless exactness and speed pass.
    No default change before TTY, output, and regression acceptance.
  - Progress: both opt-in SIMD-row transforms are implemented. The exact GPU
    A/B passed raw/final bit comparisons at Q=1/7/14/15/16/17/31/32 over all
    eight model shapes with 32-byte packed offsets. A lane mutation failed at
    raw FP32; query-stride, input-sign-base and finalizer-lane mutations each
    failed their exactness assertion, then were restored. Production env
    selection test passes. The cache-distinct Q15 weighted A/B/A probe measured
    6.31% gain against 1.62% weighted A/A. A forced TTY diagnostic with both
    SIMD rows and 16x64/8SG measured 578 ms for `hlo`, still above target.
    General-dispatch env sweeps were ineffective because prefill overrides that
    setting; all used the 1024 prefill limit. A corrected 2048-prefill-dispatch
    run measured 563 ms, but it is a single forced-admission sample and cannot
    be compared reliably with prior runs under changing memory pressure. A
    profiled repeat measured 530.48 ms total, of which 529.82 ms was prefill;
    profiling was diagnostic only. Full 10-sample TTY gates remain open; no
    default change.
