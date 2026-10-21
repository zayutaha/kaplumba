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
- [ ] **T5 — Meet 300 ms warm short-turn TTFT**
  - Files: only measured TTFT/prefill/streaming hot-path modules; tests/evidence.
  - Intent: reach median ≤300 ms and max ≤350 ms for 15–30 new tokens while a
    model and conversation KV are resident.
  - Verify: 10 repeated turns, phase timing, first visible byte timestamp, exact
    token/logit comparison, and a sabotage-verified regression test.
- [ ] **T6 — Close integrated acceptance and parent-spec links**
  - Files: tasks, implementation notes, parent spec cross-references/evidence.
  - Intent: prove all user targets together and preserve the 4 bpw parent gates.
  - Verify: short ≥15.8 tok/s, 16k/32k decode stability, TTFT, exactness, normal
    admission and no new swap, focused regression suite, and clean diff.
