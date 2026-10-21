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
  - Current gate: gpuq reports 0.8 GiB top-unused and 2,221 MiB swap; do not
    model-load until safe headroom returns. T2 static/measurement work proceeds.
- [ ] **T2 — Correct TTFT phase telemetry and short-turn baseline**
  - Files: `chat.rs`, CLI chat reporting, focused tests only if measurement
    shows timing boundary or output streaming is inaccurate.
  - Intent: isolate time through first visible token and distinguish render,
    prefill, token selection, and output costs.
  - Verify: focused tests including deliberately delayed first-token emission;
    warm short-turn measurements against the 300 ms criterion.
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
