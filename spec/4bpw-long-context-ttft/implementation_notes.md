# Implementation notes: 4 bpw long-context decode stability and TTFT

Append findings as each task proceeds. Keep all results labeled as measured,
derived, or unverified.

## Initial investigation — 2026-10-21

- User target: verified 4 bpw split-repacked model; preserve short-context decode
  rate at 16k and 32k; warm short-turn TTFT ≤300 ms; no quality loss and no KV
  quantization. Existing short-context target of 15.8 tok/s remains active.
- Existing forced 31-token/200-token run: TTFT 1,418.530 ms and decode
  13.573 tok/s. This is diagnostic only: weights were intentionally unpinned,
  safe context was zero, and the run does not satisfy normal memory acceptance.
- Existing short-rate exact-order route: 13.363 tok/s median across three pairs,
  below the 15.8 parent target. Long-context 4 bpw throughput remains unmeasured.
- Existing 3 bpw long-prefill data (not transferable as a 4 bpw result):
  12k 80.61 tok/s; 16k 76.76; 20k 73.69. Existing 3 bpw decode budget at
  16k predicts 11.4–13.9 tok/s and attributes marginal attention growth to ten
  full-attention layers. This does not explain a 2 tok/s 4 bpw result by itself.
- `ChatSession` already retains KV across ordinary turns and only prefills each
  rendered new-turn delta when `cache_valid`; `restore_prefix` replays the full
  retained transcript after invalidation. The turn timer starts before render
  and prefill. Existing `chat-ttft-300ms` work streams token 1 immediately and
  warms the pipelined decode route, but its measured 3 bpw TTFT was ~1.3 s
  because prefill dominates.
- At task start, `scripts/gpuq status`: no model holder, 0.8 GiB top-unused,
  2,221 MiB system swap. No model was loaded. This is below the repository's
  safe benchmark headroom; model A/B remains pending.
- `crates/engine/src/chat.rs` already streams token 1 before its pipelined decode
  loop and has `TurnStats::ttft_ms`; `probe_chat_ttft.rs` guards these facts.
  The current TTFT timer starts after `restore_prefix`, then includes rendering,
  duplicate user-text encoding, and prefill, but stops immediately after the
  forward call and before first-token selection/detokenization/callback. Thus
  the metric is not yet the spec's first-visible-byte boundary.
- For a new user turn with valid resident KV, `ChatSession` prefills only the
  rendered delta. If the cache is invalid, it replays all transcript token IDs
  before starting the TTFT clock. This means current metrics hide potentially
  expensive restore/replay latency. Static finding; no runtime change yet.
- Current 4 bpw route defaults to 32,768 tokens. The verified checkpoint's
  short 31/200 evidence remains below the parent 15.8 tok/s target; this new
  task does not waive that target.
- Specification commit `2e57dd56` records the user-confirmed acceptance scope.
- Pre-existing unrelated worktree changes were present in `crates/cli/src/args.rs`,
  `crates/engine/src/admission.rs`, `scratch/`, and three files under
  `spec/prefill-12k-20k-exact-research/`. They must remain untouched and unstaged.

## T1a — TTFT path audit and probe repair

- The existing integration probe initially failed because it expected the old
  source spelling `let mut token = if self.greedy {`; current production code
  correctly includes the advanced-sampler neutral-mode condition. Updated only
  the source assertion to match the new predicate.
- `scripts/gpuq try -- cargo test -p kaplumba-engine --test probe_chat_ttft --
  --nocapture`: 3 passed. Deliberately replacing the actual pre-loop
  `on_text(&chunk)` call with a no-op caused
  `test_token_1_streamed_before_decode_loop` to fail with
  `token 1 must have an active uncommented on_text(&chunk) call BEFORE loop
  begins!`; restored the call and reran all 3 successfully.
- `git diff --check` passed. No model/GPU allocation occurred in these tests.
- T1a code/test and task/plan notes: `7719c97c`.

## T2a — Accurate first-visible-output TTFT

- `ChatSession::turn_controlled` now starts the timer before prefix restoration.
  On ordinary warm turns the cache is already valid; restored transcripts now
  correctly include replay time in TTFT instead of hiding it.
- Added `emit_and_record_ttft`, which records the first successful output
  callback completion exactly once. The CLI callback prints and flushes stdout,
  so `TurnStats::ttft_ms` now measures through the first flushed text chunk. If
  no text is produced (for example immediate EOS), the prefill elapsed time is
  retained as the best available value.
- Added unit coverage for output-callback delay, once-only capture, and callback
  failure. Updated the source probe to check timing starts before restore and
  that token 1 uses the TTFT recording callback before the decode loop.
- Verification: `cargo test -p kaplumba-engine --lib chat::tests::` passed;
  `cargo test -p kaplumba-engine --test probe_chat_ttft` passed (3/3);
  `git diff --check` passed. Deliberately moving the TTFT timestamp before the
  callback failed with `callback time missing from TTFT: 0.053833`; restoring
  the order made the focused test pass. The test measured an 8 ms callback.
- No model was loaded. This corrects reported TTFT; it does not accelerate the
  actual prefill computation. 300 ms end-to-end acceptance remains pending.
- T2a implementation/test commit: `dc4c6be5`.

## T2c — Opt-in TTFT phase breakdown

- Added `KAPLUMBA_CHAT_TTFT_PROFILE=1` diagnostics for prefix restore, render/
  setup, prefill, first token selection, selection-to-visible delay, callback
  (including CLI flush), and total first-visible-output TTFT. The option is
  read once at turn entry. Disabled mode does not call the phase clocks or emit
  the diagnostic line; the output helper has a single disabled boolean branch.
- Phase clocks are only used when enabled. TTFT remains recorded on the normal
  path independent of the profile flag. `selection_to_visible` excludes the
  callback duration so it reports processing/detokenization delay separately.
- Tests: full engine library unit suite 211 passed, 4 ignored; TTFT source
  probes 4/4; `git diff --check` passed. No model was loaded.
- Sabotage: removed `self.reported = true` from the profile report path. The
  profile unit test failed as intended (`assertion failed: trace.reported`);
  restored it and reran the focused tests successfully.
- Current gate: `scripts/gpuq status` shows no holder, 1.1 GiB top-unused, and
  2,173 MiB system swap. This is below safe headroom; profile overhead A/A and
  all 4 bpw latency acceptance remain unmeasured.
- T2c implementation/test commit: `13f8ff88`.

## T2d — Separate selection and detokenization phases

- Replaced inferred selection timing with a timer immediately around the first
  argmax/sampler call. This prevents queue setup between prefill and selection
  from being mislabeled as sampling cost.
- Added opt-in accumulation around each detokenizer push/finish operation until
  the first non-empty output callback. The profile line now reports
  `detokenize` separately from selection-to-callback and callback/flush time.
- Tests: chat unit tests 11/11; `probe_chat_ttft` 4/4; full engine library suite
  212 passed, 4 ignored; `git diff --check` passed. No model loaded.
- Sabotage: removed the detokenization accumulator update. The focused test
  failed with `detokenization not measured: 0`; restored the update and reran the
  full suite successfully. Source probe checks all six push/finish callsites
  feed the accumulator.
- Full-model A/A overhead and 300 ms acceptance remain pending safe memory
  headroom; disabled mode does not call `Instant::now` at detokenizer sites.
- T2d implementation/test commit: `c6c0a74c`.

## T1c — Roofline feasibility check

- Re-read the installed verified checkpoint metadata. A `jq` census confirms
  411 trellis payloads totaling 16,052,649,984 B. Config confirms 10 global
  attention layers (4 KV heads × 512 dimensions) and 50 sliding layers
  (16 KV heads × 256 dimensions, 1,024-token ring). K and V are FP16.
- Derived minimum traffic per decode token: the packed trellis bytes plus exact
  full-attention KV reads and the saturated sliding-window KV reads. Auxiliary
  weight metadata, activations, arithmetic, dispatch, and contention are omitted,
  so the resulting roofline is optimistic. Rated Apple bandwidth is 273 GB/s.
- Results: 16.98 tok/s ceiling at context 31; 14.97 at 16,384; 13.95 at 32,768.
  The confirmed 15.8 short target and R3’s ≤2% 32k drop require ≥15.484 tok/s,
  which is 11% above the optimistic bandwidth ceiling. Therefore R3+R4 cannot
  both be met as currently written. Maintaining the current 13.36 short rate at
  32k is not disproven, but requires about 249.5 GB/s effective bandwidth and
  remains unmeasured.
- Reproduction: read-only `jq` checkpoint checks and independent `awk`
  arithmetic are recorded in `evidence/roofline.md`. No GPU/model was loaded.
- T1c research commit: `e8852711`.

## T1d — 32k full-attention GPU differential

- Extended `attention_decode_flash_matches_split` with the production
  32,768-key / 13-split global-attention shape. It compares the explicitly
  selected flash kernel with the scalar split reference, checks non-NaN output,
  enforces the existing 5e-3 tolerance, and requires nonzero path difference so
  routing both arms through scalar cannot pass.
- Ran via `scripts/gpuq try -- cargo test -p kaplumba-engine --test
  attention_decode_flash_matches_split
  decode_flash_matches_scalar_split_on_the_full_shape -- --exact
  --test-threads=1 --nocapture`. All cases pass; the 32k case's observed max
  absolute fp16 difference is 0.000488. This is a shape/dispatch correctness
  test, not model output identity or a throughput measurement.
- Sabotage: forced the test helper to pass `flash=false` for both arms. The
  test failed at the first case with `flash path appears to have been bypassed`.
  Restored the `flash` argument and reran all cases successfully.
- GPUQ reports no model holder. Swap was 2,165 MiB before the focused GPU tests
  and 2,149 MiB after; no full model was loaded. Current top-unused is 1.7 GiB,
  still below the 14 GiB model-load gate.
- T1d implementation/test commit: `33833ba0`.
