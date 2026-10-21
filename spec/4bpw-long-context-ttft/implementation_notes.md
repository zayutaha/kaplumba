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
