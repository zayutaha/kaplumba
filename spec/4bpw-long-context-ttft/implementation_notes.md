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
- Pre-existing unrelated worktree changes were present in `crates/cli/src/args.rs`,
  `crates/engine/src/admission.rs`, `scratch/`, and three files under
  `spec/prefill-12k-20k-exact-research/`. They must remain untouched and unstaged.
