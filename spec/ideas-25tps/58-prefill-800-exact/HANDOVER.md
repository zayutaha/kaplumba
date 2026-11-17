# Spec 58 handover (2026-11-17, frozen by the user at 11.8 s)

The user stopped the 800 tok/s push and is keeping the integrated build: paste5k cold TTFT is 11.8 s (≈405 tok/s).
The next focus is follow-up TTFT under 300 ms (a new spec, not this one).

## Where things are

- **Accepted, integrated build:** branch `agent/prefill-58-int` at 681fb7b, worktree `~/.kaplumba/dev/wt-58-int`,
  binary `build-t6/splash`. It contains T2, T4a, T16, T11 and T7 (T14 is in wt-58-attn history).
  - Identity is ×3 equal to the reference md5s.
  - paste5k: −0.81 s against build-ref. Memory is not higher.
- **Accepted but NOT merged:** T21b, the CPU+GPU column split of the GDN attn_qkv projection. It is in `agent/prefill-58-cpu`
  at 8619e52 (wt-58-cpu), behind `SPLASH_PREFILL_CPU_SPLIT=1` (default off).
  - paste5k −0.20 s, paste8k −0.29 s, fp_peak −0.09 GB.
  - Merging it into `prefill-58-int` is optional future work.
- **Stopped work in progress:** T21b2 (extending the split to the other projections) is stashed in wt-58-cpu:
  `stash@{0}` "T21b2 WIP". It is untested.
- **Not in splash-chat yet:** `~/.kaplumba/bin/splash-chat` still runs the frozen 2026-11-15 binary
  `~/.kaplumba/bin/stack/splash`. Replacing it needs the user's OK.

## Read first

- `tasks.md`: every task with its verdict and commit.
- `implementation_notes.md`: measurements, dead ends and per-agent sections.
- `agy_manager.md`: the log of the agy jobs.
- `spec.md` Amendments 1-12: the rules and gates.

## Key facts a newcomer would otherwise rediscover

- The GPU's exact ceiling is 7.7 TFLOPS. Dense projections already run at about 96% of it.
- The Neural Engine is not exact; that is closed (T5, agy r48/l and r48/m).
- The CPU (SME+NEON) is bitwise equal to the GPU kernels. The only working way to use it is a same-step column split
  with one signal/wait (T21a/T21b). Cross-layer look-ahead (T19d) gave non-deterministic output and was dropped.
- 16 external (GPT) ideas were checked against the code and all were dead (agy r48/n, r48/o verify.md).

## Rules every agent must follow

- Builds and model runs go ONLY through `python3 spec/ideas-25tps/bench_common/gpujob.py <who> -- <cmd>`, the single GPU
  runner. Calling the harness directly raises an error. The Mac froze twice from memory pressure before this rule existed.
- The disk is ~99% full (5.7 GB free). Keep at most 3 build-* dirs, and delete scratch worktrees when done.
- Bitwise identical output, memory not higher, no new hardware, no Python in the engine.
