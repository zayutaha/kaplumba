# Tasks: Inkling active 2k decode memory

- [ ] T1: In the protocol-17 source worktree, add target scratch release/restore and retained RoPE tables; add focused tests and sabotage check. Build/test command and commit hash: pending.
- [x] T2: Apply the 100 ms decode delay to the existing engine timer and command/unfinished-prompt guards. Commit `de96159` (Splash). The Metal scratch suite and completed cached generation with exact native token parity passed. No new release entry point was needed.
- [ ] T3: Add the safe 1x128 cached-suffix arena and target-step layout; test cached follow-up, >128-token boundary, concurrent lane guard, and branch-back. Compact allocation suite and 20-token cached suffix parity passed. Commit `867fb70` (Splash). Longer suffix and branch-back check pending.
- [x] T4: Five interleaved 2k cache-hit pairs under production settings plus one matched deterministic token-parity run. See `evidence/ab-pairs.json`, `evidence/ab-summary.json`, and `evidence/parity.json`. Candidate meets the footprint and speed-spread gates.
- [ ] T5: Install the passing binary in Studio, confirm protocol 17 readiness and `:18821` gateway health, or restore the original on any failed gate. Rollback artifact and commit hash: pending.
