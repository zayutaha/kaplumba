# Tasks: Inkling active 2k decode memory

- [ ] T1: In the protocol-16 source worktree, add target scratch release/restore and retained RoPE tables; add focused tests and sabotage check. Build/test command and commit hash: pending.
- [ ] T2: Add engine timer hooks and safe runtime arena release/restore. Test incomplete prompts, active commands, and next-prompt restoration. Command and commit hash: pending.
- [ ] T3: Add the safe 1x128 cached-suffix arena and target-step layout; test cached follow-up, >128-token boundary, concurrent lane guard, and branch-back. Command and commit hash: pending.
- [ ] T4: Run five interleaved baseline/candidate 2k cache-hit trials; compare bytes, output, TTFT, and decode speed. Evidence path and commit hash: pending.
- [ ] T5: Install the passing binary in Studio, confirm protocol 16 readiness and `:18821` gateway health, or restore the original on any failed gate. Rollback artifact and commit hash: pending.
