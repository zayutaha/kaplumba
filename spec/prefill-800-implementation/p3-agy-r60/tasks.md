# P3 tasks (each one Codex run under a Haiku coordinator; GPU via gpujob)
- [x] P3.1 T21b + T21b2 integration (worktree wt-800-p3a, files: runtime/ops/CpuColumnSplit*, CpuMatmul*, projection hooks). DONE commit 5d37493: ACCEPT default-off; default-on open (footprint measured by sampler not time -l; OFF-vs-REF +0.08..0.10 s median to re-measure). Evidence: spec/ideas-25tps/58-prefill-800-exact/evidence/p3.1/
- [ ] P3.2 Pre-size prefill arena / remove pools-resized stall (worktree wt-800-p3b, files: lend/arena code in Runtime*/ExpertStore lend path only)
- [ ] P3.3 Layer-47 Q-row pruning (after checking T7)
- [ ] P3.4 R1 MoE-CPU microbenchmark (after P2)
- PARKED P3.2 (coordinator 2026-11-17): the two resizes cost 256 + 281 ms on cold paste5k TTFT (alloc ~150/171 ms,
  GPU copy ~100 ms each; evidence/p3.2/v3). In-place lend and multi-range lend are blocked (190 MB contiguous tensors
  vs ≤80 MB plane tails); early allocation would hold both arenas at once (+8.8 GB), not allowed. Remaining option is a
  pending-arena swap with a completion fence so the grow-back runs during the first decode steps (saves up to ~0.28 s
  of TTFT); larger design, reopen after P2 and the spec 59 work land.
