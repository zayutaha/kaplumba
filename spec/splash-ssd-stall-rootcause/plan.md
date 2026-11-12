# plan
- Worktree: `git -C ~/.kaplumba/dev/wt-moe-nm worktree add ~/.kaplumba/dev/wt-ssd-stall agent/stack` is not allowed (branch checked out) → create branch `agent/ssd-stall` from agent/stack HEAD (`git -C ~/.kaplumba/dev/wt-stack rev-parse agent/stack` = start, commit 08abf4e or later). Own build dir.
- Instrumentation points: runtime/model/ExpertStore.cpp (stage ~1602-1653, halt ~2538, read planning ~1481), SsdReaders.cpp (submit/complete timestamps, queue depth), SsdReadRequests.hpp (speculative lifetime 100 ms), SlotRecycler.cpp (evictions). Add one env flag SPLASH_SSD_TRACE=path that writes per-read CSV (t_submit, t_start, t_done, bytes, layer, expert, speculative?, cancelled?, used?, waited_ms) and per-step GPU wait.
- System-level: `sudo`-free tools only: `iostat -d -w 1`, `powermetrics` only if no sudo needed (else skip), fs_usage needs sudo → skip. Microbenchmark ~/.kaplumba/scratch/ssd-r20/ssdbench at the engine's read sizes and queue depths.
- Experiments: vary reader threads, queue depth cap, speculative priority, read size (packed vs GGUF); run stack config, 1024 sampled tokens, ABAB where a speed claim is made.
- Existing data to reuse: ~/.kaplumba/scratch/research/evicted-experts/, deep-oracle results (wt-deep-oracle d934dad), r37/retry logs.
## Requirement map: Q1–Q2 → T2–T3; Q3–Q4 → T3; Q5 → T4; Q6 → T5.
