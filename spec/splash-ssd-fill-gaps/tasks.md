# tasks — splash-ssd-fill-gaps
- [ ] T0 worktree `~/.kaplumba/dev/wt-ssd-fill` (branch agent/ssd-fill from agent/stack f9a6381), builds clean.
- [ ] T1 SPLASH_SSD_TRACE per-read trace + gap-report script; unit check: trace off = no behavior change.
- [ ] T2 traced baseline run (1024 sampled tok); record device-idle ms/cycle, depth histogram, where drains occur.
- [ ] T3 implement fix (a) demand-first if T2 shows demand queued behind speculative; else skip with reason.
- [ ] T4 implement fix (b) early next-layer submit if T2 shows depth drops between layers; else skip with reason.
- [ ] T5 greedy token-identity, each flag on vs off, >=256 tokens. Sabotage check: confirm test fails on a deliberately broken output.
- [ ] T6 ABAB >=3 pairs per kept flag; median + spread; phys_footprint; traced run with fix on.
- [ ] T7 keep (default on in agent/stack + deploy ~/.kaplumba/bin/stack/splash, with backup) or write kill.
