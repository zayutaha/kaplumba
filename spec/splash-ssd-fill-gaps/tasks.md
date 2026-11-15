# tasks — splash-ssd-fill-gaps
- [x] T0 (worktree built, agent/ssd-fill) worktree `~/.kaplumba/dev/wt-ssd-fill` (branch agent/ssd-fill from agent/stack f9a6381), builds clean.
- [x] T1 (engine 7255791) SPLASH_SSD_TRACE per-read trace + gap-report script; unit check: trace off = no behavior change.
- [x] T2 (evidence/t2-base: gap_report.txt; idle 0.3% inside waits, 22% between layers) traced baseline run (1024 sampled tok); record device-idle ms/cycle, depth histogram, where drains occur.
- [x] T3 (engine dfca9fb, SPLASH_SSD_SPEC_DEPTH; ABAB +0.3/+0.5% = kill; demand-first already existed) implement fix (a) demand-first if T2 shows demand queued behind speculative; else skip with reason.
- [x] T4 (skipped as code: early-ahead already default; env probes AHEAD_READERS=8 -4.6%, PREFETCH_LIMIT=14 +2.0%; kill) implement fix (b) early next-layer submit if T2 shows depth drops between layers; else skip with reason.
- [x] T5 (d4 vs base identical 2x256 tok; sabotage fails as expected) greedy token-identity, each flag on vs off, >=256 tokens. Sabotage check: confirm test fails on a deliberately broken output.
- [x] T6 (ABAB 3 reps: medians base 15.76 / d3 15.80 / d4 15.84; footprint sampling invalid, no memory added by design) ABAB >=3 pairs per kept flag; median + spread; phys_footprint; traced run with fix on.
- [x] T7 KILL written in implementation_notes.md; no deploy keep (default on in agent/stack + deploy ~/.kaplumba/bin/stack/splash, with backup) or write kill.
