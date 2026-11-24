# spec 96 — 1000-agent hy4 swarm: two-tier expert cache toward 80% SSD-free at a 4 GB arena

## Goal
User 2026-11-24: "deploy 1000 agents … hy4 subagents … hierarchy … let them communicate … save findings … ensure
multiple model instances don't load". Spec 95 round 1 (33 agents): single-tier cache policies give ≤ +2 pts; the
gain is in an EXCLUSIVE two-tier cache (our 4 GB arena + the OS page cache holding only what the arena doesn't):
a32 +9.6 pts learned placement, a33 +9–11 pts. Find the best two-tier policy, verified by one official scorer.

## Restrictions
- Offline research only. No agent may start splash / splash-chat / gpujob / any model process (enforced by a
  watchdog that kills such processes under the swarm). Engine code is read-only for agents; no builds, no commits.
- Timing-only: cache policy never changes outputs. No new hardware ideas. Arena ≤ 4 GB (S=40 slots/layer);
  tier = OS page cache share T=20/30/40 slots/layer (~2/3/4 GB, outside our footprint; it holds ~1.4–2.7 GB of
  experts today).
- Python only in research tooling (score2t.py, agent policies), never in engine code.
- Every claim must come from score2t.py (writes board/leaderboard.jsonl itself); self-reported numbers don't count.

## Official metric (score2t.py, committed copy here)
% of decode lookups (test half) served without the SSD = arena hit + tier hit, time-major simulation (policy at
(L,t) sees cycles < t of all layers and cycle t of layers < L). PRIMARY = cross sc1→sc2, S=40, T=30.
Baselines (MEASURED): exclusive two-tier with today's eviction + LRU tier = 64.4 / 68.6 / 72.0 % at T=20/30/40;
Belady bound on combined capacity = 69.3 / 75.3 / 79.8 %. So 80% at 4 GB needs ≈ perfect play with a 4 GB tier.
Sabotage (MEASURED): random tier eviction 66.4 (−2.2); file-reading policy REJECTED.

## Hierarchy & communication
L0 coordinator (Claude) → swarm.py scheduler → L1 team leads (opencode hy4, one process per wave, ≤20 at once,
10 themes) → L2 subagents (5 per wave via opencode's task tool, in-process). 200 lead-waves × 5 = 1000 subagents.
Board ~/.kaplumba/dev/r96/board: BOARD.md (regenerated every minute: leaderboard, baselines, latest team
summaries, dead ends), findings/<id>.md (one per subagent, never overwritten), teams/<team>/waveNN.md,
requests/ (cross-team asks). Policies in policies/. All mirrored into this spec folder at the end.

## Requirements
R1 1000 subagent runs total; findings file per subagent. R2 every result scored by score2t.py. R3 no model process
ever started by the swarm (watchdog log shows kills, expected 0). R4 memory gate: no new lead when < 3 GB unused.
R5 coordinator verifies the top 3 policies (re-score, read code for leakage) and specs the winner for the engine.

## Acceptance
Ranked, re-verified leaderboard + engine feasibility notes (team T10) → coordinator decision.
