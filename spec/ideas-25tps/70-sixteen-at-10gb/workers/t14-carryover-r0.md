# Assignment T14 — multi-turn carry-over R0 at the 10.7 GB config

Goal: decide whether finish-spec-45 carry-over is worth pursuing at 10.7 GB. Kill if it isn't.

## Read first
- Spec R10a (spec.md:56-61) and tasks.md T14; plan.md step 8.
- Spec 45: ~/coding/kaplumba/spec/ideas-25tps/45-multiturn-cache-carryover/{spec.md,tasks.md,implementation_notes.md}
  (R0 definition = keep-hit + tg/s for decode tokens 1-16, 17-64, 65+ per turn of a 4-turn sampled chat;
  KILL if turn>=2 first-64 kept-hit is within 1 percentage point of steady state; TTFT must not rise >3%).
- Commits to rebase: `ce458c4` (SPLASH_TURN_STATS per-cycle routed/miss, ExpertStore.cpp only) and
  `efcbb51` (SPLASH_PREFILL_PROTECT_DECODE=N + SlotRecycler victim-order unit test).
  They are on branch `agent/carry` in the splash repo; they are NOT in HEAD dfcca31.

## T14 steps (work ONLY inside your worktree)
1. Cherry-pick both commits onto your worktree HEAD (your worktree is off dfcca31). Resolve any conflict with
   current ExpertStore.cpp conservatively; flag-off behaviour must be untouched. Do not git commit until done —
   cherry-pick creates commits; that's OK for this task, but do not push.
2. Add a local copy of spec 45's bench harness in your worktree (copy
   ~/coding/kaplumba/spec/ideas-25tps/45-multiturn-cache-carryover/bench/carry.py into ./bench/ and edit the copy).
   Configure it for the **10.7 GB config**: production ENGINE_ENV from ~/.kaplumba/bin/splash-chat,
   `--expert-memory 4950M`, shared pool (no SPLASH_EXPERT_SLOTS_BY_LAYER), --ple-memory 25165824,
   max-context 16384, kv int8, state fp32, 4 turns, sampled. Config arms: `base` (flags off) and
   `protect` with SPLASH_PREFILL_PROTECT_DECODE=N (try N=16 first). Keep SPLASH_TURN_STATS=1 for measurement.
3. Run R0 through gpujob (all model work goes through gpujob.py, one at a time), at least one full 4-turn
   sampled repetition per arm (more if time allows). Write `./out/R0-verdict.md`:
   per-turn kept-hit and tg/s for 1-16 / 17-64 / 65+, TTFT, phys_footprint, and a KILL / KEEP verdict
   against the 1-point gate. Label numbers MEASURED / DERIVED.
4. Verify greedy identity on/off with a short 4-turn greedy run if time allows.

## Hard rules
- Only your worktree; no installed binaries; model files read-only. No git add/commit except cherry-pick's own commits.
- No quantisation change, KV quantisation, quality loss, memory increase, new hardware ideas.
- Do not touch ExpertStore.cpp in any other worktree (Phase 1 has its own copy).
- Finish with a short summary: commits cherry-picked, conflict resolutions, R0 numbers, verdict, files changed.
