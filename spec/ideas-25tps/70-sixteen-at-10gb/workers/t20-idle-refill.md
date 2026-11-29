# Assignment T20 (I3) — refill the expert cache while the user is typing

START. The R0 gate (spec 45: KILL if turn≥2 first-64 kept-hit is within 1 pt of steady state) is NOT met:
T14 measured a median −6.9 pt deficit (10/12 turns negative), i.e. a real cold-start gap to refill.
See wt-70-t14/out/R0-verdict.md and its coordinator addendum. What R0 DID kill is protect-only
(SPLASH_PREFILL_PROTECT_DECODE=16): ≤2 pt hit change, −0.15 tok/s inside spread. You are building the
ACTIVE refill half (variant b), not the protection half.

## Read first
- Spec 70 R14 / tasks.md T20 / plan.md "Additional ideas" I3.
- Spec 45 variant (b): spec.md:21 "idle restore: after a reply ends and before/at next request, re-read the
  last reply's top experts that were evicted"; tasks.md T3 (if R0 supports). Spec 45 has never built this.
- Code: ExpertStore.cpp:3986-4015 prefill-completion / lend-restore hook; T0 `SPLASH_TURN_STATS` (cherry-picked
  in T14) logs per-cycle routed/miss; Runtime.cpp:699-704 `restoreLentSlots()` is the existing "message arrived"
  boundary. Expert reads go through SsdReaders; idle time is between that completion and the next prefill.

## Steps (work ONLY inside your worktree, gated as above)
1. Cherry-pick the T14 commits (ce458c4, efcbb51) if needed for the turn stats, resolving conflicts conservatively.
2. Implement behind default-off `SPLASH_IDLE_REFILL=1`: remember a BOUNDED set of the last reply's most-used
   expert keys (fixed size, no context-length growth), and when a reply finishes, issue background reads of the
   evicted ones into free cache slots during idle time. Never evict a live slot, never grow memory, never touch
   the next prompt's planning. Give back immediately if a new message arrives (cancel outstanding refill reads).
3. Test: greedy-identical output on/off, TTFT turn 1 and follow-up not worse by >3%, footprint unchanged,
   and a sabotage that refills the WRONG experts must show no hit-rate gain (record the failure message).
4. ABAB ≥3 pairs, 4-turn sampled multi-turn chat at the 10.7 GB config through gpujob (copy/borrow spec 45's
   carry.py harness into your worktree). Report per-turn first-16 / first-64 hit and tg/s before/after.
5. Write ./out/I3-verdict.md with the table, TTFT, memory, and KEEP/KILL.

## Hard rules
- Only your worktree; no installed binaries/model changes; no quantisation/KV quantisation/quality loss;
  no memory increase, no Python in engine code, no new/external hardware ideas.
- Do not modify ExpertStore.cpp/SlotRecycler in another worktree; your worktree has its own copy.
- Do not git add/commit except cherry-picks. Finish with a short summary and the verdict.
