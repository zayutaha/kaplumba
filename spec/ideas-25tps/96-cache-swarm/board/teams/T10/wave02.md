# T10 wave 02 — ENGINE FEASIBILITY (5 parallel subagents, ids T10-w02-s1..s5)

All five experiments were scored with the official **full** `score2t.py` (no `--quick`);
primary = cross_S40_T30, today baseline 68.56, Belady bound 75.33. Every number below
is **MEASURED** from `board/leaderboard.jsonl` unless labelled DERIVED/GUESS.

## Best score this wave

**72.05 primary (+3.49)** — `T10-w02-s4` (`policies/T10-w02-s4-lru-arena-co.py`,
sha `7b06723f5c`, full run 12:35:05, gain +3.49, cross T20 67.79 / T40 75.63).
This ties the swarm-wide best (T02-w01-s4, +3.49) but is the **key feasibility result
of the wave**: it reaches the same score with the *engine's default arena rule*
(`ExpertCachePolicy::Lru`, `ExpertStore.hpp:146`) instead of the scorer's decayed-count
proxy. The +3.49 co-occurrence tier gain is therefore **portable to the shipping engine**
and not an artifact of the simulated arena. (An agent reported a higher *quick*-only
72.54 elsewhere on the board this wave — UNVERIFIED here, not a full run.)

Full-run leaderboard rows this wave (author | primary | gain | verdict):

| id | policy | primary | gain | verdict |
|---|---|---|---|---|
| T10-w02-s4 | lru-arena-co | **72.05** | **+3.49** | KEEP (feasibility: arena portability) |
| T10-w02-s3 | topk-co-tier (K=8) | 71.75 | +3.19 | KEEP (feasibility: bounded co-table) |
| T10-w02-s2 | learned-score-tier | 71.09 | +2.53 | KEEP (feasibility: engine's own score) |
| T10-w02-s5 | ghost-tier | 69.01 | +0.45 | KEEP (weak; ghost part is −1.47, DERIVED) |
| T10-w02-s1 | tier-lastuse | 68.54 | −0.02 | DEAD (neutral) |

## What was learned (engine feasibility)

- **Exclusive-tier plumbing already exists.** `WeightSource.cpp:79-91`
  (`SPLASH_WEIGHT_NOCACHE=1` → `fcntl(F_NOCACHE)`; default off uses `F_RDAHEAD`),
  `ExpertStore.hpp:31-34` (whole-page direct reads without the buffer cache) and
  `SlotFile.cpp:534` (`F_NOCACHE` on the arena fd) mean arena reads can bypass the page
  cache. The OS page cache can therefore hold **only** non-arena experts: an exclusive
  two-tier cache is achievable with no new footprint and no new hardware.
- **Tier placement primitive already exists.** `ExpertStore.cpp:2720-2745`
  `warmLimit()/warmCandidate()` issues `fcntl(F_RDADVISE)` on the three projections of
  depth-1 lookahead candidates past the prefetch limit — pages land in the page cache
  with **no arena slot, no staging place, no reader thread**; cap
  `SPLASH_EXPERT_WARM_CANDIDATES ≤ 64`. So a policy can *steer* which evicted experts
  are parked in the tier using an existing, timing-only, exact hook.
- **Purge is a real risk (DERIVED).** `MemoryGovernor.cpp:19-68` counts file-backed /
  purgeable pages; `F_RDADVISE` pages are kernel-purgeable under pressure. A steerable
  tier cannot *pin* pages — any spec must assume the OS may reclaim tier pages, which
  the scorer's fixed `T` does not model.
- **Eviction-time features are cheap and already present.** `SlotRecycler` keeps
  per-slot `lastLoad_`/MRU order (`SlotRecycler.cpp:197-201,309-323`), O(1) `setScore`
  (`SlotRecycler.hpp:140-143`) and one O(slots) allocation-free victim scan
  (`SlotRecycler.cpp:145-160`). `LearnedExpertScore.hpp:11-27,148-207` already computes
  15 per-(block,expert) features with builtin weights (`lines 54-66`). This is why s2's
  faithful online learned score costs ~nothing to deploy: the engine computes it anyway.
- **The co-occurrence winner can be shrunk.** s3 retained 91% of the +3.49 gain
  (71.75 vs 72.05) with a per-expert top-K=8 partner table: ~1.5 MiB vs ~48 MiB and
  O(k·K) vs an n×|sel| gather (DERIVED). A bounded per-key table fits the engine's per-key
  `State` shape (`ExpertLearnedScore.hpp:214-220`); a full 512×512 per-layer matrix does not.
- **Tier recency is structurally weak.** s1's per-layer last-use ordering is bit-equivalent
  to Today (68.54): because `run()` promotes a tier hit back to the arena *before*
  `observe` (`score2t.py:65`), a tier resident's last-use stamp is its last arena use,
  always older than its admission time (`last < tl`). Confirms the earlier global-recency
  dead end and shows that "true tier LRU" needs a separate tier-hit timestamp table
  (small, O(1) update) if it is to carry any signal.

## Dead ends (this wave)

- **T10-w02-s1 (68.54, −0.02)**: per-layer last-use tier victim key is a no-op under
  exclusive caching — the promotion-on-hit semantics erase the recency signal. Do not
  re-test recency as a tier key without also re-stamping on tier hits.
- **T10-w02-s5 ghost protection (net +0.45 but component −1.47, DERIVED)**: with the ghost
  flag removed this policy is exactly s1-from-w01 decay-freq = 70.48 (MEASURED), so
  protecting tier ghosts *costs* 1.47 points: ghosts are by construction the
  lowest-frequency evictees, so protecting them reserves slots for the least useful
  entries. Admission-time second chance (T01-w01-s4 +0.23) does **not** transfer to
  victim protection. Note also that engine ARC ghosts track arena slots, not the OS
  page-cache tier (`SlotRecycler.hpp:245-252`), so a second bounded set would be needed.
- No new hardware / no footprint growth / no model process was involved in any result.

## Next ideas (concrete, ranked)

1. **Ship path:** port `T10-w02-s2`'s learned-score tier ranking onto the engine's
   existing `setScore`/`lowestLearned` path (no new signal, no new allocation) and use
   `warmCandidate`/`F_RDADVISE` for tier placement. Combine with `T10-w02-s4`'s
   LRU-arena portability proof — that exact configuration is 72.05 with the real
   default arena.
2. **Close the co-table gap:** s3's next idea — recency-weighted fit (`DECAY≈0.99`)
   and K=16 — should recover part of the 0.30 pts lost to compression (71.75 → 72.05).
3. **Invert the ghost flag** in s5 (demote, not protect, recently tier-evicted
   low-frequency experts) and score against the 70.48 no-ghost control; tests the sign
   of the ghost effect directly.
4. **Model purge explicitly:** add a policy-side "tier residency" notion that prefers
   re-`F_RDADVISE`-ing (re-warming) experts whose pages would most likely have been
   purged, and quantify the cost of one extra `fcntl` per placement (DERIVED: one syscall
   per admitted expert, batched by 3 projections).
