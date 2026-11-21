# W1 L07 — Cross-turn refill / carry-over / think-time prefetch — stance: archaeologist

## Verdict

**0 ideas survive.** I read the cross-turn machinery in `wt-59-t4i` (HEAD dfcca31). Every mechanism in this lens is either (a) already ON in the shipped 12.19 tok/s baseline, (b) TTFT/state-only with no decode-byte effect, (c) not bit-exact, or (d) a predictor family already measured flat/killed. There is **no half-built expert-arena idle-refill flag to turn on** — spec 45(b) was never implemented. At 10.7 GB the smaller arena (2362 slots, `FACTS.md:53`; the 15 GB sims used 93 slots/layer × 48 = 4464, `FACTS.md:98,91`) and the page-cache L2 (`FACTS.md:10,17`) both *shrink* the marginal value of refilling the Metal arena; no changed condition revives any kill. See the physicist's closed bound in `w1-L07-phys.md` §C: even a *perfect* first-64-token carry-over = 14.15 tok/s, vs +12.21 needed.

## Archaeological inventory (source, HEAD dfcca31)

| Mechanism | Code | Gating state | What it actually does | At 10.7 GB |
|---|---|---|---|---|
| `SPLASH_IDLE_REPLAY` | `Engine.hpp:84-92`; `main.mm:220-221`; `Engine.cpp:2649-2650,2833+` | default `false` in code (`Engine.hpp:89`) but **ON in shipped launcher** (`splash-chat:37`) | Hidden **prefill-only** replay of a finished prompt+reply during idle; publishes KV/composite at last whole page so next turn resumes there; yields to an arriving request after ≤1 command (`Engine.hpp:88`), 600 s deadline (`Engine.cpp:22`). Exact: recomputed by real prefill, bit-identical to cold (`exact-end-resume.md:34-38`). | TTFT/state carry-over only; touches prefill-route residency, not the decode-route working set. Already on → no lever left. Decode gain = 0 by construction. |
| `SPLASH_KEEP_LANE` | `Engine.hpp:93-99`; `main.mm:222-223`; `Engine.cpp:2651-2747` | default `false` in code but **ON in shipped launcher** (`splash-chat:37`) | Keeps GDN cell / draft rings / context across turns; adopts on exact prefix match. | **Not bit-exact**: turn-2 logits differ ~0.16 median (≈100× rounding), first divergence at a near-tie (`keep-lane-drift.md:5-10,25-29`); decode-vs-prefill GDN kernels differ (`exact-end-resume.md:17-19`). Disqualified on exactness; TTFT-only anyway. |
| `SPLASH_TYPEAHEAD` | `splash-chat:70-71` (default "1"); `Engine.cpp:2659-2663,2729-2733`; `server/server.py:753-766` | **ON by default in launcher** | Prefill-only completion prefix / split-invariant path. | TTFT only; no decode-byte effect. |
| `SPLASH_PREFILL_CARRY_AHEAD` | `ExpertStore.cpp:452-464` | **default ON in code** (`!value \|\| *value != '0'`) | Long expert-major prefill commands keep their read-ahead groups and carry them into decode — the engine's *only* expert-arena cross-turn/prefill carry. | Already shipped at 10.7 GB. `SPLASH_PREFILL_DEEP_AHEAD` (`ExpertStore.cpp:465-473`) is OFF and is prefill-subset read-ahead (L08), not cross-turn. |
| `SPLASH_PREFILL_SLOT_MARGIN=8` | `RuntimeArenas.hpp:104-107`; `splash-chat:43` | **ON in launcher** (spec 42) | Reserves 8 slots margin around prefill rows to protect decode slots. | Already tuned/deployed at 10.7 GB (this is L08 mechanics; note 45(a)'s "protect decode" variant was the live-killed relative, below). |
| ColdScorePredictor (SCM1) | `ColdScorePredictor.hpp:13-45`; `ExpertStore.cpp:3835-3842` | **half-built, default OFF** — `load()` returns null unless `SPLASH_EXPERT_COLD_SCORE_CHECKPOINT` is set | Frozen epoch-13 ranker: per-expert max over 8 producer score rows, `alpha·max+bias`, softmax over eligible set, `p≥0.05`; nominates speculative expert reads for next demand block. No checkpoint `.bin` artifact found on disk (search of `~/.kaplumba` returned only `.cpp/.hpp` copies). | Dead predictor family: spec 38 KILLed precise prefetch (base 16.04 vs lr 15.53, `38/implementation_notes.md:42-63`); learned-prefetch reranker A/B flat (14.69 vs 14.64, overlapping, `learned-prefetch-bounded-ab.md:26-31`). |
| `SPLASH_TURN_RESTORE` (spec 45(b) idle arena restore) | — | **NOT PRESENT in source** | Would re-read the previous reply's evicted top experts during idle, cancel on new request. | Never built: `45/tasks.md:4` T3 unchecked; R0 died on process collision and T20 was gated off (`w0-F8b-b.md:10`). Nothing to turn on. |

## Key correction to FACTS.md

`FACTS.md:10` lists the shipped config but **omits `KEEP_LANE=1`, `IDLE_REPLAY=1`, `TYPEAHEAD=1` (`splash-chat:37,70-71`) and `PREFILL_SLOT_MARGIN=8` (`splash-chat:43`)**. The 12.19 tok/s BASELINE already includes cross-turn state carry-over. Consequences for the coordinator:

- No L07 flag can be "enabled" for new gain — the cross-turn state mechanisms are already on. R6 must not credit cross-turn state reuse as a new lever.
- Cross-turn carry's measured contribution is folded into the 81.85 ms/token baseline; it is not a stackable add-on.

## Dead-list check (for the record)

| Closest kill | Verdict | Number / reason | Source |
|---|---|---|---|
| 14 idle-turn-prefetch (hot-pin refill) | KILL | hot pins lose 7.5 hit pt in sim; prefill-hot ≠ decode-hot | `w0-F8a-a.md:20`; `17-cache-policy-simulator/implementation_notes.md:30` |
| 45(a) protect decode slots in prefill | KILL (live) | first-64 hit ≤2 pt, tok/s 8.65 vs 8.80 (−0.15, inside spread), TTFT +12.7%/+10.5% | `w0-F8b-b.md:9`; `45/implementation_notes.md:6-9` |
| 45(b) idle arena restore | PARTIAL, never built | no number; bounded ≤+0.2 tok/s even under perfect first-64 prefetch | `w0-F8b-b.md:10`; `w1-L07-phys.md:38-48` |
| 67 cluster (shadow routing / margin overprefetch / token-table / idle pins) | KILL | accuracy gate missed; +20% bytes flat; −7.5 hit pt | `w0-F8c-c.md:19` |
| 05/09/11/36/38/39/46, 72 D30 (prefetch/prediction) | KILL | hit +5 pt, tok/s flat; learned reranker 14.69 vs 14.64 | `FACTS.md:114`; `learned-prefetch-bounded-ab.md:26-31` |

Changed condition since these kills: **none that helps.** 10.7 GB has 2362 slots vs the 15 GB sims' 4464 (`FACTS.md:53,98,91`) plus a page-cache L2 (`FACTS.md:17`) — both reduce the value of shifting bytes into the arena during idle. The LRFU mechanism that makes prefill evict decode (`45/implementation_notes.md:8`: prefill claims vote=false → unscored → first victims) is unchanged and is exactly why idle prefetch of prefill-route experts cannot help decode hits.

## Final

No idea records. The only unbuilt expert-arena idle refill (45(b)) is bounded at **≤+0.2 tok/s** by `w1-L07-phys.md` §C even with perfect first-64-token prefetch, versus the +12.21 tok/s needed; every built cross-turn mechanism is either already on, TTFT-only, or non-exact. R6 should carry the negative constraint: **no L07 contribution to the 24.4 forecast**, and do not count `IDLE_REPLAY`/`KEEP_LANE`/`TYPEAHEAD` as unclaimed levers.
