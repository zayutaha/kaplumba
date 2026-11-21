# w1-L42-lite — L42 literature: multi-turn / temporal-locality expert reuse

Read-only. No web used (stance forbids it): paper/engine mechanisms are recalled from knowledge, **no paper's
claimed speedup enters the arithmetic** — every number is from `FACTS.md` with `path:line`, or labelled
DERIVED/GUESS.

**Verdict: 0 literature ideas are both new here and material.** The named cross-request / temporal-locality works
all reduce to mechanisms this repo has shipped, measured dead, or bounded far below 24.4. I record **one** idea only
to give the literature its named-work mapping (ProMoE cross-request preloading); it duplicates the integrator's
L42 proposal, is exact and unbuilt, but is bounded at ≈+0.2 tok/s. Do not count it toward the 2x gap.

## Why the whole family is capped below 24.4 (frame bound, DERIVED on FACTS)

- Target 24.4 tok/s = 41.0 ms/token = **≤185 MB/token** (`FACTS.md:32-33`); today 472.6 MB/token (`FACTS.md:14`).
- *Every* hit-rate paper is capped by the offline optimum: Belady @2362 = 74.2% hit → ≈254 MB/token → **19.0–19.7
  tok/s** (`FACTS.md:36-38,143`). No online policy can beat its own offline oracle, so SwapMoE/ProMoE/Fiddler/
  MoE-Infinity "insofar as they improve hit rate" cannot reach 24.4 — 5 tok/s short before implementation cost.
- The realisable cross-turn slice is smaller still: L07-phys proves even a *perfect* first-64-token prefetch of every
  reply → 14.15 tok/s; the real carry-over +1.5–5 pt hit → **+0.08…+0.20 tok/s**, live 45(a) = −0.15
  (`w1-L07-phys.md:38-46,49-57,95-97`). L42-inte's restore variant = ~+1.4–2.0% (`w1-L42-inte.md:17`).
- The enabling premise of "use the idle turn" is false in the measured workload: the 3.3–4.1 s turn gaps are
  **prefill**, which itself claims arena slots (`w1-L42-inte.md:6`; `45-multiturn-cache-carryover/spec.md:5-7`).
  There is no free user-think SSD window to fill.
- The whole-turn working set is 12.2–13.2k distinct pairs ≈29–32 GB vs 2362 slots/4.97 GB and ≈3.7–3.9 GB Cached
  Files (`w1-L42-inte.md:7`; `FACTS.md:17,53,70`). Cross-turn reuse (73–94%) is real in routing but mostly
  uncapturable by either RAM level.
- Conclusion: time locality only moves bytes between the hit/miss columns. It cannot deliver the required ÷2.56
  bytes/token cut, nor touch the binding levers h, R, f (`FACTS.md:144-147`).

## Survey — named works, method, exact?, new here?

| Work (recalled; no full text on disk) | Method | Exact as used? | Status at 10.7 GB here |
|---|---|---|---|
| **SwapMoE** (2024) — virtual expert swapping, small hot set kept resident across requests by activation frequency/recency | temporal locality of expert use | yes (residency only) | = D27 "persist hot set" KILL (`SIXTY_SHORTLIST.md:123`; `SIXTY_LOG.md:249-255`) + hot-pin/history kills (`FACTS.md:115`; `README.md:14`). Hot set doesn't generalise: prefill-hot ≠ decode-hot, −7.5 pt in sim (`w1-L07-phys.md:66`) |
| **ProMoE** (ATC'25) — proactive next-layer caching **and cross-request preloading** | prefetch | yes (prefetch only) | next-layer lookahead ships (`FACTS.md:80`); idle-turn-prefetch KILL (`README.md:14`; `14-idle-turn-prefetch/spec.md:1-10`); D30 hit +5 pt, tok/s flat (`FACTS.md:26`). Only the bounded restore variant below is unbuilt |
| **MoE-Infinity** (VLDB'24) — expert cache with gate-signature predictor across requests | predictive cache | yes if all kept | = arena + read-ahead; prediction/prefetch family dead 05/09/11/14/36/38/39/46 (`FACTS.md:114`); training segment-parallel is batching (non-goal `spec.md:28`) |
| **Fiddler** (ATC'24) — cross-request expert cache + CPU/GPU orchestration | prefetch + overlap | yes | CPU experts dead (P15/P16, `SIXTY_SHORTLIST.md:124`); overlap h unmeasured, ceiling h=1 → 14.7 tok/s (`FACTS.md:138`) |
| **ExpertFlow** (2024) — activation prediction + token routing co-scheduling | predictor | yes (prefetch only) | co-activation kept +0.6 pt only; predictors dead (`w1-L35-lite.md:23`) |
| **MoE-Lightning** (PPoPP'24) — profile activation, prefetch into expert buffer | prefetch/pipeline | yes | = arena + depth-1 lookahead, shipped (`FACTS.md:10,80`); deeper = −8% live (`w1-L35-lite.md:27`) |
| **Mockingjay / Hawkeye / LRFU reuse-distance replacement** (ISCA'20 / MICRO'20 / older) — evict by predicted reuse distance | replacement | yes | reuse-distance EWMA killed in spec 37 (`37-cache-hit-rate/spec.md:20`); Hawkeye +0.5 pt, LRFU sim −8 pt but live +1.1 at 11.46 GB, all at/below Belady 19.7 (`FACTS.md:90-95,115`) |
| **Prompt-lookup / retrieval drafting (PLD), cross-turn draft-tree reuse** | speculative proposal | yes (accept rule re-scores any q) | prompt-lookup codrafter KILLED — copied token right ~45% vs drafter 90% (`README.md:9`); stale cross-turn drafts are a worse q with no new mechanism |
| **SGLang RadixAttention / prefix-cache reuse across turns** | KV prefix reuse | yes | prefill, not decode expert reuse; already shipped (P13 persistent prefix, P04 document cache, `SIXTY_SHORTLIST.md:117-119`) |

No named work above has a distinct exact mechanism that is untried here *and* has a path to 24.4.

## The one literature-mapped, exact, unbuilt mechanism (documented, bounded)

### IDEA ProMoE-style cross-request preloading into the prefill gap (= L42-inte restore)
- lens / stance: L42 (multi-turn/time locality) / **literature** — named for ProMoE (ATC'25) cross-request preloading
  and MoE-Infinity background expert loading; identical mechanism to `w1-L42-inte.md:11-20`, included only so the
  literature's named work is on record for R3 de-duplication.
- mechanism: at reply end, snapshot a bounded top-K `(layer,expert)` hot set by router-weight mass (~8 KB metadata,
  context-independent). During the *next prompt's prefill* — after prefill's slot claims — `pread` the evicted hot
  keys into **free** arena slots only; cancel on new request, never evict a live slot. Engine hooks exist
  (`ExpertStore.cpp:3986-4015`, `Runtime.cpp:699-704`) and both read paths exist (cacheable `F_RDAHEAD` and
  non-cacheable `F_NOCACHE`, `WeightSource.cpp:89,96,120`). **Must use the non-cacheable fd** or Cached Files grow,
  which the spec forbids (`spec.md:32`; `FACTS.md:118`). Flag `SPLASH_IDLE_REFILL=1`, default off (unbuilt 70 T20).
- exact because: only residency changes; routing, verify rows, candidate sets, expert weights and the fixed combine
  order are untouched. The R0 protect flag was already greedy-byte-identical, and this flag is strictly weaker
  (never touches votes or live slots) (`w1-L42-inte.md:15`; `w1-L35-lite.md:50` — oMLX reduction-order warning does
  not transfer to Splash's fixed slot-order combine).
- memory delta: ~8 KB metadata; 0 arena growth (free slots only); 0 Cached Files growth if non-cacheable fd reaches
  the repack path. Total stays ≤10.7 GB (`FACTS.md:50-62`).
- gain arithmetic (DERIVED from `w1-L42-inte.md:17`): first-16 kept-hit deficit ≈20.3 pt on turns 2–4; 
  `0.203×409×2.405 = 200 MB/token saved` during first-16 tokens, which are 48/1377 = 3.49% of the run →
  ≈6.98 MB/token → 0.99 ms/token → **12.19 → 12.36 tok/s (+1.4%)**. Adding first-17–64 (+6.5 pt) → ~+1.9 ms →
  **12.44 tok/s (+2.0%)**. L07-phys's harder realisable bound is +0.08…+0.20 tok/s
  (`w1-L07-phys.md:49-57`). **≈2% of the +12.2 tok/s needed.** Optimistic: assumes the entire deficit is
  restore-recoverable and restore bytes cost 0 decode cycles.
- dead-list check: closest kills — `README.md:14` idea 14 "idle-turn-prefetch — KILLED, hot pins lose 7.5 pt"
  and `FACTS.md:115`, plus 14 spec's "reload top-frequency parts, keep through prefill"
  (`14-idle-turn-prefetch/spec.md:1-10`), 45(a) protect (live −0.15 tok/s, `w1-L07-phys.md:55-56`), D27
  (`SIXTY_LOG.md:249-255`). **Changed condition:** those were permanent hot pins / protect-only at steady-state hit;
  this is a bounded, time-limited restore into *free* slots motivated by a measured −6.9 pt cold-start gap
  (`w1-L42-inte.md:8`) that steady-state pin sims never targeted, and 45(b)/70 T20 was never built
  (`w1-L07-phys.md:68`). But 72 D23/D06 showed cache grow→shrinks each turn, so restore must be re-applied every
  boundary (`72-sixteen-live-tests/tasks.md:17,34-37`).
- cheapest offline test: stream `69…/t3/oracle/routes.jsonl` (592 cycles × 48 layers, `FACTS.md:101-103`), split the
  4 measured turns, replay residency with no-restore vs restore of top-K `(layer,expert)` by router mass at each
  boundary, K∈{500,1000,2362}; score first-16/64-cycle misses and steady miss. KILL if first-16 miss does not drop
  ≥5% or steady miss rises >1% (churn). **Data warning:** `inverse` is not a residency flag — NOSLOT == inactive
  routes exactly (`MoeTrace.hpp:152,161`; `w1-L42-inte.md:9`); reconstruct residency from the `selected` sequence.
  Also statically check that a non-cacheable fd can feed the repack path (`WeightSource.cpp:89-120`); if not, kill
  on the Cached Files rule. No model load.
- confidence: **low** — exactness and memory are trivial, but L07-phys bounds the payoff at ≤+0.2 tok/s, every
  pin-like policy has lost here, and the required non-cacheing read path is unconfirmed.

**No further literature ideas.** SwapMoE/MoE-Infinity/Fiddler/ExpertFlow/MoE-Lightning are already shipped or dead,
reuse-distance replacement is at its Belady cap, and cross-turn draft reuse is the killed prompt-lookup idea.
Proposing any of them as a 24.4 path would violate WORKER-RULES §7. For R6 the usable output is a negative
constraint: **assume ≤+0.2 tok/s (hard ceiling ~+2%) from the entire time-locality literature family.**
