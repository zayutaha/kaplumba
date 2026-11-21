# w1-L40-lite — lens L40 (shipped flags that hurt at the smaller arena), stance: literature

Read: WORKER-RULES, LENSES, FACTS, spec.md, README, SIXTY_SHORTLIST, 72 tasks, `ExpertLookahead.hpp`,
`ExpertReadAhead.hpp`, `ExpertStore.cpp` (wt-59-t4i), `~/.kaplumba/bin/splash-chat`. No model, no build, no edits.

Framing from literature: the two shipped mechanisms named in L40 — read-ahead and 1-layer lookahead reuse — are
both *speculative I/O*. The 2023–2026 offloading literature agrees they only pay when (a) predictions are
accurate, (b) speculative reads are **admitted under a budget that protects the resident working set**, and
(c) the I/O overlaps fixed work. Our shipped config does (a) partly, and does **not** visibly do (b):
`SPLASH_EXPERT_READ_AHEAD=baseline` (`splash-chat:28`) with `PREFETCH_LIMIT=10`, `AHEAD_READERS=6`,
`EARLY_AHEAD=1` (`splash-chat:30-31`), while a `bounded:N` mode already exists but is off
(`ExpertReadAhead.hpp:12-18,42-55`). Speculative claims call `claim()` + `evict()` on the **same** arena as
demand (`ExpertStore.cpp:2660-2668`), with an `evicted_block`/`evicted_expert` trace field already emitted
(`ExpertStore.cpp:2684-2691`). The arena is 2362 slots at 10.7 GB (`FACTS.md:53`) vs the 15 GB config's 4464
(`FACTS.md:91`) — the prefetch-to-capacity ratio roughly doubles. That is the changed condition that makes a
literature-style admission bound worth re-testing.

### IDEA A — Bound speculative read-ahead so it cannot evict demand (MoE-Infinity / Fiddler admission control)
- lens / stance: L40 / literature. **MoE-Infinity** (VSys, USENIX ATC 2024): predict expert activations a few
  blocks ahead, prefetch into a **bounded** buffer, and cap in-flight prefetches so speculative blocks cannot
  push out the live working set. **Fiddler** (ASPLOS 2024): separate prefetch buffer from the resident expert
  cache, with priority admission that protects active experts. Both target exactly our failure mode.
- mechanism: keep `SPLASH_LOOKAHEAD_PARTIAL=1` but set `SPLASH_EXPERT_READ_AHEAD=bounded:N` (already parsed in
  `ExpertReadAhead.hpp:42-55`, off today at `splash-chat:28`) and/or lower `SPLASH_EXPERT_PREFETCH_LIMIT` 10→N
  and `SPLASH_LOOKAHEAD_DEEP_LIMIT` 8→0/2. Today depth-1 may name 10 experts + 8 deeper
  (`ExpertStore.cpp:2394-2408`), and each speculative `claim()` evicts an existing arena owner
  (`ExpertStore.cpp:2660-2668`). A bound caps speculative groups/cycle so a wrong prediction cannot displace a
  resident that the exact pass will demand this cycle. This is an interaction change, not a new predictor.
- exact because: read-ahead only changes which bytes arrive early; the exact pass still stages every routed
  expert (`ExpertStore.cpp:3446-3466`, demand-first ordering) and the provisional buffers are all rewritten
  before use (`ExpertLookahead.hpp:6-8`). No routing, verify-row, sampler, quantisation or layout change, so
  greedy tokens and the sampling distribution are untouched.
- memory delta: 0 MB (or negative — fewer speculative slots reserved); total stays ≤10.7 GB (`FACTS.md:50-62`).
- gain arithmetic: MEASURED unused prefetch = 80.78 GB = **12.4% of all reads** (`FACTS.md:13`); bytes/token
  472.6 (`FACTS.md:14`). Removing all of it ⇒ ~413.9 MB/token; via BASE-effective relation 14.76+0.142·B
  (`FACTS.md:24`) ⇒ 81.85→73.5 ms ⇒ **~13.6 tok/s** (DERIVED, upper bound). Frame model with h=0,R=4.84,f=0.30
  gives 13.2 tok/s for −12.4% bytes; with h=1 and 6.69 GB/s the same byte cut gives **23.1 tok/s**
  (`FACTS.md:141-142`) — so the byte saving alone is small; the real prize is preserving demand hits and not
  wasting the 6.69 GB/s ceiling. Hit-rate delta is GUESS until simulated (do not claim it).
- dead-list check: closest kills are 09 margin-aware overprefetch (added +20% bytes, no tg/s — `README.md:13`),
  05/11/14/36/38/39/46 prefetch-prediction and 72 D30 (`FACTS.md:114`, `72…/tasks.md:30-33`). D30's null was a
  PLE-gather prefetch whose +5 pt hit did not move tok/s because host stage is not the bottleneck; it did **not**
  test speculative *arena admission* at 2362 slots. 09 grew bytes; this cuts them. Re-proposal is conditioned on
  an offline sim showing demand-hit ↑ **and** bytes/token ↓ at 2362 slots.
- cheapest offline test: replay `69…/t3/oracle/routes.jsonl` (592 cycles × 48 layers, `inverse`=arena slot,
  `verify_rows` — `FACTS.md:100-103`) through an LRFU@2362 cache simulator, baseline read-ahead (10 + lookahead)
  vs `bounded:1/2/4`; report demand hit %, read bytes/token, unused-prefetch %. Cross-check with the shipped
  `SPLASH_EXPERT_SLOT_TRACE` `evicted_block`/`evicted_expert` fields (`ExpertStore.cpp:2684-2691`) to count
  speculative evictions of experts reused within the next cycle. No model load.
- confidence: med — mechanism is already in the binary and the literature fit is strong, but the upper-bound byte
  gain is small and the hit-rate effect is unmeasured.

### IDEA B — Confidence-gated lookahead reuse (Lookahead Decoding / SpecInfer confidence gating)
- lens / stance: L40 / literature. **Lookahead Decoding** (Fu et al., 2023/2024): keep a lookahead window of
  n-grams and only speculate with entries whose Jacobi iterations agree — speculative work is free only when
  its predictions are reliable. **SpecInfer** (Miao et al., ASPLOS 2024) and **Speculative Sampling**
  (Chen et al.; Leviathan et al., 2023): acceptance is exact for any proposal distribution, so you may freely
  reweight/gate which speculations you issue. **MoE-Lightning** (2024) similarly prefetches only high-gate-score
  experts. Here the "speculation" is the provisional next-layer route, and the cost is SSD bytes + evictions.
- mechanism: gate `appendLookahead` (`ExpertStore.cpp:2391-2409`) and/or `lookaheadReuseDown`
  (`ExpertLookahead.hpp:147-155`) on router confidence: per-row `weight_bits` already recorded in
  `routes.jsonl` (`FACTS.md:102`), and agreement between depth-1 and depth-2 opinions
  (`ExpertLookahead.hpp:20-30`). Low-confidence predictions are dropped from read-ahead (not from verification);
  the exact pass is unchanged. This is pure I/O gating, so it never rejects a token.
- exact because: every routed expert is still fetched and verified by the exact pass; gating only removes
  *speculative* early reads and the optional reuse of a provisional down-projection, which is already rewritten
  by the exact pass (`ExpertLookahead.hpp:6-8`). Nothing enters the sampling path, so the distribution is exact.
- memory delta: 0 MB; no new buffers, fewer speculative reservations.
- gain arithmetic: unused prefetch 80.78 GB = 12.4% of reads (`FACTS.md:13`, MEASURED). If gating removes half
  of the unused share (−6.2% bytes ⇒ ~443.5 MB/token), 14.76+0.142·443.5 ⇒ 77.8 ms ⇒ **~12.85 tok/s** alone
  (DERIVED, small). Gating precision and any hit-rate effect are GUESS until measured offline; the gain is only
  meaningful combined with keeping the SSD busy at 6.69 GB/s and hiding fixed work (`FACTS.md:136-147`).
- dead-list check: closest kills are "deeper lookahead chain" (`FACTS.md:115`), "speculative admission isolation
  −3 to −13.5% τ" (`README.md:36`) and D17 "P(all accepted) 3.5–7.2% < 25%"
  (`SIXTY_SHORTLIST.md:127-128`). Those changed τ or admitted speculative *tokens* into verification; this
  changes **only prefetch bytes** and leaves τ and verification untouched, so the old kills do not transfer.
  Needs offline precision/recall numbers to survive.
- cheapest offline test: from `routes.jsonl`, for each block compare depth-1 predicted expert set against the
  next block's exact `selected` set, stratified by `weight_bits`; measure precision, wasted prefetch bytes, and
  whether dropping low-confidence predictions lowers the demand hit rate in an LRFU@2362 sim. Threshold sweep is
  pure Python on the saved trace; no model.
- confidence: low-med — exactness is airtight and the literature precedent is strong, but the byte saving is
  bounded by 12.4% and the prediction-precision number does not exist on disk yet.

## Not proposed (kept out of lens)
L35/L36-style cache-aware proposal reweighting (SpecInfer/Speculative Sampling) changes q and belongs to L12, not
L40; ExpertFlow's token regrouping and Klotski's expert-aware micro-batching change reduction/batch order and are
not obviously bit-exact for a single-user sampled stream. No new-hardware or quality-losing idea is included.
