# L21 — Router prediction with exact fallback (prefetch only) — stance: literature

## Literature survey (papers/engines → method → exactness → status here)

All methods below are EXACT in the required sense: prediction only *starts a read early*; a miss is served by
on-demand demand reads, so the expert set actually applied to the token is unchanged (greedy token-identical,
sampling distribution unchanged). None is new here in its mechanism — each maps to something shipped or killed.

| Paper / engine | Method | Exact? | Status at 10.7 GB here |
|---|---|---|---|
| **MoE-Infinity** (ASPLOS'24) | gate-signature predictor + expert cache for offloaded *training* | yes (all experts kept) | training, not decode; its cache+prefetch = our shipped arena + EARLY_AHEAD (FACTS.md:10) |
| **Pre-gated MoE** (ISCA'24) | compute gate from a few input channels early, route before full hidden state | **NO** — approximate gate can change routing | forbidden. Exact variant = run the full gate earlier = "early-submit", killed: ≤3 ms/cycle ceiling (`work/w0/w0-F8c-c.md:14`) |
| **Fiddler** (ATC'24) | prefetch experts, overlap CPU/GPU orchestration | yes | overlap is not the bottleneck: 72 D30 hit +5 pt, stage −9.3%, tok/s flat (`72-sixteen-live-tests/tasks.md:30-33`) |
| **ExpertFlow** (2024) | predict expert activation, route tokens for locality | yes (prefetch only) | co-activation kept as +0.6 pt only; predictors dead (`w0-F8a-a.md:100`) |
| **MoE-Lightning** (2024) | activation-aware prefetch into an expert buffer | yes | = arena + read-ahead, already shipped (FACTS.md:10) |
| **PowerInfer-2** (2024) | lightweight neuron/expert predictor, on-demand fallback | yes | predictor family dead: Markov 79% recall@128 (`README.md:28`); cold-score 24.3% recall / 64.6% precision, +1.84 GB unused prefetch (`w0-F8e-a.md:5`) |
| **ProMoE** (2025) | proactive next-layer expert caching | yes | 1-layer lookahead already ships (`FACTS.md:80`); depth>1 = −8% live, +11 MB/token (`w0-F8b-a.md:14`) |
| **Klotski** (2025) | fine-grained block-level offload + activation prediction | yes | = per-block/cache-policy family, all causal policies 0–0.5 pt (`w0-F8c-b.md:25`) |
| **EdgeMoE** (2023), **LLM-in-a-flash** (2024) | hot experts resident, stream rest from flash with prefetch | yes | arena + page-cache L2 already shipped (FACTS.md:10,88) |

**Structural verdict.** Every literature method works by *hiding latency*; none changes the exact byte set that
must be applied per token. The calibrated frame model (FACTS.md:128-149) bounds the entire latency-hiding family:
h=1 alone → 14.7 tok/s, h=1 + SSD 6.69 → 20.3, plus removing all 12.4% unused prefetch → 23.1
(FACTS.md:138-142). All are <24.4. So router prediction can at best contribute ~+2.5 tok/s (h lever) and
~+2.2 tok/s (f lever) — and measured live gains are ≈0. It cannot be the path to 24.4; it can only be a
stacked minor on top of byte-cutting levers.

Only two literature framings are not already literally tested, and both are bounded below:

### IDEA 1 — Proactive prefetch into the GPU-compute idle window (ProMoE / PowerInfer-2 "predict ahead")

- lens / stance: L21 / literature (ProMoE 2025 proactive caching; PowerInfer-2 2024 predictor).
- mechanism: The shipped 1-layer lookahead (`ExpertLookahead.hpp`, FACTS.md:80) uses the *current* cycle's
  resident partial output to start next-layer reads. Extend the horizon by one cycle: at the start of a cycle,
  feed the already-available DFlash candidate set (7 positions × 16 candidates, FACTS.md:74) through the
  router to predict which *next-cycle* experts will be demanded, and issue those reads into the window the
  engine currently leaves idle while GPU kernels run ("idle 22% of cycle is during GPU compute when no read
  is wanted", `work/w0/w0-F8e-a.md:23`). On a wrong prediction the demand read proceeds normally. No change
  to the arena or to the exact expert set.
- exact because: prediction only precedes a demand read; it never suppresses, reorders semantically, or
  substitutes an expert. Routing is computed with the real router weights on the real hidden state.
  Greedy tokens and the sampling distribution are unchanged by *when* a byte arrives.
- memory delta: 0 MB new resident (prefetch uses the existing 220 MB staging lane, FACTS.md:54); the only
  memory risk is page-cache growth, which the user forbids (spec 73:32).
- gain arithmetic: upper bound is the frame model's h lever, hide ALL of G=32.73 ms/cycle (FACTS.md:131):
  12.19 → 14.7 tok/s (FACTS.md:138), i.e. **+2.51 tok/s DERIVED**, ≤21% of the +12.21 needed. Realisable
  gain ≈0: DFlash shortlist widening "moves bytes earlier, does not remove them" at 59.9% actionable-byte
  recall (`w0-F8e-c.md:69`); D30 already showed hit +5 pt → tok/s flat (FACTS.md:26); depth>1 lookahead
  already slowed decode 8% (`w0-F8b-a.md:14`). GUESS: 0 to +2.5, most likely 0.
- dead-list check: closest = "deeper lookahead chain" (R05/46; `README.md:8,28`, `w0-F8b-a.md:14`) and
  "late-prediction rescue" (`w0-F8c-c.md:14`). Changed condition claimed: the calibrated frame model is new
  and newly identifies GPU-compute idle (22% of cycle) as the h target that older prefetch kills never aimed
  at — they targeted hit rate or host stage. This is a *framing* difference only, not a changed measurement;
  by rule 7 this should be treated as a re-proposal until proven otherwise.
- cheapest offline test: on `69…/t3/oracle/routes.jsonl` (FACTS.md:101), for each cycle take the 8×11 verified
  rows' routes as the "predicted" set and the next cycle's routes as truth. Compute (a) precision/recall of the
  prediction and (b) **new** cold bytes fetched minus bytes that would be demanded anyway and minus bytes that
  displace a resident expert (arena churn). Kill if predicted-extra bytes > ~0.02 × 971 MB/cycle or if the
  replaced-eviction count rises; the idea only lives if it adds ≈0 bytes/cycle while covering G. Sabotage:
  shuffle next-cycle routes → benefit must vanish.
- confidence: **low**. Every instance of this family has been measured flat or negative here (05/09/11/14/
  36/38/39/46, D30), the upper bound is +2.5 tok/s, and the new element is a framing not a mechanism.

### IDEA 2 — Page-cache-warming prefetch to raise f (EdgeMoE / LLM-in-a-flash software cache)

- lens / stance: L21 / literature (EdgeMoE 2023, LLM-in-a-flash 2024 — stream experts into a software cache).
- mechanism: READ_CACHE already routes expert reads through a cacheable F_RDAHEAD fd, making the OS page cache
  a de-facto L2 (f=0.301, +1.72 tok/s, FACTS.md:88,132). Instead of prefetching into the 2362-slot arena,
  *prefetch only into page cache*: issue `pread` of the router/DFlash-predicted next-cycle experts through the
  same fd, without admitting them to the arena. The goal is a higher page-cache-served fraction f at constant
  Cached Files (reuse pages that would be read anyway). Demand misses still go to the arena/SSD unchanged.
- exact because: identical to IDEA 1 — reads are speculative only; the applied expert set and order are fixed
  by the real router and verifier.
- memory delta: 0 MB arena; Cached Files must not rise above today's (FACTS.md:17, spec 73:32). Prefetch
  bytes that are never read again would grow Cached Files → automatic kill.
- gain arithmetic: wall_cycle = G + B(1−f)/R (FACTS.md:131). B = 472.6 × 2.055 = 971 MB/cycle
  (FACTS.md:14-15, DERIVED). At f=0.301: (971×0.699)/4.84 + 32.73 = 172.9 ms → 2.055/0.1729 = 11.9 tok/s
  (model approx of measured 12.19). At f=0.45: 143.1 ms → **14.36 tok/s, +2.2 DERIVED**. Required headroom
  only moves 392→499 MB/token (FACTS.md:144-145), still short of 24.4.
- dead-list check: closest = token-table prefetch (11; on 16.1–17.3/18.6–20.9 vs off 17.1–17.6/18.6–20.9,
  `README.md:15`) and "read-ahead as a byte reducer" (traffic +10.1%, 90.4% of prefetched bytes unused,
  `w0-F8e-b.md:13`). Changed condition: none — f=0.301 already includes the shipped READ_CACHE read-ahead,
  and the user explicitly refuses growing Cached Files. Treat as dead.
- cheapest offline test: replay routes.jsonl through a two-level (arena LRU 2362 + unbounded page cache)
  simulator; count reuse distance in bytes, not blocks. Kill unless >90% of prefetched bytes are re-demanded
  before eviction and Cached Files stays flat. Cheap, no model.
- confidence: **low** — cold-score-v1 already showed +1.84 GB unused prefetch and tok/s 9.4 vs 9.8
  (`w0-F8e-a.md:5`); adding page-cache prefetch repeats a measured kill.

## No third idea

Remaining literature methods (MoE-Infinity gate signatures, ExpertFlow activation prediction, Klotski block
management, Fiddler scheduling, Pre-gated MoE) are either already shipped, already measured dead, or
non-exact. The single clairvoyant number worth recording: perfect prefetch + Belady at **16 GB** =
24.68 tok/s greedy (`work/w0/w0-F8e-b.md:73`) — a ceiling above the 10.7 GB target but built on forbidden
memory and oracle routes, so not usable. L21 as a standalone path to 24.4 is dead by the frame model
(h=1+R6.69−12.4% = 23.1 < 24.4, FACTS.md:142).
