# 38 precise-prefetch-95 — ≥95% compute-ready expert hits at ≤170 MB/token total SSD reads
User directive 2026-11-15: get the cache to 95-100%. Do not stop at "eviction can't do it".
## The target, in numbers (measured inputs)
- Today: ~80% resident hit; 109 MB demand + 149 MB speculative per token = 258 MB/token; 54% of speculative bytes unused;
  43% of demand loads are correct-but-late predictions (ideas-25tps/35). SSD ceiling ~4.3-4.8 GB/s; GPU ~40 ms/cycle.
- Eviction alone caps at Belady 87.5% (ideas-25tps/37). Prefetch already reached 99.4% compute-ready hits on IQ2_XS
  (splash-expert-cache-99-research) but with too many bytes. So the problem is PREDICTION PRECISION + LEAD TIME.
- Budget for 25 tok/s: total reads ≤ ~170 MB/token, issued early enough to overlap GPU compute.
## Goal
Build a prefetch predictor + scheduler that gives ≥95% compute-ready hits with ≤170 MB/token total reads (demand+spec),
then prove tg/s live. Intermediate wins count: any config that cuts total MB/token by ≥15% at equal-or-better hits, or
raises compute-ready hits ≥5 pt at equal bytes, is kept if ABAB shows ≥+5%.
## Restrictions
Exact output (prefetch only changes timing/residency). Memory not up (predictor tables ≤ ~16 MB, counted). No KV changes.
One model process at a time; own worktree (~/.kaplumba/dev/wt-precise, branch agent/precise from agent/stack).
Do NOT touch ~/.kaplumba/dev/wt-latetrace (spec 36 agent) — read its branch/evidence when it lands, merge later.
## Requirements
R1 Capture: one recorded prod run (1024 sampled tok) with per-layer per-token FULL router scores (512) for all rows, selected
   experts, residency at decision time, and every speculative read (expert id, issue/arrive time, used or not). Bounded
   ring/file, env-gated, off by default. (Reuse spec 36's trace fields if already landed.)
R2 Offline predictor bake-off on R1 (+ any second capture), held-out: for layer L+1..L+d and next token(s), predict the
   expert set. Candidates: (a) existing lookahead router chain (current ship), (b) existing ColdScorePredictor (SCM1,
   ColdScorePredictor.hpp, disabled by default), (c) near-miss router-score EWMA per (layer,expert), (d) co-activation table
   (expert set at layer L → experts at L+1, top-16 correlates per expert), (e) token-conditioned (TokenExpertTable) for
   drafted tokens, (f) combinations with a confidence threshold. Report precision/recall/bytes per token at each depth.
R3 Offline schedule simulator: given predictions + confidence, a byte budget, measured SSD service model (4.3 GB/s, QD≥4)
   and measured GPU timing per layer, compute compute-ready hit %, MB/token, and projected cycle ms. Validate the simulator
   against R1's real run (must match measured hit % and MB/token within 5%). Sweep thresholds/budgets; find the frontier.
   Also feed the best predictor's scores into Belady-like eviction (SlotRecycler::setNextUse hook) and include that.
R4 Implement the best frontier point in the engine behind env flags.
R5 Greedy identity (2 prompts x 256 tok) + sabotage check; live ABAB ≥3 pairs 1024 sampled tok seed 42: tg/s, compute-ready
   hit %, MB/token, phys_footprint bytes.
R6 Keep if ABAB ≥ +5% with non-overlapping ranges; then default-on in agent/stack + deploy ~/.kaplumba/bin/stack/splash
   (backup) + launcher env (backup). If the 95%/170 MB target is not reached, report the measured frontier and the exact
   gap, and continue to the next-best design rather than stopping (iterate R2-R5 up to 3 rounds).
## Acceptance
Measured frontier table; live ABAB; deployed or a documented, numbers-backed reason per round.

## Amendment 2026-11-15 (user): combined goal
BOTH: (1) >=95% compute-ready hits (prefetch, low waste), AND (2) resident "kept" hit pushed toward Belady's 87.5%
(sim baseline LRU+batch-protection 76.7%) via a next-use predictor plugged into SlotRecycler::setNextUse. (2) cuts needed
bytes (~178 → ~115 MB/token at 87%), which is what lifts tg/s past ~25 toward 30-35. Report both metrics for every
candidate; R3 frontier is over (ready %, kept %, MB/token). Do not trade (2) away for (1).
