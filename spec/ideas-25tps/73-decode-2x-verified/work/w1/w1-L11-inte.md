# w1-L11-inte — L11 expert-aware tree shaping, integrator stance

**What blocks this lens in the shipped stack (source, read-only).** There is no tree to shape: each lane's
verify decision is a single scalar `verify_rows[lane]` = a prefix length
(`draft_verify_rows`, `runtime/metal/kernels/decode/sampling.metal:1537-1610`; one uint per lane at 1608-1609).
The 16 candidates per position (`SPLASH_DRAFT_CANDIDATES=16`, `runtime/metal/abi/ExecutionGeometry.h:46`;
`DraftSelector.hpp:64-70`) are scored, the chain token is chosen, and candidates 2..16 are discarded before
verification. The row allocator's objective is already the right shape — `expected / params.cost[total+i+1]`
(`sampling.metal:1594-1604`) — but its cost is a *scalar in the number of rows*, learned from wall time
(`VerifyBudget.hpp:18-24`), so it cannot tell a resident node from a missing one. Sampled width is capped at
4 rows (`VerifyBudget.hpp:77`). So L11 needs (a) more nodes to exist (L10) and (b) the cost term to become
per-node (this report's main idea); it cannot pay off standalone at today's byte budget.

Measured fact I derived from the saved trace (command run this session, labelled MEASURED): replaying
`69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl` (28,416 route records; `inverse != 4294967295` =
resident, `kNoSlot` per `ExpertStore.cpp:286`) gives resident fraction of routed experts by verify row:
row0 1.000, row1 0.865, row2 0.458, row3 0.253, row4 0.169, row5 0.106, row6 0.069, row7 0.046;
mean *new* misses when adding rows 1..7 are 1.35, 4.86, 5.18, 4.83, 4.61, 4.34, 3.95 per (layer, cycle).
Caveat: `inverse` is a routing-time snapshot (row 0 is always admitted), so these are bounds, not the
shipped 52.0% console hit (`FACTS.md:14`); the two were not reconciled offline.

### IDEA cache-priced verify width (per-node miss cost in the existing greedy allocator)
- lens / stance: L11 × L14 (width from cache state) and L01 (replacement); integrator pair — this is the
  mechanism that converts a replacement/hit-rate improvement into committed tokens, which today it cannot do.
- mechanism: Extend `ops::VerifyRowsModel` (`DraftSelector.hpp:44-55`) with a per-(lane, position) expected
  marginal miss cost, derived from `ExpertStore`'s slot table (`slot[expert] != kNoSlot`,
  `ExpertStore.cpp:286,902`) at plan time. In `draft_verify_rows` replace `params.cost[total + i + 1]`
  (`sampling.metal:1599`) with `cost[total] + sum(marginal_miss_cost of the chosen nodes)`, keeping the greedy
  `expected/cost` argmax at 1594-1604 and the cap at 1595/1598. `VerifyBudget::observe` (`VerifyBudget.hpp:154`)
  can keep its wall-time cost fit for G, but labels must also record the miss count so the per-node price is
  learnable. No tree, no new kernels: the node set stays the prefix; only its price changes.
- exact because: the row count stays a function of draft confidences plus arena state fixed before the cycle's
  target check — the same stopping-time argument already used for `sequentialRows`
  (`VerifyBudget.hpp:125-135`). The acceptance loop and the per-node `q` are untouched
  (`sampling.metal:1649-1672`), and verifying any prefix is exact under rejection sampling
  (`VerifyBudget.hpp:44-46`). No target output or current-cycle random draw feeds the choice.
- memory delta: ~7 floats/lane in `VerifyRowsParams` plus a small cost table (<64 KB of command uniforms), and
  a few KB of counters in `VerifyBudget`; effect on the 10.7 GB total ≈ 0. No weights, arenas or page cache touched.
- gain arithmetic: (1) Hard τ ceiling: all-rows τ=2.38 vs base 2.055 (`FACTS.md:23-29`) gives at most +16%
  tok/s if bytes stay flat → ~14.1 tok/s (DERIVED). (2) The real constraint is the byte budget: at BASE
  B=971 MB/cycle, τ=2.055, wall=168.2 ms (`FACTS.md:12-15`), the frame
  `wall = 32.73 + B(1-0.301)/4.84` (`FACTS.md:131`) allows only Δwall=8.4 ms for +5% τ, i.e. ΔB≈58 MB/cycle
  = 6.0% of B; +10% τ allows ≈117 MB/cycle (DERIVED, command output this session). One added row at 50%
  miss costs 10×48×0.5×2.405 ≈ 577 MB/cycle (`FACTS.md:66-70`) — 10× over budget. So a priced row only pays
  when ~95%+ of its experts are already resident; the saved trace shows only row1 clears that (86.5%, still
  short). Standalone gain therefore +2-5% tok/s (GUESS). (3) The multiplier: D30's +5 pt hit produced ~0
  tok/s (`FACTS.md:26`) because hit only reduced bytes; with priced rows it also lowers the price of a row,
  so τ rises. At Belady's 74.2% hit the frame gives 19.0 tok/s (`FACTS.md:37,143`); +12% τ at unchanged
  bytes/cycle gives ~21.3 tok/s (DERIVED). This is the pair: L01 buys the hits, L11 cashes them as τ.
- dead-list check: closest kills are "all-row verify: 2× cycle for +0.45 τ" (`w0-F8a-b.md:35`) and
  "free-rider branches +1-5%, cannot reach 25" (`w0-F8a-b.md:42`, `w0-F8e-c.md:24`). Changed condition: those
  priced every row identically (`cost[R]`, `sampling.metal:1599`); here only rows whose experts are resident
  get added, so the byte term that killed them is the term being minimised. No rule is bent.
- cheapest offline test: replay `routes.jsonl` with the greedy allocation above: build each row's resident
  set from `inverse`, price candidates by incremental union misses, and take E[accepted] at each position from
  `~/.kaplumba/data/draft-proofreader/draft_reference.bin` (3,154 cycles × 7 positions × 16 candidates with q,
  `FACTS.md:104-105`); report τ and MB/cycle for scalar-cost vs miss-cost. Sabotage: feed `cost[R]` unchanged —
  the τ delta must vanish. Use the routing-time `inverse` caveat above when interpreting.
- confidence: med that the mechanism works as specified; low that it exceeds +5% at 10.7 GB. Reason: the
  allocation kernel already optimises E[accepted]/cost, so this is a small, testable edit, but the measured
  58 MB/cycle budget is unforgiving.

### IDEA one position-1 sibling node, admitted only if its incremental miss cost fits the budget
- lens / stance: L11 × L10 (multi-candidate verify, explicitly allowed by `spec.md:20`); integrator pair —
  L10 supplies the tree node, L11 decides whether it is affordable.
- mechanism: Surface one extra candidate at position 1 from the 16 already scored per position
  (`DraftSelector.hpp:64-70`): write that candidate's id and its own `q` into verify row `R+1`, and keep the
  existing per-row acceptance (`sampling.metal:1649-1665` looks up q by token from `draft_ids/draft_probs`).
  Admit the node only when `E[accepted gain from this node] / Δ(union miss bytes)` exceeds the best value in
  the current greedy row allocation (`sampling.metal:1594-1604`), where Δ is computed against the union of
  already-selected nodes' resident sets (reuse the `inverse` data structure). Position 1 is chosen because it
  is the shallowest node and the cheapest in the saved trace (1.35 new misses vs 4-5 for rows 2-7, MEASURED
  above). Rows 5-8 of the 8-row scratch (`Model.hpp:605`) are free capacity at the sampled cap of 4
  (`VerifyBudget.hpp:77`), so no arena growth.
- exact because: speculative sampling is exact for any proposal distribution and any verified node set
  provided each node is accepted with its own q (`sampling.metal:1661-1665`, `FACTS.md:77`); spec 73 permits
  multi-candidate verify (`spec.md:20`), and the 70-T7 offline bound already computes exact multi-candidate τ
  from the same dataset (`work/w0/w0-F10-c.md:24`). Node choice uses only draft scores + arena state + the history-based
  cost model, never target outputs or current draws.
- memory delta: +0 bytes steady (reuses rows 5-8 of the existing 8-row verify scratch, `Model.hpp:605`); a
  few bytes of uniforms for the extra candidate's id/q. Page cache, arena and drafter unchanged.
- gain arithmetic: τ gain from a two-branch verify is +5-8% (`spec/splash-25tps-research-r2/report.md:33-37`,
  cited in `w0-F8e-b.md:56`), i.e. τ 2.055 → ~2.18 (GUESS, different config). Budget for +5% τ is ~58 MB/cycle
  (DERIVED above). A sibling whose experts are, say, 90% already in the union costs ~115 MB/cycle
  (DERIVED: 480 routes × 0.10 × 2.405 MB), which is 2× the budget → net negative. The idea only pays if
  union overlap for the sibling is ≥95%: at 90% overlap and +8% τ it is still ~12% over budget. So gain is
  +0 to +4% tok/s at BASE (GUESS), and becomes positive once a byte-side lever (L04 lossless on-SSD recoding
  or L30 co-activation layout) halves bytes per miss — that is the true multiply: shaping picks the cheap
  node, recoding/layout makes it cheap enough. With bytes per miss halved and τ +8%: MB/token moves from
  472.6 to about 472.6×1.05/2.22 ≈ 447 → ~12.8 tok/s (DERIVED, frame from `FACTS.md:131`).
- dead-list check: killed three times — "two-branch tree verify: union bytes +30% ⇒ 143 ms cycle, ~16 tok/s"
  (`w0-F8e-b.md:56`, `splash-25tps-research-r2/report.md:33-37`), "D15 sibling branches: 21.8→45.5 distinct
  experts (2.09×), τ saturated ~1.10×, +0.5-0.6 GB/cycle" (`w0-F8d-c.md:25`, `SIXTY_LOG.md:135-141`), and
  "tree/sibling: cycles 112→237 ms, 93→259 MB/emitted token" (`w0-F8c-c.md:5`). Changed conditions, with
  numbers: (i) spec 73 explicitly allows multi-candidate verify (`spec.md:20`) where 67/70 did not
  (`w0-F8c-c.md:83`); (ii) all three kills priced *unconditional* siblings; here a node is admitted only if its
  incremental union-miss bytes fit the 58 MB/cycle budget derived above, so the 2.09× union blow-up cannot
  occur; (iii) if the byte-side lever is absent the idea fails its own test and should be dropped.
- cheapest offline test: reuse `70-T7 multicand_bound.py` (`~/.kaplumba/dev/wt-70-t7/bench/multicand_bound.py`,
  29 KB, present) for exact multi-candidate τ on `draft_reference.bin`, and join it with `routes.jsonl` union
  misses at position 1 to get MB/cycle for "no sibling", "unconditional sibling" (must reproduce the +30% /
  2.09× kill) and "budget-gated sibling". Sabotage: disable the budget gate; the kill numbers must reappear.
- confidence: low. Reason: the kill reproduces quantitatively at 10.7 GB; survival depends on a byte-side
  lever landing first.

### IDEA residency-enriched proposals to populate the cheap-node pool (enabler, hard kill test)
- lens / stance: L11 × L12 (cache-aware proposal distribution); integrator pair — L12 makes cheap nodes
  common, L11 is what converts them into extra committed tokens. Neither alone pays: L12 alone loses τ if the
  reweighted proposal is worse, L11 alone has too few resident candidates at 52% hit (`FACTS.md:14`).
- mechanism: In the draft selector's candidate scoring (`DraftSelector.hpp:64-70`), add a bias toward tokens
  whose top-10 routed experts are currently resident, using a compact per-(layer,expert) residency bitmap built
  from the same `ExpertStore` slot table already read by idea 1 (512 bits × 48 layers ≈ 3 KB). The proposed
  token is drawn from the *actually used, filtered* distribution and that distribution is written as q for
  verification (`sampling.metal:1661-1665`; `matchSampler` at `DraftSelector.hpp:73-77` is the existing example
  of keeping q consistent). No drafter weights change, so the "no retraining" rule (`spec.md:19`) holds.
- exact because: rejection sampling accepts with `u·q < p` using the q actually sampled
  (`sampling.metal:1665`), so any q — including one biased by cache state — yields the target distribution;
  the bonus row still only fires if all candidates are accepted (`FACTS.md:77`). Cache state is fixed before
  the cycle, so the bias is not a function of the current target check.
- memory delta: ~3 KB for the bitmap, plus an optional small token→expert-hotness table that must be carved
  out of existing resident scratch (<1 MB) to keep the 10.7 GB total; no change to expert arena or page cache.
- gain arithmetic: enabler only — its payoff is the τ of ideas 1 and 2 applied to a larger pool of ≥95%-resident
  nodes. Hard gate from an earlier study: resident-only drafting needs ≥80% of routed experts resident
  (`splash-25tps-research-r2/report.md:31`), while this config is at 52.0% (`FACTS.md:14`) and the saved trace
  shows rows 2-7 at 46%→4.6% (MEASURED above). Therefore expected standalone gain ≈ 0 tok/s at 10.7 GB
  (GUESS); it becomes live only if the arena hit rate first rises (L01/Belady 74.2%, `FACTS.md:37`).
- dead-list check: closest is "resident-only drafting ~20.7 tok/s, not enough alone"
  (`splash-25tps-research-r2/report.md:42`, not a kill but rated insufficient), and "Markov expert predictor:
  79% recall only at 128 candidates" (`README.md:28`). Changed condition: this does not predict experts or
  replace the drafter; it only reweights the existing 16-candidate q, and it is gated on the ≥80% residency
  test. If that test fails at 10.7 GB, drop it — no rule bend claimed.
- cheapest offline test: from `routes.jsonl`, compute for each block the best-case resident fraction among
  candidate expert sets that actually occur (use `inverse`); if ≥95%-resident sets are <1% of candidates, kill
  immediately. Otherwise compute exact τ with `multicand_bound.py` under the reweighted q from
  `draft_reference.bin`. Sabotage: use uniform q; the residency advantage must disappear.
- confidence: low. Reason: the 52%-hit / 4.6%-deep-row residency numbers make a rich cheap-node pool unlikely
  at this memory cap.
