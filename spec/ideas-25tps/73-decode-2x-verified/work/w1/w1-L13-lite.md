# L13 — literature report (w1-L13-lite)

Scope: exact methods from papers/engines for **bytes spent on rows that end up rejected**
(ordering, lazy rows, two-phase verify). Read-only; every number is cited.

## Literature verdict up front
The published methods in this family — SpecInfer's performance-aware draft tree, Sequoia's
optimal speculation tree, SpecDec++ / adaptive-speculation-length, Medusa / EAGLE-2 dynamic
trees, and tree-attention "verify all nodes in one pass" — are all **already implemented here in
substance** by `model::VerifyBudget` (dev source `DEVELOPMENT.md:1948-1949`, `VerifyBudget.cpp:213-216,
242-268`), which picks verify rows by E[accepted]/cost with an online logistic acceptance model
and a measured wall-time cost line. What the literature adds that is genuinely new is a *cost
definition* (marginal expert-union bytes instead of a global time fit) and a *reuse rule* (keep a
later row's already-read experts when an earlier row rejects). Both are exact in principle, but
the first is bounded to ~+1.7% by the existing wavefront kill and the second duplicates a dead
"free-rider branches" kill. **No literature method in this lens closes a 12 tok/s gap.**

---

### IDEA L13-L1 — Sequoia/SpecInfer cost-aware row ORDER using marginal expert-union bytes
- lens / stance: L13 / literature (SpecInfer, Miao et al. 2023 "performance-aware speculative
  tree construction"; Sequoia, Chen et al. 2024 "optimal speculation tree under a fixed verification
  budget"; SpecDec++, Huang et al. 2024 "dynamic speculation length"). Papers known from training;
  no web used.
- mechanism: Keep the shipped `draft_verify_rows` selector but replace its global wall-time cost
  line (`VerifyBudget.cpp:169-205`, a least-squares `a+b·rows` over the last ~30 cycles) with the
  *marginal* union cost of each candidate row, computed from the router output that 1-layer
  lookahead already has (`FACTS.md:80`). Order candidate rows by (survival / marginal-union-bytes)
  so the sequential stop-at-first-rejection spends the fewest bytes. The union read path
  (`FACTS.md:79`) stays; only which rows are admitted and in what order changes.
- exact because: Speculative sampling is exact for **any** proposal q provided the acceptance test
  uses that same q (`FACTS.md:77`: single-candidate `u·q < p`, residual resampling). Reordering /
  pruning the verified subset only changes q; the target p at the final norm is still computed for
  every admitted row and the standard test still decides. Greedy keeps the longest matching prefix;
  sampled keeps the exact distribution. Caveat already documented: `DEVELOPMENT.md:1984-1986` —
  under the current budget the same greedy seed can give different text run-to-run (sampled stays
  distribution-exact); this idea inherits that, it does not worsen it.
- memory delta: 0 MB (router output already resident; a small CPU score table only).
- gain arithmetic: FACTS.md:15 — 971 MB/cycle, τ=2.055, 80.5% acceptance, ~2.3 verify rows;
  FACTS.md:14 — 472.6 MB/token. Oracle pool: keeping only rows up to the first rejection removes
  ~15% of the per-layer union (MEASURED union marginals in `w1-L13-cont.md:35-38`: union(k=1..4)
  = 11.00/17.22/22.92/28.03; mean active rows ≈2.97 there). Demand reads are 267.26 GB of 650.76
  (FACTS.md:13), so ≤5.3% of all reads (DERIVED). Frame `wall = G + B(1−f)/R`, G=32.73, f=0.30,
  R=4.84 (FACTS.md:131): B −5.3% → 165.7 ms/cycle → **12.40 tok/s, +1.7% (DERIVED)**. The
  dedicated live kill already caps the whole mechanism at 0.4–1.9 ms/cycle, ≤6%
  (`ideas-25tps/README.md:17` wavefront-verify; `w0/w0-F8c-a.md:13`). Needed: +100%. **Cannot decide 2x.**
- dead-list check: closest kills — "wavefront verify" (`ideas-25tps/README.md:17`, reads shared per
  layer so a rejected guess can't cancel them) and "cost model / cost-min width"
  (`70-sixteen-at-10gb/ideas/SIXTY_SHORTLIST.md:127-132`, D13/D28). Changed condition claimed: the
  shipped cost is a global *time* fit, not a per-row *union-byte* marginal from `routes.jsonl`.
  This is new data, but the shared-read kill is about the read path, not the cost estimate, so it
  still applies — the kill is NOT invalidated by the changed condition.
- cheapest offline test: on `69…/t3/oracle/routes.jsonl`, per cycle×layer compute
  |union(active rows)| − |union(rows up to first rejection)|; sum × 2.405 MB/read (FACTS.md:70).
  If skippable bytes <5% of demand bytes, kill by construction. No model load. (The contrarian
  agent's partial version of this measurement is in `w1-L13-cont.md:35-38`.)
- confidence: **low** — exact, and the cost refinement is novel here, but the mechanism ceiling
  (~1.7%) is an order of magnitude below the required +100%, and a prior live kill already covers it.

### IDEA L13-L2 — Tree-attention residual reuse of already-read rejected rows (Medusa/EAGLE/SpecInfer "acceptance path")
- lens / stance: L13 / literature (Medusa, Cai et al. 2023 "typical acceptance"; EAGLE/EAGLE-2,
  Li et al. 2024-25 dynamic draft trees; SpecInfer/Miao et al. 2023 tree attention; multidraft
  residual resampling / "recycle rejected drafts"). Papers known from training; no web used.
- mechanism: When a candidate at position i is rejected, the sample from the residual (p−q)_+ can
  coincide with another candidate whose experts were already read in the same cycle's union. Keep
  that token instead of discarding the row. This turns some "wasted" rejected-row bytes into
  committed tokens (raises τ) without new reads.
- exact because: residual resampling from (p−q)_+ is the exact correction step of speculative
  sampling (Chen et al. 2023 / Leviathan et al. 2023); if the retained candidate equals the residual
  draw, the joint distribution is unchanged. Greedy: residual is a point mass, so a retained token
  must match p's argmax — no change.
- memory delta: 0 MB (decision logic on already-resident p and q).
- gain arithmetic: this is a **τ lever, not a byte lever**. From FACTS.md:15, τ=2.055 with 80.5%
  acceptance; even a perfect reuse of all rejected drafts could add at most ~0.2 tokens/cycle
  (GUESS — no acceptance data for cross-row residual matches on disk). At unchanged 971 MB/cycle,
  τ 2.055→2.26 cuts MB/token 472.6→430, i.e. −9%; frame (FACTS.md:131) → 168.2 ms/cycle unchanged,
  13.4 tok/s (DERIVED, optimistic). Dead "free-rider branches" (+1–5%, FACTS.md:122) already used
  this idea in nearby form; no changed config at 10.7 GB invalidates it.
- dead-list check: "free-rider branches" and "unconditional tree verify" both KILLED
  (FACTS.md:116,122). The 10.7 GB config changes arena size only, not the acceptance rule; no
  specific changed condition to re-propose.
- cheapest offline test: on `~/.kaplumba/data/draft-proofreader/draft_reference.bin` (FACTS.md:105)
  plus target top-32 probs, count how often the residual draw equals another already-verified
  candidate. If <5% of rejections match, the τ gain is inside spread — kill.
- confidence: **low** — exact in principle, but duplicates a dead idea, is a τ lever with a small
  ceiling, and the offline match rate is unmeasured.
