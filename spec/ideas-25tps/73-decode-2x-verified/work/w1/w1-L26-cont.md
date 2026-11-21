# L26 — Drafter cost per cycle — stance: contrarian

## Frame attack (answers to the three stance questions)

**1. What must be true for L26 to contribute to 24.4?**
Two things, and neither holds:
- The drafter's cost must be large and *serial*. It is not. Every cost figure for it is a GUESS
  (`FACTS.md:48`: "Drafter 5.5–7 ms is a GUESS. No per-bucket ledger exists at 10.7 GB"), it is folded
  into dense GGUF 15.22 ms/cycle (`FACTS.md:43-44`, "lm_head and drafter inside"), and op timers cannot
  separate it: "`Drafter is inside the same command (not separable)`"
  (`work/w0/w0-F8e-b.log:1904`, MEASURED quote from source). The only serial tail ever measured is
  "CPU tail 2.2 ms/cycle (1.5%)" (`spec/ideas-25tps/README.md:16`; `work/w0/w0-F8c-a.md:12`;
  `work/w0/w0-F8e-b.log:78`) and "drafting runs inside GPU window".
- Even its *total* removal would have to close a 84 ms/cycle gap. The whole drafter is ≤7 ms.

**2. Which FACTS number makes it impossible?**
`FACTS.md:33,144`: 24.4 tok/s needs 174–499 MB/token (or ≤185 MB/token at the BASE-effective
relation) and `FACTS.md:37-38`: Belady alone tops out ≈19.7–19.0 tok/s. The drafter does not appear in
any of those equations except as τ. The speed model is `wall_cycle = G + B(1−f)/R` with
G = 32.73 ms fixed (`FACTS.md:131`), and the drafter is buried inside G. A ≤7 ms component inside a
32.73 ms constant cannot move a 168.2 ms cycle to the 84.2 ms needed.

DERIVED arithmetic (offline script, no model): target 40.98 ms/token = 84.2 ms/cycle, a cut of
40.87 ms/token / 84.0 ms/cycle (−49.9%). Deleting the entire drafter:
- calibrated model (`model/frame.py:9-16`): io = 971·(1−0.301)/4.84 = 140.2 ms; G+io = 173.0 → 11.88
  tok/s (matches `model/frame.py:28`). G−7 → 166.0 ms → **12.38 tok/s (+0.19)**.
- direct wall/cycle (`FACTS.md:15`): (168.2−7) ms → 1000·2.055/161.2 = **12.75 tok/s (+0.56)**.
So the whole drafter buys at most **+0.2…+0.56 tok/s = 8.3% of the required cycle cut**, against a
needed +12.2 tok/s. L26 as framed is a non-lever by more than an order of magnitude.

**3. The angle everyone missed — invert the sign.**
The drafter is *load-bearing*, not overhead. With τ = 1 (no speculator) the same model gives
1000/(32.73 + 472.6·0.699/4.84) = 1000/101.0 = **9.90 tok/s** (DERIVED); the shipped drafter buys
+2 tok/s by delivering τ = 2.055 at 80.5% acceptance (`FACTS.md:15`). So the correct contrarian move
is not "make the drafter cheaper" but "never let a cost-cut touch its τ", and to re-scope L26:
the drafter's only 2×-relevant output is **which rows/experts get verified → bytes/cycle**, not its
own GPU ms. `FACTS.md:79` (expert reads = union over verified rows; rejected rows' reads are wasted)
and `FACTS.md:28-29` (spec 30: 7.97 rows → τ 2.38 but 237 ms/cycle and 9.02 tok/s vs 2.28 rows →
14.63 tok/s: more rows cost more than τ gains) bound that re-scope tightly. Note also the trap in
`FACTS.md:105-106`: 7 positions × 16 candidates are generated but "positions 5–7 never live-verified"
in the saved dataset — truncating draft generation is **not** exact (acceptance requires all prior
positions accepted, so a reachable deep position would vanish from the distribution), which is
exactly the kind of "reduction" the exactness rule forbids.

---

### IDEA 1 — Strike L26 from the stage plan (no-build reframe)
- **lens / stance:** L26 / contrarian
- **mechanism:** No engine change. Do not fund a drafter-cost stage in `PLAN-2X.md`. Record that
  the drafter is non-separable inside the target's GPU command (`w0-F8e-b.log:1904`), that its only
  serial tail is 2.2 ms/cycle = 1.5% (`README.md:16`), and that its GUESSed 5.5–7 ms sits inside the
  32.73 ms G constant (`FACTS.md:48,131`). Reallocate the stage budget to the levers the frame does
  respond to: h (fixed-work hiding), R (SSD rate), f (page-cache share) and B (bytes) —
  `FACTS.md:144-147`.
- **exact because:** Nothing changes in the model or engine, so greedy tokens and the sampling
  distribution are identical by construction. This idea kills work rather than doing it.
- **memory delta:** 0 MB (no code change). Total stays 10.70 GB steady (`FACTS.md:17`).
- **gain arithmetic:** DERIVED above: full drafter deletion ≤ +0.2 (model) … +0.56 tok/s (direct
  wall/cycle) = ≤8.3% of the 84.0 ms/cycle cut; any realisable reduction is strictly less. Required
  gain is +12.2 tok/s. Not a path.
- **dead-list check:** Closest kill is item 12 "drafter-critical-path — DONE — dead: CPU tail 2.2
  ms/cycle (1.5%); drafting runs inside GPU window; gap is GPU-side" (`README.md:16`,
  `w0-F8c-a.md:12`, `w0-F8e-b.log:78`; commits 5f59ff2, 56ab502). A new L26 cost-reduction stage is
  that kill re-proposed. **Changed condition: NONE.** The 15 GB source fact "drafter inside same
  command, not separable" (`w0-F8e-b.log:1904`) is structural, and no 10.7 GB per-bucket ledger
  exists (`FACTS.md:48`) to overturn it. Also killed: item 21 drafter-sampler-alignment
  (`README.md:21`), D03 lower-bit drafter and D12 layer-skip self-draft
  (`SIXTY_SHORTLIST.md:121,91-93`).
- **cheapest offline test:** Already run: edit `model/frame.py` G from 32.7255 to 25.7255 (delete all
  7 ms) and run it — output 12.38 tok/s vs 11.88 BASE (script shown in frame attack). No model, no
  build. A survivor would need >+1.7 tok/s from a *partial* reduction, which the bound forbids.
- **confidence:** HIGH — the number is a GUESS at worst, and even treating that GUESS as fully
  removable serial time fails the required gain by >12×.

### IDEA 2 — Re-scope "drafter cost" to drafter-driven bytes (hand-off to B, contrarian bound)
- **lens / stance:** L26 / contrarian (cross-lens hand-off, not a standalone L26 win)
- **mechanism:** Keep the drafter and its τ untouched. If any drafter-side work is funded, spend it
  on *which* verified rows are chosen from the existing 7×16 candidates (`FACTS.md:74-76`) so the
  union of expert reads per layer shrinks — i.e. the L12/L15 mechanism. Concretely: use the existing
  learned logistic acceptance model and q from `draft_reference.bin` (`FACTS.md:105`) to rank rows by
  marginal accepted-tokens per expert-union byte, offline, before any engine change. Do **not**
  truncate positions 5–7 or the 16-candidate list: that removes reachable accepted tokens and is
  distribution-changing.
- **exact because:** Row choice is free under speculative sampling for any q (`FACTS.md:75-77`,
  residual resampling with `u·q < p`); changing which rows are verified does not change the target
  distribution. Truncating the proposal set does, which is why it is explicitly excluded.
- **memory delta:** 0 MB at runtime (offline ranking only; the candidate buffer already exists at
  `FACTS.md:105`). Any later drafter-codebook int8 (−0.125 GB, `FACTS.md:61-62`) is a separate,
  sampled-exactness-unproven L02/L43 memory move, not an L26 gain — and +62 arena slots
  (125 MB / 2.006 MB, `FACTS.md:53`) is ≈2.6% capacity, well below the ~2064-slot cliff
  (`FACTS.md:92`).
- **gain arithmetic:** GUESS/upper-bound: even halving expert-union bytes would move B from 971 to
  ~600 MB/cycle, io = 600·0.699/4.84 = 86.6 ms, wall = 32.73+86.6 = 119.3 ms → 17.2 tok/s
  (DERIVED via `model/frame.py:12-16`), still short of 24.4; and `FACTS.md:28-29` shows the τ cost of
  more rows eats most of such gains in practice. This is a supporting lever, not the 2× answer.
- **dead-list check:** Closest kills are "more rows cost more than τ gains" / verify-width sweep
  (`FACTS.md:119`; spec 30 numbers at `FACTS.md:28-29`) and item 21 drafter-sampler-alignment
  (`README.md:21`, "engine already applies temp/top-k/top-p to q; aligned-q offline +0.6% τ").
  Changed condition: none claimed — this record is deliberately *not* a new row-count or q tweak;
  it is a bound and a hand-off, so it does not re-propose a killed idea.
- **cheapest offline test:** Script over `draft_reference.bin` (3,154 cycles × 7 × 16, `FACTS.md:105`)
  plus `69…/oracle/routes.jsonl` (`FACTS.md:101-103`): for each cycle, compute the current
  acceptance-model row choice vs a marginal-byte row choice, report (a) τ change via saved
  accept/reject flags and (b) union-of-experts byte change. Kill if the τ drop outweighs the byte
  saving in `model/speed_model.py`. No model load.
- **confidence:** LOW as a 24.4 contributor; MED as a supporting byte cut. Reason: the speed model
  puts all the leverage in h/R/f/B, and the drafter touches only B indirectly, with a measured
  adverse τ trade-off.
