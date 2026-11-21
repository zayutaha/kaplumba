# L13 — contrarian report (w1-L13-cont)

## Frame attack (the three questions)

**What must be true for L13 to contribute to 24.4?** That a material share of the 650.76 GB of reads is
on rows that end up rejected, AND that those bytes can be avoided before they are issued, AND that the
experts they warm in the arena are not needed by the main chain later. All three fail.

- Rejection is only known at the **final norm after layer 47** (the target logits p are what define
  acceptance). No earlier layer can tell you a row will be dropped — `work/w0/w0-F8b-a.md:43`
  (61 agy #8, "prune rejected verify rows mid-forward — KILL, fails exactness: target logits exist only
  after layer 47 final norm"). "Lazy rows / two-phase verify" is therefore not a timing trick; it is
  foreclosed by exactness.
- The reads are issued as a **union per layer** (FACTS.md:79). Within a cycle the engine already shares,
  and `70/ideas/SHORTLIST.md:94-99` measured within-cycle read dedupe duplicates at **0.00%** (ceiling
  0.48%). There is no per-row duplication left to remove.
- The "waste" is actually useful: `70/ideas/EXTREME_LOG.md:83` — "54% unused speculation **net −5.4%
  when simply off**" (agent finding, not coordinator-verified). Rejected-row experts warm the cache for
  the main chain; removing them costs more than it saves. `70/ideas/SHORTLIST.md:111-117` similarly found
  draft-guided retention oracle ceiling only +3.5%, and `70/ideas/SHORTLIST.md:119-126` found 0 bytes
  cancelled-then-re-read.

**Which FACTS number makes it impossible?** FACTS.md:33 — 24.4 needs **÷2.56 bytes/token (≤185 MB/token)**.
L13's entire addressable pool (rejected-row unique experts) is at most ~15% of demand bytes, and the
wavefront-verify kill already capped it at **~6% timing, 0.4–1.9 ms/cycle** (`work/w0/w0-F8c-a.md:13`,
`ideas-25tps/README.md:17`). Even FACTS.md:142–145 — the most generous byte+overlap stack in the frame
(h=1, SSD 6.69, −12.4% unused prefetch) — stalls at **23.1 tok/s**, and that stack does NOT include L13.

**Angle everyone missed:** L13 has been framed as "how do we skip wasted reads." It should be framed as
"rejected-row reads are a free prefetch of the main chain — how do we skip only their *compute* while
keeping the warming." The only exact sub-lever with any life is the dense-projection row skip
(`70/ideas/SHORTLIST.md:55-66`), and it is compute-side, weight-bound, ceiling 2.66 ms of a 168 ms cycle
(~1.6%). That reframing explains every L13 null and predicts the next one.

**Own measurement (MEASURED from disk, command output above in session):** `routes.jsonl` (28,416 route
records) — union of selected experts after k rows = 11.00 / 17.22 / 22.92 / 28.03 / … for k=1..4;
marginal unique experts added by rows 2,3,4 = 6.22 / 5.71 / 5.11. So sibling rows DO add mostly-unique
experts (contradicting "fully shared"), but the amount is small and the rejection is unknowable early.

---

### IDEA R1 — KILL RECORD: skip/lazy/two-phase rejected rows cannot reach 24.4 (contrarian kill of the lens)
- lens / stance: L13 / contrarian (attack: demonstrates the lens is structurally capped, not just unproven)
- mechanism: Any "lazy row" or "two-phase verify" scheme decides acceptance mid-forward and omits the
  rejected rows' reads. Acceptance = sampling against target p at the final norm (wt-59-t4i
  `sampling.metal:1649-1672`, FACTS.md:77); p does not exist until layer 47 completes. A predictor that
  guessed rejection would have to verify the guessed-away rows anyway to be distribution-exact, so it
  saves zero bytes. Reads are a per-layer union (FACTS.md:79), issued together; no cancellation point.
- exact because: It is NOT exact — greedy tokens and the sampling distribution change the moment a row
  is decided before final norm. This is the kill, not a feature.
- memory delta: 0 MB (no scheme survives to move memory).
- gain arithmetic: Oracle upper bound on the byte pool. From routes.jsonl union marginals (MEASURED):
  with mean ~2.4–3.0 active rows (verify_rows histogram MEASURED: {1:3840,2:11568,3:5808,4:2400,…},
  mean 2.97) and ~20% of rows rejected (FACTS.md:15 acceptance 80.5%; corroborated by
  `splash-exactness-recheck/evidence/auto/cycles.jsonl`: verified 2.847/cycle, accepted 2.255 →
  20.8% rejected, MEASURED @15GB), keeping ~0.8R rows removes ~15% of the per-layer union (DERIVED:
  union(3)=22.92 vs union(2.38)≈19.4). Demand reads are 267.26 GB of 650.76 total (FACTS.md:13), so
  this is ~5.3% of all reads (DERIVED). Frame model (FACTS.md:131, wall=G+B(1−f)/R, G=32.73, f=0.30,
  R=4.84, B=472.6×2.055=971 MB/cycle): cut B 5.3% → wall 165.7 ms → 12.40 tok/s = **+1.7%**
  (DERIVED). Generous absurd ceiling — 15% of ALL reads skippable with oracle — gives 13.5 tok/s
  (+10.8%, DERIVED). Realizable exactly = **0%** (unknowable early; and skipping the 54% unused spec
  was measured −5.4%, EXTREME_LOG.md:83). Required = +100%. **L13 cannot be the deciding lever.**
- dead-list check: 61 agy #8 (w0-F8b-a.md:43, exactness); 13 wavefront-verify (w0-F8c-a.md:13, ceiling
  ~6%); "unused speculation simply off" (EXTREME_LOG.md:83, −5.4%); cost-min width (w0-F8c-a.md:70,
  1.55%); 48 fixed-2 rows (w0-F8b-a.md:25, −6.8%). Nothing changed since these kills — same engine,
  same final-norm acceptance rule, same union read path.
- cheapest offline test: Replay `auto/cycles.jsonl` acceptance onto `routes.jsonl` per cycle×layer and
  compute |union(active rows)| − |union(accepted rows)|, summed, × 2.405 MB/read (FACTS.md:70). If the
  oracle-skippable bytes are <5% of demand bytes, the lens is dead by construction; no model load.
- confidence: **high** — exactness kill is structural (target logits only at final norm) and every
  measured attempt to remove rejected/unused spec reads is flat-to-negative.

### IDEA R2 — the only surviving sliver: skip unused verify rows in DENSE compute (not bytes)
- lens / stance: L13 / contrarian (the one angle everyone mislabeled as a byte idea — it is a compute idea,
  and even its ceiling is trivial)
- mechanism: The engine computes all `verifyRows` in the dense (GGUF) projections even when a row was
  already rejected earlier in the chain; tile rows are computed and discarded (`gguf_linear.metal`,
  cited in `70/ideas/SHORTLIST.md:55-64`). Compute only the rows that can still be committed, with the
  same summation order (kept rows are independent). This saves GPU time G, not SSD bytes; the expert
  reads are still issued and still warm the arena, so the −5.4% cache-warming penalty of EXTREME_LOG.md:83
  does not apply.
- exact because: Dropping a row that cannot be committed (`retained = min(accepted+1, remaining)`) never
  changes output; 1e6 synthetic draws gave 0 mismatches, and sabotage (R-1) changed every case
  (`70/ideas/SHORTLIST.md:70-81`). Summation order unchanged. BUT production already caps sampled verify
  at 4 rows and uses ~2.3 adaptively (`splash-chat:37,75`, `VerifyBudget.hpp:77`), so R<8 in 100% of
  cycles — the *sampler* half is already shipped; only the dense-kernel half remains.
- memory delta: 0 MB (kernel change only; no buffer growth).
- gain arithmetic: Headroom is 17.7% of dense ALU = 2.66 ms of a 15 ms dense budget
  (`70/ideas/SHORTLIST.md:59-60`, DERIVED from 1,859 auto cycles). But the dense kernel is weight-bound
  and computes full fixed-cost tiles (`SHORTLIST.md:61-64`), so wall-clock saving is unknown; if even the
  full 2.66 ms is realised, 2.66/168.2 ms/cycle (FACTS.md:15) = **1.6%** → 12.39 tok/s (DERIVED).
  Even at h=1 (all fixed time hidden) the frame (FACTS.md:138) = 14.7 tok/s; L13's 1.6% does not close
  the gap to 24.4.
- dead-list check: Closest kill is "sample/accept only R verify rows" and the verify-width sweep
  (w0-F8c-a.md:70; F8b-a.md:25-26) — R2 is distinct: it keeps the shipped adaptive R and only trims the
  dense-kernel tile work. Changed condition: it targets compute G rather than bytes B, which the earlier
  byte-based kills did not. Still needs the DRAM-cold GPU A/B that SHORTLIST.md:61-64 says is mandatory.
- cheapest offline test: Already done for distribution (SHORTLIST.md:55-66, sabotage-backed). The missing
  test needs the GPU (forbidden in this phase): a DRAM-cold A/B of `gguf_linear` with masked-out rejected
  rows, measuring ms/cycle. Reject if <1 ms/cycle.
- confidence: **low** — ceiling 1.6%, weight-bound kernel likely realises far less, and a GPU A/B is
  required before it can be believed.
