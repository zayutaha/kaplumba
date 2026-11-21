# w1-L41-lite — lens L41 (sampling preset), stance: literature

Read: `FACTS.md`, `LENSES.md`, `WORKER-RULES.md`, `spec.md`, `w0-F8b-*`, `w0-F8e-b.md`, `w1-L41-cont.md`,
`21-drafter-sampler-alignment/report.md`, `70-T7/out/summary.md`, engine source `/Users/zayaantaha/.kaplumba/dev/wt-59-t4i`
(`Sampling.h`, `DraftSelector.{cpp,hpp}`, `sampling.metal`, `VerifyBudget.hpp`). No model run, no build, no writes
outside this report.

## Literature map — what exact methods exist, and whether they are new here

| Paper / method | Exact? | Status here |
|---|---|---|
| Leviathan et al. 2023 / Chen et al. 2023 speculative sampling: accept with `min(1,p/q)`, residual `(p−q)₊/Z` | Yes, for any q with support ⊇ p | Shipped: `u·q < p` at `sampling.metal:1649-1672`, residual at `:693-697,763-769` |
| Jeon et al. 2024 RRSw (without-replacement candidates, renormalise residual after every rejection) | Yes | Residual half is built; acceptance still single-candidate — this is L10, not L41 (`w1-L10-arch.md:7,14-20`) |
| Draft–sampler alignment (apply target's temp/top-k/top-p/penalties to q; `α=1−TV(p,q)`) | Yes; any q is exact, better match raises α | Already applied: `SPLASH_DRAFT_MATCH_SAMPLER=1` (`splash-chat:37`; `Sampling.h:176-183`). Penalty variant exists (`DraftSelector.cpp:34-48`, `Sampling.h:184-192`) but is **KILLED**: spec 21 (`README.md:23`; aligned-q +0.6% τ, online acceptance 0.550→0.508 — `21…/report.md:12-21`) |
| Proposal-temperature calibration / "draft sharpening" | Yes | **KILLED** as moot — `w0-F8e-b.md:41`: MATCH_SAMPLER already gives draft the same T=0.7/top-k/top-p |
| Dynamic / cost-optimal verify width (SpecDec++-style confidence stop rule) | Yes (prefix is a stopping time of draft info) | Shipped adaptive ≈2.3 rows (`FACTS.md:15,75`); cost-min policy measured +1.55% < +3% gate and rejected (`SHORTLIST.md:45-50`); `SPLASH_VERIFY_SEQUENTIAL_SAMPLED` is flag-gated off and bounded ~+0.5 tok/s (`w1-L41-cont.md:44-81`) |
| Bonus-token seeding / next-cycle warm start | Yes | **KILLED**: +0.1% upper bound (`21…/report.md:29-32`) |
| Tree / sibling verification (SpecInfer, Medusa-style, free-riders) | Yes in principle | **KILLED**: +30% bytes for +10–15% acceptance, all-rows −38% tg/s (`FACTS.md:117-119`; `w1-L10-cont.md:36`) |

So the preset is fixed twice over: `splash-chat:48-49` defines the metric, and changing T/top-p/top-k/presence
changes the target distribution p (forbidden, `spec.md:15`). The only exact freedoms left are q-shape and row budget,
and both have been mined.

## Hard bound: even a perfect proposal cannot reach 24.4 at the shipped row cap

- `B = 472.6 MB/token × τ 2.055 = 971 MB/cycle` (DERIVED from `FACTS.md:14-15`, matches FACTS:15); measured
  cycle 168.2 ms (`FACTS.md:15`). Frame `wall_cycle = G + B(1−f)/R`, `G=32.73 ms`, `f=0.301`, `R=4840 MB/s`
  (`FACTS.md:128-131`) → 173.0 ms modelled (within 3% of measured).
- Sampled cap `kSampledMaxRows=4` (`FACTS.md:75`, `VerifyBudget.hpp:77`): max committed tokens/cycle = 4
  (anchor + 3 proposals; bonus row 7 is never verified under this cap). A **perfect** q (αᵢ=1 for i=1..3) gives
  τ=4 → `4/0.1682 = 23.8 tok/s` (measured cycle) or `4/0.1730 = 23.1` (frame) — DERIVED. **Both < 24.4.**
- Required τ at fixed B: `24.4 × 0.1682 = 4.10` (measured) / 4.22 (frame), above the cap. Alternatively need
  wall_cycle ≤ 163.9 ms, i.e. −4.3 ms/cycle (measured) of G — an overlap/GPU-work lever (lenses C/D), not L41.
- Empirical headroom is smaller still: committed-path α₁≈0.699 (`70-T7/out/summary.md:43`), level-1
  `a1(k=1)=0.7131 → a1(k=8)=0.7847` (`:39`, k-lift saturates at 1.10); spec 21's held-out
  `a1/a2/a3 = 0.7219/0.5292/0.3968`, aligned-q τ +0.6% (`21…/report.md:12-19`). All DERIVED/MEASURED.

Conclusion: L41 is a τ-only lever capped ~23.8 tok/s even in the impossible α=1 limit; the realistic gain is
<+0.5 tok/s. It cannot contribute materially to 2x.

### IDEA A — Nucleus-aligned q surgery: renormalise the proposal onto the target's own top-p support

- lens / stance: L41 / literature (Leviathan 2023, Chen 2023, Jeon 2024 RRSw: exactness for any q with support ⊇ p;
  acceptance `α=Σ min(p,q)=1−TV(p,q)`). The 2023–24 literature treats q as given; the new wrinkle here is doing
  **exact q surgery at verify time using the target's own nucleus** (top-p=0.8 → ≤20 tokens, `splash-chat:49`),
  which the sampling kernel already computes per row as `record.end` / the admitted set
  (`sampling.metal:842-862`, `Sampling.h:66-76`).
- mechanism: With the shipped `SPLASH_DRAFT_MATCH_SAMPLER=1`, q is truncated to the *draft's* top_k/top_p over
  16 candidates, not the target's actual nucleus. Persist the previous verify row's admitted token ids (~20/lane,
  read-only ring). In the draft selector, for each position build q′ = renormalise(q over candidates ∩ previous
  nucleus) plus a small exact exploration mass ε over previous-nucleus ids missing from q, then **write q′** into
  `draft_probs` so both `accept_sampled_lane` (`sampling.metal:1659-1666`) and the residual subtraction
  (`:763-769`) use the *actual* draw probability. DFlash weights and p are untouched; no training, no format
  change. Greedy lanes unchanged.
- exact because: RRSw/speculative sampling is distribution-exact for any proposal q′ whose support covers p; the
  residual `(p−q′)₊/Z` corrects every distortion. Truncating q mass where p=0 and adding mass where p>0 can only
  raise `Σ min(p,q′)`; the target distribution p (preset included) never changes. Greedy compares tokens only.
  **Exactness risk to test:** q′ must be the probability actually drawn — if the selector draws with q but records
  q′, the rule is wrong; a brute-force distribution test is mandatory (AGENTS §3 sabotage).
- memory delta: +≈20 uint32/lane (≈160 B) for the nucleus ring plus reuse of the 16-candidate scratch;
  **0 MB** at the 10.7 GB ledger scale; total stays ≤10.7 GB.
- gain arithmetic: ceiling is the k=8 level-1 lift `a1 0.7131→0.7847` (`70-T7/out/summary.md:39`) plus at most
  α→1; even α=1 at cap 4 gives 23.8 tok/s (DERIVED above) < 24.4. A plausible ε shift of Δα₁≈+0.01–0.03
  (GUESS, same order as spec 21's aligned-q result) at unchanged B=971 MB/cycle gives Δτ≈+0.02–0.06 and
  `Δtok/s ≈ Δτ/0.1682 = +0.12…+0.36` (DERIVED) → ≈12.3–12.6 tok/s. Not a 2x path.
- dead-list check: closest = spec 21 drafter-sampler-alignment KILL (`README.md:23`; `21…/report.md:12-21`:
  aligned-q +0.6% τ, penalties-on acceptance 0.550→0.508) and spec 44/70-D14 token-table q-tilt KILL
  (`w1-L12-phys.md:63-66`: ≤6.5% bytes, ~2% realistic, ≤+3% tok/s). Claimed changed condition: neither tried
  *support surgery against the target's own nucleus* (support coverage, not penalty value or expert residency),
  and `draft_reference.bin` + `chunk-00000.bin` now allow measuring the α cost offline (spec 21's stated limit:
  "stored q not reproducible" — `21…/report.md:17-19`). But the α ceiling and the cap-4 bound are unchanged, so
  this is a cheap kill-shot, not a revived path.
- cheapest offline test: no model. Replay `~/.kaplumba/data/draft-proofreader/draft_reference.bin` (3,154 cycles ×
  7 × 16 candidates + q) joined to `chunk-00000.bin` target top-32 p; form q′ for ε∈{0,0.05,0.1,0.2} using the
  previous cycle's target top-32 as the nucleus proxy; compute α′=Σmin(p,q′) and τ via T7's rule
  (`70-T7/out/summary.md:11-13`). Sabotage: ε=0 must reproduce baseline α exactly; recording q but drawing q′
  must FAIL a brute-force distribution test. Kill if Δα₁<0.01 or Δtok/s<+3%.
- confidence: **low** — exactness is provable and the offline kill-shot is cheap, but k=8 saturation, spec 21's
  +0.6%, and the cap-4 ⇒ 23.8 tok/s bound make a material contribution impossible.

## Verdict to coordinator

Record L41 as **closed for 2x**. Every exact literature lever that changes q or row width is either shipped
(MATCH_SAMPLER, adaptive rows, RRSw residual) or already killed (penalties, temperature sharpening, dynamic
width, bonus seeding, trees). The one untried variant (Idea A) is worth a 1-hour offline kill-shot, not a live
A/B; even its impossible α=1 limit is 23.8 < 24.4 tok/s. Spend the 2x budget on byte/overlap lenses (L17–L24,
L30–L32) and on raising the effective SSD rate/page-cache share (`FACTS.md:144-147`).
