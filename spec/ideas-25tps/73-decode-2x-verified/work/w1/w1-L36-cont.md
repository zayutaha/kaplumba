# w1-L36-cont — L36 (speculative decoding for offloaded MoE, exact-only), stance: contrarian

No model loaded. All arithmetic DERIVED from FACTS.md numbers using the adopted frame
(FACTS:130-132): `wall = G + B·(1−f)/R`, G = 32.73 ms, R = 4.84 GB/s, f = 0.301,
so cost per MB `c = (1−f)/R = 0.14442 ms/MB`. BASE: B₀ = 971 MB/cycle, τ₀ = 2.055
(FACTS:15) → frame wall 172.96 ms and 11.88 tok/s, ~2.5% below the measured 168.2 ms /
12.19 tok/s (FACTS:12-15); the frame is used for gain arithmetic as instructed.

## Frame attack

**K1 — the literature prices the wrong resource.** Every 2023-2026 speculative-decoding-for-MoE
method assumes weights are resident, so an extra verify row costs *compute* and is "free" in
tokens-per-target-forward. Here a verify row costs a **union of SSD expert reads** (FACTS:79),
and bytes are the binding constraint: ≤185 MB/token needed at τ₀ (FACTS:33). Adding branches
therefore moves the system in the *wrong* direction. Measured proof: D15, 2→8 sibling rows
gave expert union 21.8→45.5 (2.09×) for τ only ~1.10× (`work/w0/w0-F8d-b.md:21`,
`70-sixteen-at-10gb/ideas/SIXTY_SHORTLIST.md:127-128`). DERIVED: bytes/token ×1.90
(898 vs 472.6), tok/s 11.88→6.94. The 2× gain and the literature mechanism are anti-correlated.

**K2 — infinite speculation still leaves ÷1.66 bytes mandatory.** Solving `tok/s = 24.4`:
`bytes/token x(τ) = (1000/24.4 − G/τ)/c` (DERIVED):

| τ | x needed (MB/token) | vs today's 472.6 (FACTS:14) |
|---|---|---|
| 2.055 (BASE) | 173.5 | ÷2.72 |
| 3 | 208.2 | ÷2.27 |
| 4 (shipped cap) | 227.1 | ÷2.08 |
| ∞ (perfect drafter) | 283.8 | ÷1.66 |

The FACTS number that makes L36 impossible as a *lead* lever is **472.6 MB/token** (FACTS:14)
against the **283.8 MB/token floor** even at τ=∞. Speculation can only relax the required byte
cut, never deliver it; lens A/E must supply it first.

**K3 — the only byte-free L36 mechanism is capped short of target.** At flat B=971 MB/cycle,
24.4 needs τ=4.22 (DERIVED: 24.4·172.96/1000). Sampled verify is hard-capped at
`kSampledMaxRows=4` (`VerifyBudget.hpp:77`, FACTS:75) giving τ≤4 (derived in `w1-L36-inte.md:23-29`),
i.e. ≤23.7 tok/s at flat bytes. Positions 5–7 of the 7-position drafter are never live-verified
(FACTS:105), so the extra τ is unproven even inside the cap.

---

### IDEA 1 — Paid-union gate: a kill rule for the whole L36 literature family
- lens / stance: L36 / contrarian (decision rule, no engine change).
- mechanism: Before funding any L36 variant, compute ΔU = expert bytes newly read beyond the
  union already paid for by committed verify rows, and τ′ from target probs. A variant is
  fundable **only if** `B′ ≤ (40.984·τ′ − 32.73)/0.14442` MB/cycle (the 24.4 requirement), and
  it beats BASE **only if** `τ′ > 0.3890 + 0.001717·B′` (DERIVED from K1/K2 frame). Set the
  decision variable to Δbytes, never to τ or acceptance. Reject expert-aware drafting, tree
  drafts and widened rows whose extra tokens touch experts outside ΔU=∅.
- exact because: n/a — analysis/gate. Any survivor still needs its own greedy-identical +
  distribution-exact proof (spec.md:15, A4).
- memory delta: 0 MB.
- gain arithmetic: D15 check (F8d-b:21): B′=2.09·971=2029, τ′=1.10·2.055=2.26 → required
  τ′>3.87 for a mere win; 2.26 fails. Flat B: τ≥4.22 required, cap is 4. If ΔU=∅ and τ′=4,
  only B≤908.7 MB/cycle (−6.4%) is needed for 24.4 (DERIVED:
  (163.9−32.73)/0.14442) — the gate says L36's realistic job is to convert a *small* byte cut
  into the last few percent, not to be the 2× lever.
- dead-list check: not a re-proposal — it operationalises D15 (F8d-b:21, SHORTLIST:127-128),
  verify truncation (README:35: 0% trace gain), D13 (cost-min width 1.55%) and D16 (n-gram
  rows +0.03% to −6%). Changed condition: spec.md:20 newly ALLOWS multi-candidate verify, so
  the gate must be applied to that newly permitted family before any build, not bypass it.
- cheapest offline test: ~30-line script over `69…/t3/oracle/routes.jsonl` (592×48 cycles, 8
  rows × 11 routes, `inverse`=arena slot, FACTS:101-103) and
  `~/.kaplumba/data/draft-proofreader/draft_reference.bin` (3,154×7×16, FACTS:104-105):
  emit (τ′, B′, verdict) per candidate config. Sabotage: force ΔU=0 for all variants — the
  verdict must flip from KILL to PASS.
- confidence: high — pure arithmetic on committed FACTS numbers, no unmeasured mechanism.

### IDEA 2 — Same-position multi-candidate: the sole L36 survivor, and it is capped at 23.7
- lens / stance: L36 / contrarian (adversarial reading of the allowed literature method).
- mechanism: The drafter keeps 16 ranked candidates per position but verifies one
  (`DraftSelector.cpp:60`, `sampling.metal:1649-1672`, via `w1-L36-inte.md:31-37`). Verify k>1
  at an *already-verified* position using the target row's logits already computed for the
  correction/bonus draw (`sampling.metal:690-700`): no new rows, no new layer walks, ΔU=∅ by
  construction. Plumb k uniforms/position into the accept kernel
  (`runtime/metal/abi/Sampling.h:18-24`). This is the only L36 mechanism that cannot trip K1.
- exact because: multi-candidate rejection sampling (RRSw/SpecInfer) returns a target-distribution
  draw for any q and any candidate set; residual resampling is the generalisation of the
  shipped single-token `u·q<p`. Greedy lane is untouched. Requires target probs for all k
  candidates from the same row logits — available, no second forward.
- memory delta: +few KB transient uniforms/p-values; arena unchanged; total ≤10.7 GB.
- gain arithmetic: per-position acceptance →~1 at the 4-row cap gives τ≈4 → **≤23.7 tok/s**
  (DERIVED: 12.19·4/2.055), still below 24.4. With a 6.4% bytes/cycle cut (−12.4% unused
  prefetch exists, FACTS:13, though currently dead) τ=4 crosses 24.4. So this is *necessary
  but insufficient*: its honest value is banking someone else's byte cut into τ.
- dead-list check: closest = unconditional tree verify / free-rider branches (README:29,
  F8e-a:28; central ~0%, best +4%) and D15 (2.09× union). Changed condition: ΔU=∅ — no extra
  rows or expert reads — plus spec.md:20 explicit allowance. If the offline overlap test shows
  ΔU>0, this reverts to the killed D15 case.
- cheapest offline test: from `draft_reference.bin` enumerate exact RRSw acceptance for k=2,4
  (positions 5–7 label GUESS, never live-verified, FACTS:105); from `routes.jsonl` confirm the
  candidates' experts ⊆ the paid union. Sabotage k=1 must reproduce τ=2.055.
- confidence: med — exactness and zero-byte claim are clean; the τ≤4 cap and the 0% trace-gain
  precedent (README:35) cap the upside.

### IDEA 3 — Kill "expert-aware drafting" as a subfamily (negative result)
- lens / stance: L36 / contrarian (deliberate zero-idea verdict).
- mechanism: Do not fund any drafter that predicts target experts or target-friendly tokens.
  The drafter is a 5-layer af4g64 model (FACTS:56) with no target-expert semantics; the only
  trustworthy route signal is the target router on already-verified rows, which arrives after
  those experts are read and can only help the next layer (the shipped 1-layer lookahead,
  FACTS:80 — already in). Every recorded attempt died: D24 bytes-aware drafter fine-tune −0.26%
  (F8d-b:30), Markov expert predictor 79% recall only at 128 candidates (README:28-29), D16
  n-gram rows +0.03% to −6% (README / F8d-b:23), prompt-lookup codrafter +0.03% τ (README:6),
  self-draft phase 2 with 12–21% routes missing and 0/180 tokens resident (README:4).
- exact because: n/a — no mechanism proposed.
- memory delta: 0 MB.
- gain arithmetic: none — the point is that the subfamily has a negative or null measured τ
  envelope and therefore cannot contribute to the K2 byte requirement.
- dead-list check: this *is* the dead-list verdict; nothing changed except spec.md:20, which
  permits multi-candidate verify, not drafter retraining (forbidden by WORKER-RULES §4).
- cheapest offline test: none needed; verdict rests on recorded measurements above.
- confidence: high — four independent measured kills, no changed condition.
