# L36 speculative decoding for offloaded MoE — stance: literature (w1-L36-lite)

No model loaded, no build, no file edited but this report. All numbers cite `path:line`; DERIVED = my
arithmetic on cited numbers, GUESS labelled. FACTS = `spec/ideas-25tps/73-decode-2x-verified/FACTS.md`.
`W/` = `spec/ideas-25tps/` (repo-relative).

## Literature map (exactness audit — the stance's primary deliverable)

| paper / engine (method) | exact? | state here (new vs already-killed/shipped) |
|---|---|---|
| Leviathan et al. 2023 "Fast Inference from Transformers via Speculative Decoding"; Chen et al. 2023 "Speculative Sampling" — accept `u·q<p`, resample `(p−q)+` | **yes, for any full-support q** | The invariant, not an idea. Shipped: `sampling.metal:1649-1672` (FACTS:77); exactness proof/sabotage in `W/70-sixteen-at-10gb/implementation_notes.md:31-34`. |
| **Jeon et al. 2024, "Recursive Speculative Decoding … Sampling Without Replacement" (RRSw), arXiv:2402.14160 Eq 2–3 / Thm 3.1** — draw k of the position's candidates without replacement, renormalise residual after each rejection | **yes** for any k/q; k=1 reduces to the shipped rule | **The only literature method that raises tokens/target-forward without adding verify rows** (so per-layer expert union, FACTS:79, and SSD bytes stay flat). Explicitly allowed by `spec.md:20`. On-disk brute-force proof `max|exact−p|≤1.001e-13`, sabotage FAILS (z=346) — `W/70-sixteen-at-10gb/implementation_notes.md:30-34`. See IDEA 1. |
| SpecInfer (Miao/Chen, ATC 2023) + Sequoia (Chen et al. 2024) — verify a draft *tree* in one pass, cost-optimal tree | exact for any topology | **Not new / killed**: "unconditional tree verify", "free-rider branches +1–5%", "two-branch tree verify +30% union → 143 ms cycle", D15 union 21.8→45.5 (2.09×) (`FACTS:116-119`; `W/README.md:28-30`; `W/70-sixteen-at-10gb/ideas/SIXTY_SHORTLIST.md:127-128`; `w0-F8d-b.md:21`). Byte-budget tree variant already filed by `w1-L11-lite.md:16-32`. |
| Medusa (Cai et al., ICML 2024); EAGLE / EAGLE-2 / EAGLE-3 (Li et al. 2024–25) — multi-head / dynamic confidence-greedy trees | Medusa "typical acceptance" is a **probability shortcut, not distribution-exact** → inadmissible (`spec.md:15-16,28-30`); EAGLE trees exact **but need a trained feature drafter** (forbidden, `spec.md:19-20`) | Killed by the same union-byte ceiling; EAGLE-2 dynamic topology = dead "free-rider branches". |
| SpecTr (Sun et al., ICLR 2024) — optimal coupling over k candidates | exact | Only reorders the 16 candidates inside a fixed row; level-1 acceptance already saturated at k=4 (a1 0.7842 vs 0.7847 at k=8, `wt-70-t7/out/summary.md:42-43`, via `w1-L10-lite.md:14`): ≤0.07% headroom. Not fundable. |
| Lookahead Decoding (Fu et al. 2024); prompt-lookup codrafter (this repo) — n-gram proposal | exact if full-support residual kept | Killed: copied token right ~45% vs DFlash 90%, best policy +0.03% τ (`W/README.md:6,23`; `W/23-prompt-lookup-offline/report.md:22-26`). |
| Multi-draft sampling (Tran et al. 2024); MoE activation/route-predicting drafters | exact in isolation | Need extra resident weights (memory cap, `FACTS:50-62`) or drafter retraining (forbidden). Every local attempt died: D24 −0.26%, D25 ≤6.5% bytes, Markov predictor 79% recall only at 128 candidates, self-draft phase-2 12–21% routes missing (`w0-F8d-b.md:30-31`; `W/README.md:4,28-29`). |
| LLM-in-a-Flash, PowerInfer-2, MoE-Infinity, ExpertFlow (offloading literature, L35) | n/a (not speculative) | Prefetch/evict mechanisms, already tested here or orthogonal — no speculative-decoding lever. |

**Literature verdict:** the intersection is nearly exhausted. Tree/multi-head drafts all add verify rows,
and at 10.7 GB a row costs a **union of SSD expert reads** (FACTS:79), so literature's "extra rows are
free compute" premise is inverted here (contrarian `w1-L36-cont.md:11-18`, DERIVED: D15 bytes/token
472.6→898 → 11.88→6.94 tok/s). The only byte-free exact mechanism is RRSw at fixed rows; the only
byte-*reducing* exact mechanism is full-support q reweighting, whose measured ceiling is small.

---

### IDEA L36-L1 — RRSw (Jeon 2024) multi-candidate acceptance at FIXED verify rows: a ×1.10 stack multiplier, not a 2× lever
- lens / stance: L36 / literature. Dedup: same core mechanism as `w1-L10-lite.md` IDEA and `w1-L36-inte.md`
  IDEA 2; my distinct contribution is the **on-disk ×1.10 saturation ceiling**, which corrects the
  τ→4 assumption in sibling reports and fixes this method's honest role.
- mechanism: At each already-verified proposal position, keep the 16 ranked candidates
  (`W/runtime/ops/DraftSelector.cpp:60`, via F6-a:9-10) but draw k=2..4 of them without replacement
  and accept with RRSw's conditional-proposal / residual-renormalisation rule (Jeon Eq 2–3, on-disk
  proof above), using the target logits of the same row already computed for the correction/bonus
  draw (`sampling.metal:690-700`) — **no new rows, no extra layer walks, Δ expert-union = ∅**. Plumb
  k uniforms/position (`runtime/metal/abi/Sampling.h:18-24`). Greedy lane untouched.
- exact because: RRSw returns a draw from p for any q and any k (Thm 3.1; brute-force 1e-13,
  sabotage z=346 in `W/70-sixteen-at-10gb/implementation_notes.md:31-34`); it is the generalisation of
  the shipped single-token `min(1,p/q)` + residual resampling. **Same-seed note:** k=1 reduces bit-for-bit
  to today's rule, giving a clean same-seed regression; distribution-exactness holds for k>1 but the
  same-seed stream changes (allowed by `spec.md:20`, must be re-baselined in A4).
- memory delta: +few KB transient (k uniforms/lane + k p-values); arena, weights, KV unchanged → total
  ≤10.7 GB (FACTS:50-62).
- gain arithmetic: T7 offline bound `wt-70-t7/out/summary.md:15,29` gives τ(k=1,W=4)=2.3716,
  τ(k=4,W=4)=2.6093 → **×1.100**; a1(k=1)=0.7131→a1(k=4)=0.7842→a1(k=8)=0.7847, so k>4 buys ~0
  (`:42-43`). W=2 is DERIVED, W≥3 ESTIMATE upstream (`w0-F10-c.md:25`). Apply ×1.10 to BASE τ=2.055
  (FACTS:15): τ≈2.26, bytes/cycle flat 971 MB (FACTS:15), wall 168.2 ms → **≈13.4 tok/s (+10%,
  DERIVED)**. **Hard cap:** at flat bytes 24.4 needs τ=4.10 (24.4×0.1682 s), while
  `kSampledMaxRows=4` + prefix accept ⇒ τ≤4 (FACTS:75, `w1-L36-inte.md:23-29`) ⇒ ≤23.8 tok/s at flat
  bytes (DERIVED). So standalone it cannot reach 24.4; its real value is as the multiplier on the FACTS
  byte/overlap stack (h=1 + SSD 6.69 + −12.4% bytes = 23.1 tok/s, FACTS:142):
  23.12×1.10 = **25.4 tok/s (DERIVED)** — it carries a ~23.1 stack over the line.
- dead-list check: closest kills = "unconditional tree verify / free-rider branches +1–5%" and D15
  (union 2.09×) (`FACTS:117`; `w0-F8d-b.md:21`; `W/README.md:29`). Changed condition: those **add
  verify rows** and pay the union; RRSw adds *candidates inside an existing row* ⇒ Δunion=0, and
  `spec.md:20` now explicitly allows multi-candidate verify (not allowed when those kills were made).
  Not a re-proposal of "verify-width sweep" (FACTS:119): row count is unchanged. Caveat: the 0% trace
  gain of "verify truncation beyond production cap" (`w0-F8a-a.md:44`) warns that τ headroom is small —
  hence ×1.10, not ×2.
- cheapest offline test: `W/bench/multicand_bound.py` (`~/.kaplumba/dev/wt-70-t7/bench/multicand_bound.py`)
  over `~/.kaplumba/data/draft-proofreader/draft_reference.bin` (3,154 cycles × 7 positions × 16
  candidates, raw logits + q — FACTS:104-105) already produced the τ(k,W) table; re-run it with k=1 to
  reproduce today's τ=2.055 (sabotage check), then use `W/69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl`
  (592×48, 8 rows × 11 routes with arena-slot `inverse` — FACTS:101-103) to confirm candidates at a
  position touch experts already in the paid union (Δbytes≈0). Kill if Δunion>0 or k-lift <1.05.
- confidence: **med** — exactness and byte-neutrality are proven on disk; the ×1.10 saturation is
  measured; but the gain is bounded and it is only a stack multiplier.

### IDEA L36-L2 — Full-support cache-aware q reweighting (the any-q lever that cuts BYTES; likely dead)
- lens / stance: L36 / literature. The only literature-exact way to make proposal tokens prefer
  resident experts (the 2×-required lever is bytes/token ≤185, FACTS:33), because Leviathan/Chen
  correction is exact for **any** full-support q. Distinct from dead D14/spec44 (below) by using the
  **48-layer arena inverse-slot map**, not the ≤3-layer token-expert table.
- mechanism: At verify time, multiply the already-filtered q (temp/top_p/top_k are already applied to
  q — `README.md:23`, `w0-F8a-a.md:27`) by a bounded residency bonus for tokens whose routed experts
  are in the current arena, keeping every token with p>0 in q's support, and verify with the unchanged
  `u·q<p` + residual resampling (`sampling.metal:1649-1672`). No drafter change, no retraining; residency
  comes from the shipped slot bitmap + 1-layer lookahead (`ExpertLookahead.hpp:3-8`, FACTS:80).
- exact because: speculative sampling returns p for any full-support q (Leviathan/Chen); the correction
  draws from `(p−q)+` so the distribution cannot change. **Same-seed caveat:** changing q changes the
  accept decisions for a fixed seed, so a same-seed stream would differ; this idea needs a fresh
  distribution test (brute force + statistical) and cannot reuse a k=1 regression — a real cost that
  makes L1 preferable.
- memory delta: 0 MB (reuses slot bitmap + lookahead route buffer; a few residency flags).
- gain arithmetic: D14 measured the ceiling via the weak token-table proxy at ≤8.8% of draft-row
  misses, ≤6.5% bytes, ~2% realistic (`w0-F8b-a.md:8`, `w0-F8d-a.md:18`). Upper bound: bytes/token
  472.6×0.935 = 441.9 (FACTS:14) → wall `14.76 + 0.142·441.9 = 77.5 ms` (FACTS:24) → **12.9 tok/s
  (+5.8%, DERIVED)**; realistic ~2% → ~+1.7%. **Nowhere near 2x**, and D14 already failed its +3% gate.
- dead-list check: D14 = spec 32 V2 = spec 44 "overlap-biased q̃ / residency-biased drafter" — KILL
  (`w0-F8d-a.md:18`; `w0-F8b-a.md:8`; `W/README.md:23`). Changed condition claimed: full 48-layer arena
  residency vs the ≤3-layer token table. **But** the changed condition only lifts the proxy's *coverage*;
  it does not lift the ~2% realistic byte gain, and the same-seed regression becomes harder. Treat this
  as a re-proposal with weak justification — likely KILL.
- cheapest offline test: from `routes.jsonl` + draft candidates, compute the fraction of draft-row
  misses whose experts are arena-resident at that cycle (all 48 layers); multiply by the ≤6.5% byte
  bound. Kill if addressable bytes <3% or if a brute-force accept test on a reweighted q deviates from
  p by >1e-6.
- confidence: **low** — exact in principle, but the measured ceiling is ~2% bytes and D14 already died;
  the same-seed issue is an extra barrier.

## Do-not-fund (literature negative result, no idea record)
Expert-aware drafting / route-predicting drafters and tree drafts have no surviving literature variant
here: the drafter is a fixed 5-layer af4g64 model (FACTS:56) with no target-expert semantics, retraining
is forbidden (`spec.md:19-20`), and the trustworthy route signal is the target router on verified rows,
which arrives after those experts are read and is already used as 1-layer lookahead (FACTS:80).
Recorded kills: D24 −0.26%, D25 ≤6.5% bytes, Markov 79% only at 128 candidates, D16 n-grams +0.03% to
−6%, self-draft phase-2 12–21% routes missing, prompt-lookup +0.03% τ (`w0-F8d-b.md:30-31`;
`W/README.md:4,6,28-29`). Position 5–7 of the 7-position DFlash drafter are never live-verified
(FACTS:105), so any τ gain from them is GUESS. **Literature's bottom line for L36: one exact byte-free
multiplier (RRSw, ×1.10) that only pays off on top of someone else's byte cut; no literature method in
this family supplies the ÷2.56 bytes/token that 2× requires (FACTS:33-38).**
