# L12 — cache-aware proposal distribution, physicist stance

**Verdict up front:** L12 is information-bound, not engineering-bound. Its hard ceiling is
**~12.5 tok/s (+3%)**, its realistic contribution is **~0 to +0.4 tok/s**, and it **cannot reach 24.4**.
The reason is that a token ID predicts only the first ≤3 layers of its expert route; the remaining
45 layers route on hidden state that is unknowable at proposal time. This is the same wall that
killed spec 32 V2 / 44 / 70 D14 / 67; nothing about the 10.7 GB config removes it.

## BOUND — most this lens can give, from FACTS numbers

Speed law (FACTS.md:128-135, 144-145): `wall_cycle = G + b·τ·(1−f)/R`, with
`G=32.73 ms/cycle`, `R=4.84 GB/s = 4840 MB/s`, `f=0.301` → **0.1444 ms/MB** (FACTS.md:24 says 0.142).
`tok/s = τ / wall_cycle`. Baseline `b=472.6 MB/token`, `τ=2.055` → wall 172.99 ms → **11.88 tok/s**
(model; measured 12.19, FACTS.md:12 — within 3%).

- Target 41.0 ms/token needs **b ≤ 173.6 MB/token at unchanged τ** (DERIVED; FACTS.md:144 gives 174).
  That is a ÷2.7 byte cut. L12 does not touch bytes/cycle's main term; it can only shift hit rate.
- Acceptance of exact single-candidate RRSw with proposal q, target p is
  `α = Σ min(p,q) = 1 − TV(p,q)`; today `α=0.805` → `TV=0.195` (FACTS.md:15,77). `τ = 1 + 1.31·α`
  (drafted 1.31/cycle, FACTS.md:15). Any q-tilt toward resident tokens **raises TV and lowers τ** —
  the byte gain is paid for with a yield loss.
- **Physical byte bound:** token-ID→expert table covers ≤3 layers; share of draft-row misses in
  layers <3 = **8.8%** (44/implementation_notes.md:8-9), draft rows ≈74% of demand misses
  (44:10; 67-decode-2x/discussion/02-log.txt:188) → **≤6.5% of bytes** removable by ANY token-based
  q bias, and spec 44's own realistic figure is **~2%** before acceptance loss.
- Best case (6.5% cut, ZERO acceptance cost, impossible): b 472.6→441.9, wall 172.99→163.9 ms,
  **12.54 tok/s** (DERIVED). Realistic (2% cut): **12.08 tok/s** (flat). With a mild q distortion
  TV 0.195→0.25 (α 0.75, τ 1.982) and 2% byte cut: **11.99 tok/s** (DERIVED null) — consistent with
  D24's offline result that q-reweighting levers move τ by ≤0.0038%
  (70-sixteen-at-10gb/ideas/SIXTY_LOG.md:225-230; SHORTLIST.md:114).
- **The absolute oracle is not the blocker:** if all 48 layers of candidate experts could be made
  resident for free (draft rows ~74% of misses), b→122.9 MB/token → **29.7 tok/s** (DERIVED).
  So 24.4 is physically reachable *only* with full-route knowledge, which a proposal token cannot
  carry (44:10: "adjacent-position routes share <1 expert; deeper layers depend on hidden state").
  The speed model is not the limit; the information is.

## REALISABLE PART

Only two mechanisms exist in this lens, and both are capped above. New data since the kills
(`draft_reference.bin`: 3154 cycles × 7 × 16 raw logits + q; `chunk-00000.bin` top-32 post-preset p;
`routes.jsonl`: 592 cycles @10.7 GB with per-slot residency) finally lets the **acceptance cost**
be measured offline — the old kills explicitly said that cost was "unknown — needs live
candidate-logit capture" (SESSION-2026-11-15-insights.md:47; 32-agy-r42-verify notes:9-13). That
changes the *cost of the kill*, not the bound: measuring TV will confirm the τ penalty, not erase
the ≤3-layer information wall. So the honest result is a cheap, definitive kill-shot, not a plan
stage.

### IDEA A — token-table q-tilt toward resident early-layer experts (literal L12)
- **lens / stance:** L12 / physicist (bounded candidate; expected KILL).
- **mechanism:** For each of 7 positions × 16 ranked candidates, look up a token-ID→expert table for
  the first ≤3 layers and bias the sampled proposal probability toward tokens whose early-layer
  experts are resident in the 2362-slot arena (read-only residency bitmap from ExpertStore; needs
  one accessor `.cpp` edit, 44:11). Feed the *actual biased* q into both `accept_sampled_lane`'s
  `u·q < p` test and the residual resampler (`sampling.metal:1649-1672`); no retraining, no format
  change.
- **exact because:** RRSw/speculative sampling is exact for any q with support ⊇ p; residual
  `r=(p−q)_+/Z` corrects the distribution. Greedy lane ignores q magnitudes and commits only
  target-confirmed tokens (44/implementation_notes.md:4-6). No expert skipped, p unchanged.
- **memory delta:** ~0 MB steady (small token table; reuses candidate scratch). Total stays ≤10.7 GB.
- **gain arithmetic:** ≤6.5% of b addressable (44:8-10) → b 441.9 MB/token → 12.54 tok/s best case;
  ~2% realistic → 12.08; with TV 0.195→0.25 → 11.99 (all DERIVED from FACTS.md:128-145). Ceiling
  +3%, nowhere near 24.4.
- **dead-list check:** killed as spec 32 V2 (w0-F8a-b.md:54), spec 44 / 70 D14 (w0-F8b-a.md:9,
  w0-F8d-c.md:24), 67 (w0-F8c-a.md:27), and D24 bytes-aware drafter (w0-F8d-a.md:28). Changed
  condition: acceptance cost was unmeasurable at kill time (SESSION:47; 32-agy-r42 notes:12-13);
  the candidate-logit + p + route data now on disk makes it measurable. The ≤3-layer information
  bound (44:8-10) is unchanged, so this only buys a cheaper kill.
- **cheapest offline test:** join `draft_reference.bin` candidate ids+q to `chunk-00000.bin` top-32
  p to get per-position TV; join to `routes.jsonl` inverse slots for early-layer residency;
  compute α′=Σmin(p,q′) and the miss delta; feed b′, τ′ to `model/speed_model.py`. Kill if Δtok/s < +3%.
- **confidence:** low — hard information bound caps it at +3% before the acceptance tax; every
  prior kill's physics still holds.

### IDEA B — union-aware candidate rescoring (score bytes already read by earlier rows)
- **lens / stance:** L12 / physicist (bounded variant; expected KILL).
- **mechanism:** For positions 2..7, rescore the 16 candidates by *additional* cold expert bytes
  beyond the union of experts already scheduled by earlier verified rows (67 codex variant,
  67-decode-2x/discussion/01-codex-answer.md:13-15), then use the rescored q in the same exact RRSw
  acceptance.
- **exact because:** identical to A — any q is exact under RRSw with residual correction; no change
  to p, experts, quantisation or rows.
- **memory delta:** 0 MB (reuse existing predictor/candidate scratch).
- **gain arithmetic:** the 87% oracle figure covers *draft-only* misses and assumes zero acceptance
  cost (SESSION:47; w0-F8c-b.md:11); it would need ~70 MB of exposed reads removed to matter
  (01-codex-answer.md:15). Same byte ceiling as A: ≤6.5% → 12.54 tok/s best, ~2% → 12.08. Cannot
  reach 24.4.
- **dead-list check:** killed in 67 (w0-F8c-b.md:11) as a duplicate of the spec 44 family; no new
  physical condition — the 87% bound already assumes away the cost that the new data would measure.
- **cheapest offline test:** on `routes.jsonl`, compute per cycle the union of slots across the 8
  verify rows and how many candidate-expert reads are already in that union; kill if the marginal
  unique-miss reduction is <3% of total reads.
- **confidence:** low — same ≤3-layer information wall, plus the oracle assumption is optimistic.

## Recommendation to coordinator
Record L12 as **bounded out** for 2x: at most +3% tok/s, realistically ~0. The only way q-reweighting
could matter is full 48-layer route knowledge at proposal time, which is ruled out by 44:10 and would
require a drafter router head (D25, killed, SIXTY_LOG.md:232-236). Effort should go to lenses that
change bytes/cycle (L30/L31/L32, L17–L24) or that raise τ without a byte penalty (L10/L11) — the
frame (FACTS.md:144-147) says 24.4 needs ≤174 MB/token at unchanged τ, and L12 cannot reach that.
