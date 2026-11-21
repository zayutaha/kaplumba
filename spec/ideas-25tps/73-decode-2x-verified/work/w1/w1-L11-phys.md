# L11 — Expert-aware tree shaping (stance: physicist)

## Hard bounds first (from FACTS only)

- **τ ceiling.** Max committed tokens/cycle from spec-30 all-rows (7.97 rows) is τ=2.38 (FACTS.md:28-29). Largest possible τ gain at fixed bytes = 2.38/2.055 = **+15.8%** → 12.19 × 1.158 = **14.1 tok/s ceiling** for L11 alone. 24.4 tok/s needs 41.0 ms/token (FACTS.md:32) — unreachable by tree shaping at fixed bytes.
- **Byte requirement even at τ_max.** To hit 24.4 with τ=2.38: wall = 1000·2.38/24.4 = 97.5 ms; subtract G=32.73 ms (FACTS.md:131) → B·(1−f)/R = 64.8 ms with R=4.84 GB/s, f=0.301 → B = 448 MB/cycle → **188 MB/token** (DERIVED). Tree shaping does not move this; it needs ÷2.5 bytes (FACTS.md:31-34).
- **No free branches.** On `routes.jsonl` (MEASURED, script on saved data, 28,416 records): per (cycle,layer) the 8 candidate rows hold 43.3 distinct routed experts vs 8×10 raw; active-union (rows 0..n_active−1, n_active avg 2.97) = 20.6 experts/layer. Expected overlap of a random candidate row's 10 experts with the active union = 20.6×10/512 = **0.40 experts**. Cheapest extra candidate row still adds **4.97 new experts/layer** (mean 7.30; 16% of cycles ≤2, 43% ≤4). So a zero-marginal-miss branch essentially never exists at 2362 slots — the premise of "pick only resident experts" fails.
- **Extra-row cost.** 4.97 new experts/layer × 48 layers = 239 reads/cycle × 2.405 MB/read (FACTS.md:70) = **575 MB/cycle** for the *cheapest* extra row; τ gain ≈ +0.08/row (FACTS.md:28-29: (2.38−1.93)/(7.97−2.28)). Frame model (FACTS.md:131): B 971→1546, wall 172.9→255.9 ms, tok/s 11.9→8.3 (DERIVED). More rows destroy throughput — consistent with the dead list. Realisable L11 is therefore NOT "more rows"; it is reordering the ~2–3 rows already verified.

## Stack note (physics of the realisable part, not L11's credit alone)
A byte cut is useful only if SSD stays busy at full rate during fixed work. If other lenses deliver h=1 and R=6.69 (FACTS.md:136-142), then a −28% B cut gives wall = 0.699 GB·0.699/6.69 = 73 ms → 28 tok/s (DERIVED). But that credit belongs to the h/R levers; L11 alone caps at ~15 tok/s.

---

### IDEA 1 — Byte-marginal row scoring in the adaptive verifier (realisable core of L11)
- lens / stance: L11 / physicist.
- mechanism: In `VerifyBudget.hpp` row chooser (FACTS.md:75-76), candidates are scored E[accepted]/(a+b·R) with R = row count. Replace R with the *union miss-byte cost* of that row's experts, using the live `inverse[]` slot map already produced by the 1-layer lookahead (FACTS.md:80): cost(row) = (#kNoSlot experts in row not in current union) × 2.405 MB. Pick the ~2.3 active rows maximizing E[accepted]/miss-bytes. No change to acceptance rule, tree depth, or row count.
- exact because: the verified row set is only a proposal subset; speculative-sampling acceptance is exact for any proposal tree (FACTS.md:77-79). Changing which branches are checked changes no token value or sampling probability.
- memory delta: 0 MB (scoring uses the existing inverse[]/slot data); total unchanged ≤10.7 GB.
- gain arithmetic: Byte bound from offline data (MEASURED): cheapest extra row adds 4.97 new experts/layer vs mean 7.30 → save ~2.33×48 = 112 reads/cycle ≈ 269 MB/cycle = −28% of 971 MB/cycle. Optimistic (acceptance held constant) tok/s: B=702, wall=32.73+702·0.699/4.84=134.2 ms → 2.055/0.134=15.3 tok/s (DERIVED). Acceptance will fall (GUESS — no per-candidate acceptance probs in routes.jsonl), so realistic gain is the dead-list's +1–5% → 12.3–12.8 tok/s. No exact path to 24.4 from this lever alone.
- dead-list check: closest = "free-rider branches / unconditional tree verify" (+1–5%: FACTS.md:117, work/w0/w0-F8e-a.md:28) and "verify-width sweep" (FACTS.md:119). Changed condition: spec 73 explicitly allows multi-candidate verify (work/w0/w0-F8c-c.md:83, spec.md:20) — but mechanism here adds no branches, only re-scores existing ones. New number: cheapest extra row still costs 4.97 new experts/layer, byte ceiling 15.3 tok/s < 24.4, so the changed condition does not resurrect it as a 2x path.
- cheapest offline test: replay `routes.jsonl` inverse[] with alternative active-row choices; get E[accepted] from `~/.kaplumba/data/draft-proofreader/draft_reference.bin`. Show byte drop vs τ drop. Sabotage: force cost=R (shipped rule) and confirm the byte saving vanishes.
- confidence: low for reaching target; med that it yields a few %. Reason: byte ceiling 15.3 tok/s, and acceptance loss unquantified.

### IDEA 2 — Zero-marginal-cost branch search (expert-aware tree shaping proper)
- lens / stance: L11 / physicist.
- mechanism: At verify time, score every draft candidate branch by marginal miss bytes (resident experts from inverse[]); only verify branches whose experts are already in the arena/current union, so extra tree nodes cost zero reads. Any tree shape stays exact.
- exact because: speculative sampling is exact for any proposal tree; only which branches are proposed changes (FACTS.md:77-79).
- memory delta: 0 MB; total unchanged ≤10.7 GB.
- gain arithmetic: KILL by measurement. Expected overlap 0.40 experts/row and cheapest extra row 4.97 new experts/layer (MEASURED above) ⇒ P(zero-cost branch) ≈ 0; gain ≈ 0. Even if found, τ ceiling 2.38 → 14.1 tok/s max (FACTS.md:28-29, DERIVED), and adding any row with >0 miss cost drops tok/s (575 MB/cycle → 8.3 tok/s). Cannot contribute to 24.4.
- dead-list check: this IS "free-rider branches" (FACTS.md:117; w0-F8a-c.md:58) with a new measurement showing the free branch does not exist at 2362 slots. No changed condition helps: the 10.7 GB arena is more saturated than 15 GB, so overlap is smaller, not larger.
- cheapest offline test: script above over routes.jsonl — fraction of cycles with any extra row adding ≤0 new experts = 0. Sabotage: inject a synthetic zero-cost row and confirm the script reports a gain (proves the detector works).
- confidence: high that it is dead. Reason: 0.40 expected overlap, 0 free branches, τ ceiling 14.1 tok/s.
