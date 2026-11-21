# L15 (near-deterministic tokens verified cheaply) — integrator

## Headline

The direct lens is **already shipped**, so "verify near-deterministic tokens more cheaply" has no headroom to give.
The integrator's contribution is a different use of the same signal: **drafter confidence q is a target-independent,
pre-forward prediction of which verify rows will be retained**, and the shipped stack spends it in exactly one place
(the row chooser's logistic model, `VerifyBudget.hpp:88-92`). Two cross-lens pairs are worth sending to R4/R5:

- **A: L15 × L21/E** — spend q on *read-ahead ranking* instead of only on row count. This is the only byte-cut lever
  L15 can still touch (the 80.78 GB / 12.4% unused prefetch, `FACTS.md:13`), and it is multiplicative with the h+R
  stack: worth **+1.0 tok/s alone (13.2)** but **+2.8 tok/s inside h+R (20.3 → 23.1)** (`FACTS.md:141-142`).
- **B: L15 × L12** — partition cache-aware proposal reweighting by confidence: leave the 60–72% near-certain
  positions untouched (protecting τ) and reweight only diffuse positions, where the rejected-row bytes live.
  Falsifiable offline; confidence **low** because L12 has no measured gain here and D30 is a warning.

Neither reaches 24.4. The integrator bottom line matches L17-inte: L15 is a *byte-cut helper* for the
`h=1 + R6.69 − bytes` combination, not a stand-alone path, and 24.4 additionally needs **f** (`FACTS.md:144-147`).

## What today's shipped stack does that blocks this lens (the integrator question)

1. **Near-determinism is already consumed.** The sampled prior's comment is literally L15's premise —
   "later ones only at a near-certain confidence" (`VerifyBudget.hpp:88-92`); each label is a proposal at a
   `position` with confidence logit `feature` (`VerifyBudget.hpp:94-99`), fitted at `VerifyBudget.cpp:34-39,126-140`.
   The adaptive chooser maximises E[accepted]/cost with this model (`FACTS.md:74-76`) and is ON in the shipped config
   (`~/.kaplumba/bin/splash-chat:46`). There is no unclaimed "cheap verify" left in the row budget.
2. **Acceptance needs target p, which needs every expert read.** The rule is `u·q < p` with residual resampling
   (`FACTS.md:77`, `sampling.metal:1644-1672`); a high q cannot remove a read or a layer, only a row. This is why
   L15-phys's ceiling (+15.8% under an impossible assumption) is so far below +100% (`w1-L15-phys.md:1,11-16`).
3. **The exact row rule is flag-gated OFF and costs more rows.** `SPLASH_VERIFY_SEQUENTIAL_SAMPLED` is implemented,
   unit-tested and off; the shipped global argmax is labelled "(not exact)" in the source
   (`Runtime.cpp:2731-2732`; `w1-L15-arch.md:5,26-27,44`). Any idea that leans on confidence-based *row trimming*
   first has to pay the compliance tax (+4.9% rows, MEASURED offline, `w1-L15-arch.md:26`) — and the cost seed is from
   12 GB / 4 GB configs (`VerifyBudget.cpp:17-25`), so at the colder 10.7 GB arena the threshold
   `(cost(2)−cost(1))/cost(1)` (`VerifyBudget.cpp:142-148`) is if anything larger, not smaller. No free compliance.
4. **Read-ahead already filters by the row budget, but not by per-row confidence.** `rankedExperts` skips inactive
   rows via `verified[row/8] >= …` (`ExpertStore.cpp:2231-2233`) and ranks surviving experts by router weight
   `weights[at] + 100` only (`ExpertStore.cpp:2242`). Confidence is produced by the drafter and already copied to
   the host after verification (`Runtime.cpp:3076-3078`), so the prefetch decision has no new *computation* to do —
   only a host hand-off, which is the overhead risk (AGENTS.md §8: "No overhead margin" — profile before adding
  machinery).
5. **Two other L15 pairings are already claimed or killed.** q-gated "start compute on arrival" is L17-inte idea C
   (`w1-L17-inte.md:88-107`); deeper lookahead, hot-pin/LRFU/frequency replacement, wavefront/free-rider branches
   and confidence truncation are all on the dead list (`FACTS.md:115-122`; `w0-F8a-a.md:83`).

---

### IDEA A — q-weighted read-ahead ranking (L15 × L21/E)

- lens / stance: L15 × integrator. The confidence signal the row chooser already uses is handed to a second consumer
  (the read-ahead ranker), so the pair multiplies: the same 12.4% wasted bytes become +1.0 tok/s at h=0 but +2.8
  tok/s at h=1/R6.69.

- mechanism: In `ExpertStore::Impl::rankedExperts` (`ExpertStore.cpp:2225-2252`) each active row currently contributes
  `weights[at] + 100.0f` to every routed expert's score (`ExpertStore.cpp:2242`). Supply the per-position confidence
  already read at `Runtime.cpp:3076-3078` (`DecodeTensor::VerifyConfidence`, copied into `observed[lane].confidence`)
  to the early-ahead path at `ExpertStore.cpp:2144-2168`, and multiply each row's vote by P(retained | q) from the
  shipped logistic acceptance model (`VerifyBudget.cpp:34-39,126-140`), recomputed from q at the time the drafter's
  block is available. Rows with q below the model's near-certain threshold contribute ~0 and stop consuming the
  10-expert prefetch budget (`SPLASH_EXPERT_PREFETCH_LIMIT=10`, `splash-chat:35`); demand reads, verify rows and the
  acceptance test are untouched. The engine already instruments the target quantity as `use.unusedPrefetchBytes`
  (`ExpertStore.cpp:1293,3054`) and logs it (`ExpertStore.cpp:2417-2423`), so the effect is directly measurable
  without new counters. This *subtracts* speculative bytes — it is not another prefetch-accuracy idea.

- exact because: read-ahead only changes **when** a non-resident expert is fetched; the exact pass still reads its
  own union of verified rows and rejects/accepts with the unchanged `u·q < p` rule (`FACTS.md:77,84`). Dropping a
  speculative read cannot change any token, any retained row, or any sampling probability — it can only turn a hit
  into a demand miss. No q is substituted into acceptance; the shipped q is used unchanged.

- memory delta: **0 MB** — no slots, buffers or state change. If fewer speculative reads land in `READ_CACHE`
  (`splash-chat:42`), Cached Files may *fall*, which is permitted (the rule is that it must not rise).

- gain arithmetic: frame `wall_cycle = G + B(1−f)/R`, G = 32.73 ms, R = 4.84 GB/s, f = 0.301, B = MB/token × τ,
  τ = 2.055 (`FACTS.md:131,15`). Baseline check: 472.6 × 2.055 = 971 MB/cycle → 32.73 + 0.971×0.699/4.84×1000
  = 172.9 ms → 11.89 tok/s (measured 12.19; within ±5%). Unused prefetch is 80.78 of 650.76 GB = 12.4% of all
  reads (`FACTS.md:13`). If q-gating removes fraction x of it, B → 971×(1−0.124x):
  - x = 0.5: 910.6 MB/cycle → 164.2 ms → **12.51 tok/s** (+0.32, DERIVED);
  - x = 1.0: 850.7 MB/cycle → 155.6 ms → **13.2 tok/s** (+1.0, DERIVED; matches `FACTS.md:142`).
  Multiplicative part: inside the shipped-frame stack h=1, R=6.69 the same byte cut is 20.3 → **23.1 tok/s**
  (`FACTS.md:141-142`), i.e. +2.8. The x that q actually achieves is **GUESS / NOT FOUND** — no offline number exists
  for P(retained | q) at 10.7 GB, which is why the offline test below is the R5 gate.

- dead-list check: closest kills are **72 D30** ("hit +5 pt, MB/token 450→452, tok/s 9.095 vs 9.055",
  `FACTS.md:25`; `w0-F8d-a.md:34`) and the prefetch family 05/09/11/14/36/38/39/46
  (`FACTS.md:115-117`). Changed condition, two parts: (i) every killed idea *added* or re-scored predictions to raise
  hit; this one *removes* bytes using per-row q, a signal `rankedExperts` does not read today
  (`ExpertStore.cpp:2242`); (ii) D30's custom binary lacked READ_CACHE so f = 0, while the shipped config has it
  (`FACTS.md:23`, `splash-chat:42`). The measured 12.4% unused-prefetch number and its in-engine counter
  (`ExpertStore.cpp:3054`) did not exist when those kills were made. If the offline test shows q barely separates
  retained from rejected rows, the changed condition fails and this rejoins the dead list.

- cheapest offline test: (1) On `~/.kaplumba/data/draft-proofreader/draft_reference.bin` (3,154 cycles × 7 positions
  × 16 candidates of token-id/logit/q; `index.json:21-30`, parse as in `w1-L15-phys.md:59-69`) joined by cycle to
  `spec/splash-exactness-recheck/evidence/auto/cycles.jsonl` (`verified`, `retained`, `accepted` per cycle; line 2),
  fit P(row retained | top-1 q) and report the fraction of rows with q below the near-certain threshold that are
  nevertheless retained. (2) Replay `spec/ideas-25tps/69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl` (592 cycles
  × 48 layers, 8 rows × 11 routes; `FACTS.md:101-102`) through the row-budget filter at `ExpertStore.cpp:2232` and
  the 10-expert ranker at `:2242`, scoring current weights-only vs q-weighted; count prefetch bytes by
  `unusedPrefetchBytes` logic (`:3054`). Caveat: routes are @10.7 GB, q/retention @15 GB — transfer only the
  *ratio* x, never absolute bytes. Sabotage: set all q = 1 (or shuffle q across positions) and confirm x → 0 and
  the two rankings become identical; otherwise the script proves nothing.

- confidence: **med** on exactness and mechanism (0 MB flag/policy change, prefetch-only), **low-med** on gain —
  the byte-cut cap is source-backed, but whether q separates retained rows enough to matter is unmeasured.

---

### IDEA B — confidence-partitioned cache-aware proposal (L15 × L12)

- lens / stance: L15 × integrator. Plain L12 ("reweight q toward cache-resident tokens") pays its τ cost at every
  position; L15 says 60–72% of positions already have q ≥ 0.999 (`w1-L15-phys.md:33`), where reweighting can buy no
  hit and can only lose τ. Partitioning makes the two mechanisms multiply instead of compete.

- mechanism: keep the shipped drafter and `SPLASH_DRAFT_MATCH_SAMPLER=1` (`splash-chat:46`) unchanged. At sampling
  time, for positions whose top-1 q is below the near-certain threshold used by `kSampledPrior`
  (`VerifyBudget.hpp:88-92`), apply L12's resident-expert bonus to the sampled candidate distribution and feed the
  *reweighted* q into the same acceptance test `u·q < p` (`FACTS.md:77`); leave high-q positions at q = 1 unchanged.
  The expert residency map already exists in the arena (`blocks[].slot`, `ExpertStore.cpp:2401`). Verify rows and the
  row chooser stay as shipped. This moves the proposal mass only where the unwanted bytes are — the 19.5% rejected
  rows (`FACTS.md:13`; `w1-L15-phys.md:10-11`).

- exact because: rejection sampling with residual resampling is exact for **any** proposal q as long as the same q is
  used in the acceptance test (`sampling.metal:1644-1672`; `VerifyBudget.hpp:42-46`, which states verifying a prefix
  is exact under rejection sampling). Reweighting at sampling time is not drafter retraining (`spec.md:19`); it is the
  standard speculative-sampling guarantee that L12 relies on. The gating rule depends only on the drafter's own q,
  not on target output, so it cannot bias the retained-token distribution. **Kill risk:** the engine must actually
  accept a q different from the sampler's truncated q — verify `sampling.metal:1644-1672` reads q from the buffer
  the reweight would write; if q is recomputed inside the kernel, this idea needs code there and is not a flag.

- memory delta: **0 MB** (a residency lookup and a reweight in the sampler; no new table). If hit rises, READ_CACHE
  may hold more useful pages, but Cached Files must stay ≤ today's — if it grows, the idea fails A3, not just R4.

- gain arithmetic: no measured L12 gain exists on disk, so only a bound. D30's custom binary got hit +5 pt and reads
  −10% with **f = 0** and tok/s flat (`FACTS.md:25,23`). Transferring just the read cut to the shipped stack:
  B → 971×0.90 = 874 MB/cycle → wall = 32.73 + 0.874×0.699/4.84×1000 = 159.0 ms → **12.93 tok/s** (+0.74, DERIVED
  from a @15GB/GUESS transfer, not a measured 10.7 GB gain). The τ cost of reweighting is **NOT FOUND**; restricting
  it to the ~30–40% low-q positions is what keeps τ from falling, but that claim is GUESS until the offline test runs.
  Inside h=1/R6.69 the same 10% byte cut is worth ~+2.4 tok/s (DERIVED from `FACTS.md:141-142`), again the
  multiplicative result the integrator is looking for.

- dead-list check: closest are **D30** (prefetch/hit null, above) and **38 logistic scorer** — "raised precision but
  never measured f" (`w0-F8a-a.md:98`, `w1-L17-inte.md:78-79`). Changed conditions: (i) D30/38 moved *prefetch or hit
  scoring*, this changes the *proposal distribution* and hence both bytes and τ — a different mechanism; (ii) both
  were measured without READ_CACHE on the D30 binary, whereas the shipped config has it (`splash-chat:42`), which is
  exactly the term the speed model says was missing (`FACTS.md:23-25`). If the offline test shows the reweight's τ
  loss exceeds the byte gain at f = 0.301, the idea is dead without a live run.

- cheapest offline test: on `draft_reference.bin`, simulate the exact accept rule for (a) shipped q and (b) q
  reweighted by the resident-expert mask, restricted to positions with q below the near-certain threshold; compute
  τ = retained tokens / verified rows and require no drop. On `routes.jsonl`, replay the shared pool at 2362 slots
  (`FACTS.md:53,91`) with the reweighted proposal to count demand bytes; report MB/token and hit. Sabotage: apply the
  reweight to *all* positions and confirm τ drops (reproducing the known L12 risk) while the partitioned version
  does not; also force the residency map all-resident and confirm the byte gain vanishes. Requires confirming from
  `sampling.metal` that q is writable at accept time — if not, KILL before any model run.

- confidence: **low** — exactness is standard and the partition is cheap, but there is no measured L12 gain here,
  D30 is a strong warning, and engine support for a reweighted q is unverified.

---

## Bottom line (integrator)

- L15's own mechanism (near-certain confidence → fewer rows) is shipped in the adaptive prior, and its exact variant
  costs +4.9% rows (`w1-L15-arch.md:26`). The lens adds ~0 to 2x on its own.
- The two cross-lens pairs above reuse the same confidence signal where it is *not* yet consumed — prefetch ranking
  (A) and, more speculatively, proposal shaping (B) — and both target the byte-cut family that `FACTS.md:146-147`
  names second after h/R.
- A alone is +1.0 tok/s at h=0 but +2.8 inside h+R; even at 100% of the 12.4% unused prefetch the stack reaches only
  23.1 (`FACTS.md:142`), so **f must rise too** (`FACTS.md:144`, `w1-L17-inte.md:110-113`). L15 does not change that
  conclusion; it supplies one of the pieces.
- A is the only record I would send to R4/R5 first: it is exact by construction, 0 MB, has an in-engine counter for
  its target quantity (`ExpertStore.cpp:3054`), and its changed-condition argument against D30 is concrete. B should
  first be filtered by the single source check on `sampling.metal` (is q writable at accept time?).
