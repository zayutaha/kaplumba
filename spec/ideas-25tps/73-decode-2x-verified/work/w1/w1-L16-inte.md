# w1-L16-inte — Lens L16 (drafter-side signals that predict cache-friendly cycles), stance: integrator

Read in full: WORKER-RULES, LENSES, FACTS (2ef948fa), spec.md, README.md, 67/spec.md,
70/SIXTY_SHORTLIST.md, 72/tasks.md, peer reports w1-L16-{lite,arch,cont,phys}, W0 F6-b, F8a-a/c,
F8b-b/c, F8c-c. Read-only source: `E = /Users/zayaantaha/.kaplumba/dev/wt-59-t4i`. No model, no build,
no edits outside this report.

## Integrator finding: the pair that multiplies, and the two shipped blockers

**The multiplication is fan-out, not a new signal.** One decision — how many draft rows a cycle verifies —
already fans out to three byte paths downstream:

```
   DFlash confidence  --(GPU kernel draft_verify_rows)-->  verify rows R
                                                             |-- expert union = demand reads
                                                             |-- rankedExperts -> prefetch list
                                                             `-- early-ahead / lookahead rows
```

Evidence: verify-row kernel reads only `confidence` + `costs[]` (`E/runtime/metal/kernels/decode/sampling.metal:1537-1609`);
the prefetch ranking filters unverified rows (`E/runtime/model/ExpertStore.cpp:2232`, `:2267-2275`) and passes
`verifyRows` into `appendLookahead` (`:2152`, `:3524`); read-ahead never delays demand (`FACTS.md:84`).
So L16 × L14 is *already wired*: the missing piece is what prices R.

**Blocker 1 (the enabling one): the price of a row is cache-blind.** `VerifyBudget::observe()` fits one line
`cost = a + b·R` per (lanes, constrained) from recent wall times (`E/runtime/model/VerifyBudget.cpp:218-241`,
`:199-204`), and `Runtime.cpp:2730` passes that single table into the GPU kernel via `VerifyRowsModel`
(`E/runtime/ops/DraftSelector.hpp:44-55`). A cycle whose extra rows' experts are all resident is priced the same
as one where each extra row pulls 10 misses/layer; the difference only appears *after* the fact, smeared into `b`.
The host reads back confidence, `verifyRows` and `accepted` every cycle (`E/runtime/model/Runtime.cpp:3076-3084`),
and ExpertStore holds the arena residency bitmap, but neither reaches the price at decision time. This is what
blocks every L16×L14/L13/L10 combination in the shipped stack.

**Blocker 2: the signal is late and partial.** The 1-layer lookahead's early-router scores (the engine's real
"predict future demand" signal) live in `ExpertStore.cpp:3330-3371`; DFlash's confidences are computed in the same
GPU graph as the verify decision (`Runtime.cpp:2709-2759`). They never meet. The jump from confidence to
*cache friendliness* needs the arena bitmap at that same point; no such join exists (the 10.7 GB `routes.jsonl`
has inverse slots but no candidate logits; `draft_reference.bin` has q/logits but is @15 GB — F8-L16-cont:66-71).

**Integrator verdict before ideas:** F8-L16-cont and F8-L16-arch already establish that every single-mechanism
drafter/cache predictor is live-killed (token-table @10.7 GB −2.3%, logistic scorer −3.2%, cold-score −4.1%,
D30 flat, cost-min width +1.55% <3% gate) and that the perfect-1-cycle oracle caps at 12.7 tok/s. I do not
re-propose any of them. The only untried *combination* is conditioning the row price on cache state so the
already-wired fan-out responds coherently; it is a stackable of order a few percent, not a 2x lever. FACTS.md:146-147
names the 2x levers (h, R, f, wasted bytes) and none of them is driven by a drafter-side signal.

---

### IDEA L16⊗L14⊗L21 — Cache-state-conditioned row price, fanned out to width × prefetch × early-ahead

- lens / stance: L16 / integrator (one enabling change that makes three already-wired mechanisms respond to the same cache signal, rather than three independent tweaks that add)
- mechanism: Split `VerifyBudget`'s cost table into two (or three quantile) tables keyed by a per-cycle cache-warmth bit computed at host from the arena's current inverse-slot occupancy over the last cycle's routes plus the draft's `inputTokens` seed (`E/runtime/model/ExpertStore.cpp:1054,1060,3277`). Extend `VerifyBudget::observe(...)` (`VerifyBudget.cpp:218-241`, called at `Runtime.cpp:3084`) with that bit so each table is fit from its own cycles; pass `costs(lanes, constrained, warm)` at `Runtime.cpp:2730`. The GPU argmax `expected/cost[total+i]` (`sampling.metal:1594-1603`) then automatically takes cheap extra rows on warm cycles and fewer on cold ones; because `rankedExperts` and `appendLookahead` already filter by `verifyRows`, the prefetch union and early-ahead budget follow with **no second change** (`ExpertStore.cpp:2232,2152,3524`).
- exact because: verifying a *prefix* of the draft block is exact under rejection sampling (`VerifyBudget.hpp:43-46`; `E/runtime/metal/kernels/decode/sampling.metal:1631-1648`); the choice is a stopping time on the draft's own information (`VerifyBudget.hpp:125-135`). The warmth bit changes only how many rows are priced in; it never reweights q, never changes p, never changes which of the accepted tokens is kept — greedy stays argmax-identical. Prefetch changes no values either.
- memory delta: 0 MB. Two small `std::array<float,65>` cost tables and one bit per cycle; no arena/staging/state change. Steady footprint stays 10.70 GB (`FACTS.md:17`), Cached Files unchanged by construction (fewer reads on cold cycles, not more).
- gain arithmetic (DERIVED/GUESS, from FACTS numbers only):
  - BASE B = 472.6 MB/token × τ 2.055 = **971 MB/cycle** (`FACTS.md:14-15`). FRAME wall = 32.73 + 0.971×0.699/4.84×1000 = **173 ms/cycle** ≈ observed 168.2 (`FACTS.md:131,15`).
  - Cache-blind width alone is MEASURED **49.18 → 48.42 ms/token = +1.55%**, below the 3% gate (`work/w0/w0-F8c-c.md:63`); prefetch-only was flat (D30: 9.095 vs 9.055, `72/tasks.md:30-33`). The changed condition is not either input alone but the *shared price*: warm cycles buy rows whose experts are resident (≈0 extra SSD bytes → τ rises at constant B), cold cycles buy fewer rows and hence a smaller prefetch union.
  - Informal ceiling: spec-30 all-rows gives τ 2.38 vs prod 1.93 (+23%) at 237 vs 112 ms/cycle (`FACTS.md:28`). If warmth lets at most ~25% of cycles go wide while the rest stay at 2–3 rows, expected τ gain ≲ +6%, with B roughly flat; combined with the ≤12.4% unused-prefetch pool (`FACTS.md:13`, FRAME "−12.4% bytes → 13.2 tok/s", `FACTS.md:142`) the realistic band is **12.4–13.4 tok/s**. To 24.4 needs ≤185 MB/token (`FACTS.md:33`) — a ÷2.56 byte cut; this lever is ≈2–8% of that. GUESS.
- dead-list check: closest = "70 cost-min verify width per cycle" KILL (1.55% <3%, sabotage W=8 → 63.85 ms/token, `w0-F8c-c.md:63`) and D30 PLE/lookahead prefetch KILL (hit +5 pt, reads −10%, tok/s flat, `72/tasks.md:30-33`); also "26-h4 confidence-truncated verify block" KILL (τ −5% offsets bytes +2–3%, `w0-F8a-a.md:83`). Specific changed condition: all three used a *cache-blind*, wall-time-only price and changed one thing (width, or prefetch); here a single cache-conditioned price drives width **and** the already-coupled prefetch/early-ahead union simultaneously. This is the fan-out that the old measurements never exercised. Caveat honestly noted: if a kill agent shows the width-only 1.55% already absorbed this coupling, the idea dies at the same gate.
- cheapest offline test: one Python stream over `69…/t3/oracle/routes.jsonl` (592 cycles × 48 layers, inverse slot per row, `FACTS.md:101-103`): (a) replay LRU@2362 to get per-cycle residency; (b) for each cycle compute the union of experts for R=2 vs R=4 and the fraction already resident — require a *bimodal* distribution (warm cycles ≫ 90% resident, cold ≪ 50%), else the bit has no signal; (c) apply `draft_verify_rows`'s argmax rule with cost = const for warm and cost = a+b·R for cold, and report MB/cycle and tokens/cycle via FRAME. Sabotage: replace the warmth bit with a random/permuted one — the gain must vanish. No model load; <5 min. (A 10.7 GB capture joining confidence + accept + inverse slots is NOT FOUND, so use LRU-replayed residency as the bit and label the result a bound, not a live forecast.)
- confidence: **med-low** — the fan-out is real and the enabling change is ~20 lines, but the width-only economics were already below the 3% bar and the cache-conditioning bit has never been measured at 10.7 GB.

---

### IDEA L16⊗L13 — Acceptance-history / confidence gate on rows whose experts are read but never committed

- lens / stance: L16 / integrator (pair the drafter's *acceptance signature* with the byte waste of rejected rows — a different handle from predicting hits, and one the opcode set already exposes)
- mechanism: `Runtime.cpp:3076-3084` already reads back per-lane `confidence`, `verifyRows` and `accepted` at the end of every cycle. Add a tiny online model: expected accepted rows for the next cycle from (a) last cycle's accepted count per position, (b) this cycle's confidence vector (the same 7 confidences the verify kernel uses), (c) the cache-warmth bit from Idea 1. Feed it as the `expected` term of the `draft_verify_rows` argmax (`sampling.metal:1594-1603`) by lowering the price of early rows and raising it for late rows on cycles predicted to reject early — i.e. let the existing argmax choose a 1–2 row prefix instead of a fixed 3–4 there. Because prefetch filtering already follows `verifyRows`, the rejected rows' experts disappear from both demand and prefetch in the same cycle.
- exact because: a prefix of the draft block is verified and accepted with the unchanged `u·q < p` rejection rule and residual resampling (`FACTS.md:77-79`; `sampling.metal:1649-1672`); fewer verified rows can only shorten the committed prefix, never change the distribution over it. Greedy (temp 0) is unaffected in output. The gate reads only past cycles' accepted counts and current draft confidences — no target output from the current cycle.
- memory delta: 0 MB (7 floats of acceptance history + one small table; drafter's 0.523 GB unchanged, `FACTS.md:56`). Total ≤10.7 GB, Cached Files not increased (fewer reads).
- gain arithmetic (DERIVED/GUESS): acceptance is 80.5% at ~1.31 drafted tokens/cycle (`FACTS.md:15`), so ~19.5% of verified rows are rejected and their expert unions are read for nothing (`FACTS.md:79`). Per-year worst case: if ~1.055 extra rows/cycle (`FACTS.md:15`) and one row's union is a material share of 971 MB/cycle, halving the rejected-row reads on the subset of cycles predicted cold is worth a few percent of B → via FRAME (`FACTS.md:131`) a few percent of tok/s; band **12.4–13.2 tok/s**. No path to 185 MB/token. GUESS — the per-row byte share is NOT FOUND at 10.7 GB, so this must not be quoted as a forecast without the offline test.
- dead-list check: closest = "54% unused speculation 'just turn off'" KILL net **−5.4%** (`w0-F8c-c.md:60`) and "26-h4 confidence-truncated verify block" KILL (`w0-F8a-a.md:83`); also "67-c drop low-confidence spec reads" KILL (best net −0.46 ms/cycle at T=0.05, −12.0 at T=0.10, `w0-F8a-a.md:97`). Changed condition claimed: those killed by *removing speculation*, losing τ; here the row prefix is still chosen by the exact acceptance-optimal argmax, with acceptance **history** (not confidence alone) and cache state shifting its price, so warm/high-acceptance cycles keep their rows. If the offline test shows the argmax already saturates (auto ≈2.28 rows, `w0-F8c-a.md:70`), this dies at the same <3% gate.
- cheapest offline test: `spec/splash-exactness-recheck/evidence/{T,auto}/cycles.jsonl` (@15 GB; fields `verified`, `retained`, `accepted`, per F9-b:29) joined to `routes.jsonl` expert unions at 10.7 GB only as a labelled cross-config GUESS. Learn the next-cycle accepted-count predictor from past cycles only, apply the `draft_verify_rows` argmax, and count bytes saved on rows past `retained`. Sabotage: shuffle the acceptance history — saving must collapse. Kill if saved bytes <3% or τ falls more than bytes saved. Cannot be a *verified* 10.7 GB gain without a new joined capture (NOT FOUND).
- confidence: **low** — tight dead-list cluster, cross-config data, and the width economics already measured sub-gate; worth one offline kill pass, not a GPU slot.

---

## Net to coordinator

- The only genuine integrator contribution here is **one cache-conditioned row price that feeds width, prefetch and early-ahead together** (Idea 1). It is an *enabler*: any future L10/L11/L12/L14 idea that needs rows to be cheap on warm cycles needs this change first. Today's shipped stack blocks it at `Runtime.cpp:2730` / `sampling.metal:1594-1603`.
- Neither idea reaches 24.4 tok/s; combined they are a few-percent stackable at best (≈12.4–13.4 tok/s), consistent with every peer L16 report. L16's information ceiling (perfect 1-cycle lookahead: 12.7 tok/s, F8-L16-cont:26-33) is far below 24.4.
- Do not spend a model-loading A/B slot on either until the offline sabotage-backed test shows >3% MB/token reduction on `routes.jsonl`. Spend the 2x budget on the h/R/f levers FACTS.md:146-147 names, which no drafter-side signal touches.
