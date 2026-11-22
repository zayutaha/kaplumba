# Spec 79 — path to 95% drafter acceptance (worker report, 2026-11-22)

**Read-only.** No model load, no build, no engine edit, no git write, no new hardware, no
output-changing idea. Inputs: the read-only specs, the 6275-record dump, the drafter
safetensors, the engine source. Scripts: `bench/`. Raw numbers: `bench/*.json`.

**Labels.** `M` = MEASURED (value read from a file, path:line cited, or produced by a
script in `bench/` and saved to JSON); `D` = DERIVED (arithmetic on M numbers, formula
stated); `G` = GUESS (estimate, no measurement). Every number below carries a label.

---

## 0. VERDICT (leads, as required)

> **0.95 per-position acceptance is not a defensible prediction. The highest defensible
> target is α₁ ≈ 0.86 (range 0.82–0.90, `D` from §3 + §2), worth ≈12–13 tok/s (`D`, §4),
> not the 15 tok/s that α=0.95 would buy.**
>
> ```text
> today:        α₁ 0.713 ──► 10.1 tok/s   (K=2)          [M/D]
> achievable:   α₁ 0.82–0.90 ──► 11.4–13.0 tok/s (K=3–5) [D]
> 0.95 dream:   α₁ 0.95 ──► 15.1 tok/s (needs K≈8)        [D]
> hard wall:    support ceiling on today's 16 candidates = 0.9599 [M/D, spec 78]
> ```
>
> Three reasons, in order of weight:
> 1. **The offline information probe cannot beat the drafter that already exists.** Every
>    honest held-out probe built from the dump + drafter weights lands at α₁ = 0.71–0.73
>    (`M`, §3), the same as today's q (0.713, `M`: spec 78 `evidence/report.md:91`). A
>    flexible probe reaches α₁ = 0.94 on training requests but only 0.64 held out (`M`),
>    proving the dump (19 requests) is far too narrow to establish a tighter bound. The
>    0.98 support ceiling (`M`) is a ceiling on the *candidate list*, not evidence that a
>    same-size drafter can hit it.
> 2. **Nobody reports 0.95 on chat.** Best published chat acceptance length at T≈1 is
>    τ = 3.8–5.4 (`M`: DFlash / EAGLE-3 tables, §2), implying an effective chain α ≈
>    0.74–0.82 (`D`). The 0.95 bar has never been reported for a same-size drafter on
>    sampled chat (`M` — search of the primary papers in §2).
> 3. **Four prior fine-tunes plus my selector check rule out the cheap fixes.** ft3 soft-KL
>    +0.8%, ft4/ft4b −0.1% (`M`: `splash-drafter-ft3/evidence/result.md:3`,
>    `splash-drafter-ft4/evidence/result.md:13,31`). The engine selector changes q by only
>    Δα = 0.0092 at position 1 (`M`, §1), so "we trained the wrong head" is a small cause
>    at j=1, not the main wall.
>
> **Decision:** run ONE plan — selector-exact distributional distillation with
> training-time-test conditioning and a 1M-token corpus (§4). Gate hard at 200k tokens:
> if held-out α₁ < 0.78, kill; 0.95 is unreachable on this box and the effort should move
> elsewhere. No output changes, no memory growth (same 81 tensors, same 0.523 GB), no
> new hardware.

---

## 1. R1 — why ft3 (soft KL) moved τ by only ~1%

ft3 fact: LoRA r=32, α=64, lr 3e-5→1e-5, 12k steps / 47 min, objective
`(1−0.5)·CE + 0.5·0.49·softCE(top-32, T=0.7)` on decode records; val τ(R=4)
2.685 → 2.707 = **+0.8%** (`M`: `splash-drafter-ft3/evidence/result.md:3-17`;
`ft3_train.py:32-35,74-77,101,113-115,158-162`). The gap is content, not calibration
(99.2% vs 0.8%, `D`: spec 78 `evidence/report.md:233-235`).

**Ranked causes** (rank = how much of the missing 0.24 α they plausibly explain):

| # | Cause | Evidence (path:line) | Cheapest check | My rank reason |
|---|---|---|---|---|
| **1** | **Too little / too narrow data.** ft3 trained on 200,398 decode tokens from only 210 prompts (60 held out) (`M`: `splash-drafter-data-200k/evidence/collect.md:6-9,12`); the earlier T5b attempt used 20k tokens / 33 prompts (`M`: `splash-drafter-postmortem/evidence/postmortem.md:8,25`). My R3 probe with 19 requests overfits catastrophically — train α₁ 0.94, held-out 0.64 (`M`: `bench/probe_results.json`) — and *no* out-of-sample probe beats today's q (`M`: `bench/probe_cv_results.json`). | Learning curve: train on 25% / 50% / 100% of a **new** 1M-token dump, report held-out α₁ at each; if still rising at 100%, data-bound. | The only cause with direct new evidence: held-out α collapses when request diversity is low, and 210 prompts is only 10× the 19 that broke my probe — yet ft3 still gained just +0.8%. |
| **2** | **Train/eval q mismatch + untrained selector/edge table.** ft3 loss is on raw `logits` (`M`: `ft3_train.py:74-77`); the scored τ uses `model.candidate_selector.select(...)` (`:84-89`). LoRA targets are q/k/v/o/gate/up/down/fc only — the selector projection and the 2×248320×256 predecessor/successor codebooks are **not trainable** (`:32`; weights: `candidate_selector.*` in `config…/model.safetensors` header). ft4 explicitly suspected this (`M`: `splash-drafter-ft4/evidence/result.md:18`), and ft4b, which *did* use selector q, still failed (`:21-31`). | **Already partly done (MEASURED, `bench/r1_selector_check.json`):** selector q α₁ = 0.7280, raw-logit softmax(T=0.7, top-p 0.8) on the same 16 candidates α₁ = 0.7188; argmax differs on 6.85% of rows. Δα = **0.0092** (`D`; without top-p filtering the two are within 0.0024). Next check: repeat at positions 2–7, where `sampling.metal:1287-1295,1354-1389` chains the predecessor through the codebooks. | Real at j≥2 (edge table chains), **small at j=1** — my measurement rules out the simple version of this hypothesis. This is why it ranks below data. |
| **3** | **Parallel block cannot condition on its own drafted tokens at the feature level.** Drafter is non-causal (`M`: `…/config.json:30` `is_causal:false`), 8 query rows / 7 proposals in one pass (`M`: `wt-59-t4i/runtime/metal/abi/ExecutionGeometry.h:5,6`; `DFlashDraft.cpp:333-345`). Only the *selector* chains predecessors via a rank-256 bilinear edge (`M`: `sampling.metal:1287-1295,1302-1338,1354-1389`). Spec 78's conditioning split: at j=2 a mismatch costs 0.219 α but occurs in only 2.1% of valid cycles → ≤0.005 of the mean (`M/D`: spec 78 `report.md:162-175`). | Offline from the dump: recompute j=2/3 q with true drafted-prefix conditioning vs blind; compare `Σmin(q,p)` (requires resurrecting a trainer, ~1 day). | Structurally real, but the only R1-valid measurement puts the j=2 contribution at ≤0.005. j≥3 has no R1-valid data — this is an *unknown*, not a proven cause. |
| **4** | **LoRA r=32 capacity vs full fine-tune.** `M`: `ft3_train.py:101`; full FT costed ~12 GB peak but never run (`M`: `splash-drafter-postmortem/evidence/postmortem.md:34`); one-batch overfit test passed (loss 9.60→0.00, τ 1.46→2.29, `M`: `:38`). | 1k steps at r=128 or full FT; compare held-out α₁. If flat, capacity is not the wall. | Capacity to fit one batch exists; the failure is generalization, so rank 4. Still worth testing because distributional matching needs more representational freedom than token CE. |
| **5** | **Too few steps / wrong LR.** `M`: `ft3 result.md:6,15-17` — τ flat from step 2000 (2.680) to 12000 (2.707); postmortem: "do not repeat with more steps" (`M`: `:32-33`). | lr sweep {1e-5, 3e-5, 1e-4} at 2k steps on held-out α₁. | Explicitly measured flat; a pure LR/steps fix is ruled out. |
| **6** | **Feature-tap mismatch.** Drafter reads target layers 5/15/25/35/45 (`M`: `…/config.json:15-21`; `ModelDescriptor.mm:712-718`); dump stores exactly those 5 (`M`: `index.json:5-9`). Layer ids match. The *projection/context-ring* path in the deleted trainer is unverifiable (`M`: `ft3_train.py:70-73` calls `build_context_kv`). | Compare a dump feature row with a freshly captured one (needs a 1-run model load); checksum the tap config in the dump header (already matches). | Layer ids match exactly; low probability, keep as a paranoia check. |

**ft4-specific bug (not a cause of ft3):** held-out surrogate loss *rose* 0.701→0.745
while τ stayed flat (`M`: `splash-drafter-ft4/evidence/result.md:5-13`); ft4b used
"candidate-selector q … chained alpha" and still got no gain (`:21-31`). This says the
ft4 surrogate was mis-specified, not that the α objective is wrong.

**What R1 rules out:** calibration / sampler flags (spec 78 `report.md:157-160`; spec 77
`report.md:75`), mode-seeking (ceiling 0.902, `M/D`: spec 78 `report.md:139`), and
"just train longer" (ft3 curve). The remaining wall is **data diversity × objective ×
conditioning**, with data first.

---

## 2. R2 — best published acceptance for same-size drafters on chat

Primary sources (all `M`: table values read from the papers):

| Method / source | Workload | T | τ (acceptance length) | implied effective α (`D`) |
|---|---|---|---|---|
| EAGLE-3, arXiv:2503.01840 Table 1 | MT-Bench, Vicuna-13B | 1 | 5.42 (speedup 4.57×) | 0.822 |
| EAGLE-3, same | MT-Bench, LLaMA-Instruct 3.1 8B | 1 | 4.24 (3.07×) | 0.767 |
| EAGLE-3, same | MT-Bench, Vicuna-13B | 0 | 6.65 (5.58×) | 0.862 |
| DFlash (5-layer, block 16), arXiv:2602.06036 Table 1 | MT-Bench, Qwen3-8B | 1 | **3.80** (2.47×) | 0.738 |
| DFlash, same | MT-Bench, Qwen3-8B | 0 | 4.24 (2.75×) | 0.767 |
| DFlash 5-L ablation, same paper Table 6 | MT-Bench, Qwen3-4B | 0 | 3.37 (2.35×) | 0.718 |
| This project today (`M`: spec 78 `report.md:91`) | sampled chat dump, T 0.7 / top-p 0.8 / top-k 20 / presence 1.5 | 0.7 | α₁ = 0.7132 directly | 0.713 |

**Has ≥0.95 per-position acceptance ever been reported on sampled chat at T≈0.7? No.**
Plainly, from the primary papers:
- Neither EAGLE-3 nor DFlash reports a per-position α at all in the table text; both report
  τ and speedup. EAGLE-3 Figure 7 plots `n-α` but gives no numeric values in the article.
  The "effective α" column above is **DERIVED** by solving `τ = (1−α^(k+1))/(1−α)` for a
  constant-α chain with k = 16 proposals (`bench/ledger.py`). Caveat: both use trees/blocks
  and a bonus token, so this is an *effective* per-token rate, not the engine's exact
  `Σmin(q,p)`; it is the only apples-to-apples public proxy.
- Best chat numbers correspond to α ≈ 0.74–0.85 (`D`). Higher τ values (6–8) are on math
  and code, not chat (`M`: DFlash Table 1), and even those are τ, not per-position α ≥ 0.95.
- A 2026 follow-up reports that acceptance length of DFlash / EAGLE-3 / PARD *degrades with
  generation length*, approaching 1 (no speedup) after a few thousand output tokens
  (`M`: arXiv:2605.09329 §1), and that DFlash's per-position acceptance *decreases
  monotonically* along the draft block (`M`: arXiv:2607.19223 §4.2). Our own dump agrees:
  α drops from 0.713 at j=1 to 0.133 at j=7 (relaxed, `M`: spec 78 `report.md:95,183`).
- Secondary blog claims "acceptance rate 0.8–0.9" for EAGLE-3-class systems
  (`M`: appscale.blog, aiengineeringfromscratch.com) — still below 0.95. A 0.9 α is a
  *rounder* number than any primary chat table supports; treat 0.82–0.86 as the honest
  published band.

---

## 3. R3 — offline information bound from the dump

**Question:** from the 6275-record dump (target features of the previous position + the
anchor token + the drafter's own candidates/logits), how well can the verifier's
post-filter distribution p be predicted, and what α₁ does that give out of sample?

**Built:** `bench/explore.py`, `bench/probe.py`, `bench/probe_cv.py`. Join per spec 78
§1: draft cycle with anchor `a` → chunk record `(req, a+1)`; the features there are target
capture while processing `a` (`M`: `index.json:4`), i.e. exactly what the drafter sees.
All 3154 cycles join (`M`: `bench/explore.py`). p on the 16 candidates is read from the
verifier top-32 (`M`: `index.json:11-12`). Token vectors come from the drafter's own
`candidate_selector.predecessor_codebook` (256-dim bf16, memmap-sliced, never loaded whole).

**Result A — out-of-sample (leave-one-request-out, 19 folds, every hyper-parameter chosen
on a second held-out request).** `M`: `bench/probe_cv_results.json`:

| Probe (input → q over 16 candidates) | held-out α₁ |
|---|---|
| Today's engine q (stored selector q) | 0.7280 |
| Best: temperature on the drafter's raw logits (T fit on train) | **0.7293** |
| Ridge on [raw logits, 128-d feature projection] → log p | 0.7166 |
| Ridge on features only | 0.7117 |
| kNN on features (k=1/20) | 0.594 / 0.623 |
| Support ceiling (same held-out rows) | 0.9797 |
| Mode ceiling (same held-out rows) | 0.8959 |

**No probe beats the shipped drafter.** Best out-of-sample gain over today's q is
+0.0013 (`D`), well inside fold noise. Support ceiling 0.9797 here vs 0.9599 in spec 78
is a denominator effect: spec 78 averages over all 3154 cycles, this table over the 3088
where the 16 candidates carry any p mass (`D`: 0.9592×3154 = 0.9797×3088).

**Result B — why the bound cannot be tightened offline.** With a single 70/30 request
split, a bilinear features×codebook probe and a 1-hidden-layer MLP reach train α₁
0.862 / 0.941 but held-out α₁ **0.232 / 0.638** (`M`: `bench/probe_results.json`); the
MLP gradient also overflows (float32, `M`: script stderr). The dump has **19 requests and
6275 records** (`M`: `index.json:15`, `bench/explore.py`) — tenfold fewer prompts than the
already-insufficient 200k corpus (210 prompts, `M`: `collect.md:7`). A model that
memorises training requests tells us nothing about the information content of features;
it only tells us the dump is too narrow. 71.5% of q rows and 72.3% of p rows at j=1 are
one-hot (`M`: spec 78 `report.md:157-159`; reproduced: 0.720 of held-out rows,
`M`: `bench/probe_results.json`), so the task is mostly "which token", not "what shape".

**R3 answer, stated plainly:** the best α₁ an honest offline probe reaches is **0.729**
(`M`). This is a *lower* bound on what the inputs support (the shipped 603M drafter is
itself a function of those inputs and reaches 0.713–0.728). The *upper* bound from the
candidate list is 0.9599–0.9797 (`M/D`). **The interval [0.73, 0.96] cannot be narrowed
with the files present** — doing so needs ≥500–1000 distinct prompts of fresh dump, not a
cleverer numpy script. Therefore no offline artifact proves 0.95 reachable.

**Why a full drafter-forward probe was not built:** the trainer modules were deleted with
`~/.kaplumba/scratch` (`M`: spec 79 `spec.md:23-25`), the surviving safetensors has no
`embed_tokens`/`lm_head` (81 tensors, header read: only `candidate_selector.*` match
"selector/embed/head"), and reconstructing the 5-layer DFlash2 forward + Metal selector
from read-only C++ would be a re-implementation, not an offline probe. The selector
codebook was used instead — the same token representation the engine's edge table uses
(`M`: `sampling.metal:1321-1329`).

---

## 4. R4 — ONE plan

**Plan name:** selector-exact distributional distillation + training-time test, 1M tokens.
**Target:** α₁ ≈ 0.86 (honest range 0.82–0.90, `D`); **not** 0.95. Rationale: the only
mechanism that can raise α is making q closer to p (identity `α = 1−TV(p,q)`, `D`: spec 77
`report.md:29`); every cheaper knob is falsified (§1) and the literature ceiling is 0.82
(§2). Data and objective are the two largest untried levers; conditioning is a same-size
architecture change borrowed from EAGLE-3's training-time test (`M`: arXiv:2503.01840 §3.2).

### 4.1 Data size and time on this Mac

- **1,000,000 decode tokens**, ≥1,000 distinct prompts, 20% multi-turn, 100 prompts held
  out by request (`D`, scaling from `M`: `splash-drafter-data-200k/evidence/collect.md:6-12`).
- **Time: ≈25.8 h collection** (`D`: 5 h 10 min per 200k at 13.40 tok/s, `M`: `collect.md:12-13`,
  ×5) plus ≈1 h engine-lock wait (`M`: `:23`). Dump size ≈29 GB (`D`: 5.8 GB ×5, `M`: `:9`);
  disk gate < 10 GB free (`M`: `:14`). Set `SPLASH_DRAFT_DUMP_LIMIT_BYTES` ≥ 3.2e10 (`D`:
  the pilot flag silently truncates, `M`: `collect.md:18`). Use the surviving
  `collect200k.py` with a larger token target (`M`: `splash-drafter-data-200k/evidence/collect200k.py`).
- **First gate at 200k tokens / ≈5 h / 5.8 GB** (`M`: same numbers) — see kill gates.

### 4.2 Loss

`L = Σ_{j=1..7} w_j · [ KL(p_j^filtered ‖ q_j^engine)·T² + λ·CE(token_j) ]`
with `w_j = exp(−(j−1)/γ)` (`M`: DFlash §4.2 Eq. 4 — early positions dominate the
product chain), `T = 0.7`, `λ = 0.2` (`G`, starting value; ft3 used an effective 1:1
CE:KLD mix, `M`: `ft3_train.py:34-35,74-77`). Key differences from ft3:

1. **The KL target is the ENGINE's q**, i.e. the softmax over the 16 selected candidates
   *after* top-16 + rank-256 edge table + sampler flags — not the raw head logits.
   Differentiate through the selector (or train its projection + codebooks jointly, §4.3).
   My measurement says this is worth only Δα≈0.002 at j=1 (`M`, §1) but it is unmeasured
   at j=2–7, where the edge table chains (`M`: `sampling.metal:1287-1295`).
2. **Training-time test:** for positions 2–7, feed the drafter's own predicted token back
   as the conditioning input (EAGLE-3 §3.2, `M`), so the model trains on the distribution
   it actually sees at inference. This targets the parallel-block weakness (R1 #3)
   **without adding any inference weights**.
3. Decode records only; prefill p is zero (`M`: `index.json:12`; `ft3_train.py:55-56`).

### 4.3 Weights trained (size unchanged)

- All 5 transformer layers, rank-128 LoRA on q/k/v/o/gate/up/down/fc (`G`, up from r=32;
  R1 #4), **plus** `candidate_selector.hidden_projection` and the predecessor/successor
  codebooks (currently frozen: `M`: `ft3_train.py:32`, weights listed in §1 #2).
- Merge LoRA before export (`M`: postmortem `:80`). Export the **same 81 tensors / 0.523 GB**
  (`M`: spec 77 `report.md:94-95`); codebook rows are trained in place, no new buffers.
  Drafter resident size does not grow.

### 4.4 Where eval measures the ENGINE's q

- Use the dump join of spec 78 §1 on the **100 held-out prompts**: for each R1-valid cycle
  at position j, read stored selector q at `(req, apos+j−1)` and verifier p at
  `(req, apos+j)`; compute `α_j = Σ_x min(q_engine(x), p(x))` (`D`, identity from spec 77
  `report.md:29`). Never substitute raw-logit q.
- τ(K) from the engine's own adaptive verifier on the same held-out prompts
  (`M` method: `76…/evidence/report.md:17-18`); report held-out CE beside it.
- Exactness: proposal draw, acceptance q and residual q remain one distribution
  (`M`: `44…/implementation_notes.md:4-6`; `sampling.metal:669-676,1649-1672`). Training
  only changes q's values, not the verification algorithm. Greedy identity and sampled
  distribution-exactness must both pass before any deployment.

### 4.5 Expected α and tok/s

| stage | α₁ | α₂ | α₃ | α₄ | best K | τ | tok/s |
|---|---|---|---|---|---|---|---|
| today (`M`/`D`, spec 78 `report.md:89,219`) | 0.713 | 0.643 | 0.697 | 0.776 | 2 | 1.713 | **10.09** |
| plan low | 0.82 | 0.79 | 0.79 | 0.81 | 3 | 2.468 | **11.43** |
| **plan mid (expected)** | **0.86** | 0.83 | 0.83 | 0.85 | 4 | 3.166 | **12.09** |
| plan high | 0.90 | 0.88 | 0.88 | 0.89 | 5 | 4.009 | **13.01** |
| support ceiling (`D`, spec 78 `report.md:221`) | 0.960 | 0.913 | 0.934 | 0.938 | 5 | 4.422 | **14.35** |
| α=0.95 everywhere, K=8 (`D`, spec 77 `report.md:52`) | 0.95 | 0.95 | 0.95 | 0.95 | 8 | 6.732 | **15.08** |

All plan rows `D` from `bench/ledger_results.json`; ledger
`tok/s = τ·1000/((222+196·K)/4.25 + 25.3)` with `τ = 1 + Σ_{j<K} Π_{i≤j} α_i` (`M`
constants: spec 77 `report.md:15-17`; spec 76 `report.md:19`). **Two hard ledger facts:**
- α₁–₄ ≈ 0.90 gives **13.0 tok/s at K=5**, not 15; widening to K=8 *lowers* it to 12.2
  (`D`) because the 196 MB/row slope outruns τ. 15 tok/s needs α ≈ 0.95 on positions 1–7
  *and* K≈8 (`D`).
- Widening rows at today's α is **harmful**: K=8 with α₅₋₇≈0.70 (`G`) gives 6.99 tok/s
  (`D`). Fix α first; widen rows only after the α gate passes.

### 4.6 Kill gates (in order; each independently fatal)

1. **G1 — 200k-token feasibility (≈5 h).** If held-out α₁ < 0.78 against the 0.713
   baseline (`M`), KILL. This is the cheapest test of "data × objective works at all";
   ft3's +0.8% would score ≈0.72 and die here.
2. **G2 — generalization.** KILL if held-out CE rises while train CE falls at the best
   checkpoint (the T5b / ft3 failure, `M`: postmortem `:8`, ft3 `result.md:19`).
3. **G3 — selector trainability.** If learning the selector projection + codebooks changes
   held-out α₁ by < 0.005 *and* j=2–7 selector-vs-raw Δα < 0.005 (`M` method §1), freeze
   them and spend the budget on data/conditioning instead — not a kill, a scope cut.
4. **G4 — block limit.** If α₁ ≥ 0.86 but α₂/α₃ stay < 0.80, KILL the parallel-block path;
   the product chain cannot be rescued by more data (R1 #3).
5. **G5 — shipped gate.** KILL if τ(R=4) gain < +5% and GO only if ≥ +15% at flat bytes
   with exactness passing (`M`: ft4 gate `result.md:13`, postmortem `:76-79`).
6. **G6 — memory.** KILL if resident drafter size exceeds 0.523 GB by > 1 MB; measured
   with `/usr/bin/time -l` footprint, not `--metrics peak_resident_pages_bytes`
   (`M`: repo AGENTS.md §10.3).

---

## 5. Reproduction

```bash
# all scripts in the worktree, python3 -I (numpy path inserted explicitly)
cd /Users/zayaantaha/.kaplumba/dev/wt-79
python3 -I spec/ideas-25tps/79-drafter-95-path/bench/explore.py
python3 -I spec/ideas-25tps/79-drafter-95-path/bench/probe.py          # overfit demonstration
python3 -I spec/ideas-25tps/79-drafter-95-path/bench/probe_cv.py       # honest LOO probes
python3 -I spec/ideas-25tps/79-drafter-95-path/bench/r1_selector_check.py
python3 -I spec/ideas-25tps/79-drafter-95-path/bench/ledger.py
```

Outputs: `bench/probe_results.json`, `bench/probe_cv_results.json`,
`bench/r1_selector_check.json`, `bench/ledger_results.json`. Peak RSS of each script
< 0.95 GB (`M`: `/usr/bin/time -l`, well under the 2 GB cap).

---

## 6. Caveats / handover

- **R1 data ceiling:** spec 78 measured only j=1–4 (adaptive cycles commit ≤4 tokens);
  j=5–7 numbers there are prefix-contaminated (`M`: spec 78 `report.md:71-74,177-186`).
  Any re-run must check `join.reach_gap_ge_j` first.
- **q ordering:** candidate index = raw-logit rank, not q rank (`M`: spec 78 `report.md:251-252`);
  never assume `c[t][0]` is the proposal token.
- **My probe's seed/split:** `numpy.default_rng(0)`; LOO folds are deterministic; results
  reproduce exactly. `probe.py`'s train α numbers are deliberately shown as a *sabotage of
  generalization*, not as coverage claims — 0.94 train / 0.64 held-out is the evidence that
  the dump is too narrow.
- **No sabotage was re-run here** because spec 78 §4 already sabotaged the same join by
  token-identity shuffle (α 0.713→0.0047, `M`: `report.md:199-204`); I inherit that check.
- **Published α is derived, not quoted.** Primary papers report τ and speedup only; the
  effective-α column solves a constant-α chain equation and must not be quoted as a
  measured per-position acceptance.
- **No GUESS numbers are load-bearing** except λ=0.2 and LoRA r=128 in §4 (flagged `G`);
  every verdict number in §0 is M or D.
- The worker wrote only `bench/` and this file. No engine source, git state, build
  artifact, model process, or output-affecting change was touched.
