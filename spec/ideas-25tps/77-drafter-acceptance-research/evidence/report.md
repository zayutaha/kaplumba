# Spec 77 — DFlash drafter acceptance research (worker report, 2026-11-22)

Worker: opencode / hy4-flash. Read-only: no code edited, no build, no model load, no commit. All paths are
absolute or relative to `/Users/zayaantaha/.kaplumba/dev/wt-77/`.

**Labels.** `M` = MEASURED (path:line cites a literal measurement or a code literal); `D` = DERIVED
(arithmetic on M numbers, formula shown); `G` = GUESS (explicit estimate, no measurement). Every number
below carries one of these.

---

## 0. The ledger, the baseline, and the one equation that governs R6

**Ledger** (shipped convention, spec 77 `spec.md:9-10`; spec 76 `evidence/report.md:19`):
`tok/s = τ·1000 / (MB/4.25 + 25.3)`, with physical bytes `MB(K) = 222 + 196·K` for `K` verify rows
[ fit: spec 76 `evidence/report.md:19`, `M` for the underlying per-arm MB/cycle at `:6-15` ]. SSD rate
4.25 GB/s busy and 25.3 ms idle are `M` at `73-decode-2x-verified/FACTS.md:160` and `spec 76 report.md:19`.

**Shipped baseline** @10.7 GB sampled adaptive: `τ 2.269`, `746.7 MB/cycle`, `11.16 tok/s` [M:
`76-forced-rows-sweep/evidence/report.md:12`]. Sampled survival `P(acc ≥ j), j=1..7 = 0.760, 0.495,
0.322, 0.230, 0.173, 0.128, 0.086`; conditional α = 0.76/0.65/0.65/0.71/0.75/0.74/0.67 [M:
`76…/report.md:17`]. Greedy α1 = 0.755 (n=440, CI ±0.04) [M: `76…/report.md:18`]. Best clean sampled
α1/α2/α3 on a held-out dump: 0.7219 / 0.5292 / 0.3968, τ(R=4) 2.4697 [M: `21-drafter-sampler-alignment/report.md:11`].

**The acceptance identity (this is the core of R6).** Under exact rejection sampling the probability that
a proposal drawn from `q` is accepted against target distribution `p` is

```
α = Σ_x q(x)·min(1, p(x)/q(x)) = Σ_x min(q(x), p(x)) = 1 − TV(p, q)      [D, standard identity]
```

Consequence 1: **there is no "draw the proposal more luckily" lever.** For a fixed `q`, the acceptance
rate is exactly `1 − TV(p,q)` regardless of the sampling trick used; the only way to raise α is to make
`q` closer to `p`. This answers R6's last direction. Consequence 2: the way to reach α ≥ 0.95 is
`TV(p,q) ≤ 0.05` — a *distributional* match, not a good top-1 guess. Consequence 3: the often-quoted
"point-mass ceiling" (propose the target's mode → accept with probability `p(mode)`) is **not** an
absolute ceiling: mean target top-1 p = 0.906 [M: `splash-drafter-postmortem/evidence/postmortem.md:10`],
so even a perfect mode-proposer caps at α = 0.906 < 0.95 [D]. A drafter with `q = p` gives α = 1.0 [D].
The user's 0.95 bar therefore sits *between* "perfect mode proposer" and "perfect distribution matcher".

**Correction to the spec's motivating arithmetic.** Spec 77 `spec.md:13-14` says "τ 2.27 → 3.0 at 750 MB
≈ +32%". Measured τ never exceeds the row count K: S_K1 τ=1.000 at K=1, S_K2 1.789 at K=2, S_K3 2.384
at K=3, S_K8 3.193 at K=8 [M: `76…/report.md:8-11`]. The shipped 747 MB/cycle corresponds to K≈2.55
[ M: `:12` ], so τ=3.0 at flat bytes is **not physically reachable** [D]. A drafter that raises τ to
3.0 must also buy ≈3–4 rows, i.e. ≈810–1006 MB/cycle [D from the fit]. The honest framing is
`tok/s ∝ τ / (222 + 196K)`, not τ at fixed bytes.

**What α ≥ 0.95 buys, at the ledger** (all D, constant α across K rows, `τ = (1−α^K)/(1−α)`):

| α constant | K=2 | K=3 | K=4 | K=5 | K=8 | K=9 | best tok/s over K |
|---|---|---|---|---|---|---|---|
| 0.95 | 11.49 | 13.21 | 14.16 | 14.68 | 15.08 | 15.01 | **≈15.1 @K≈8** |
| 0.96 | 11.54 | 13.35 | 14.38 | 14.98 | 15.60 | 15.60 | ≈15.6 @K=8–9 |
| 0.98 | 11.66 | 13.62 | 14.81 | 15.59 | 16.71 | 16.88 | ≈17.1 @K=11–12 |
| perfect (τ=K) | 11.78 | 13.90 | 15.27 | 16.23 | 17.92 | 18.27 | ~21.7 as K→∞ (M ceiling: `76…/report.md:20`) |

Two hard conclusions [D]:
1. **At today's adaptive row budget (≈2.55 rows / 747 MB), even α = 0.95 yields only ≈12.2 tok/s**
   (τ=2.45) — barely above the shipped 11.16. 15 tok/s needs BOTH near-perfect α AND ≈5–9 forced
   verify rows.
2. α = 0.95 exactly is a knife-edge: at the 196 MB/row slope its optimum is ≈15.1 tok/s at K≈8.
   The user's R5 15 tok/s bar and R6 0.95 bar are essentially the *same* threshold; α ≥ 0.96 gives
   headroom. This is the first time the two directives have a common quantitative statement.

---

## 1. R1 — history: what already failed (brief; do not re-propose unchanged)

| Prior work | Verdict | Why it failed / what it means here |
|---|---|---|
| 02 prompt-lookup-codrafter | never executed; all tasks unchecked [M: `02-…/implementation_notes.md:1`, `tasks.md:2-5`]. One-hot `q` is admissible [M: `02-…/tasks.md:2`]. | The one *untested* α avenue. But a later offline kill found copied-token right ~45% vs DFlash ~90%, best switch +0.03% τ, worst −6.2% [M: `73…/work/w0/w0-F8a-a.md:8`] — so a whole-block lookup switch cannot be the main lever. |
| 04 self-draft phase 2 | gated, never executed [M: `04-…/spec.md:3-5`, `tasks.md:2-6`]. | Its premise (≥0.75/token, ≥22 tg/s) is a GUESS. Later self-draft measurements: 12–21% routes missing/blocked, 9–17% median MoE error, 0/180 tokens fully resident [M: `73…/work/w0/w0-F8a-a.md:10`] — "use the target as its own drafter" is not currently faithful. |
| 12 drafter critical path | never executed [M: `12-…/tasks.md:2-5`]. | Proposed "trim 16→8 candidates if τ unchanged" [M: `12-…/plan.md:1-2`]; unsafe without re-measuring the multiplicative chain (§3.6). |
| 18 ANE drafter | HARD NO-GO, research only; GUESS −3…−8% tg/s [M verdict: `18-…/feasibility.md:25-26`]. | Drafter cannot draft cycle t+1 during cycle t verify — it strictly conditions on target hidden + anchor from end of verify [M: `18-…/feasibility.md:29-30`]. Kills overlap-style self-speculation. Drafter is 499.19 MiB [M: `:212`]. |
| 21 sampler alignment / dynamic block / bonus seed | KILL. Aligned q +0.0143 τ (+0.6%) vs +10% target [M: `21-…/report.md:11-15`]; presence penalty made online acceptance 0.550→0.508 [M: `:24`]; dynamic block τ falls monotonically 2.4841→2.3486 and saves no compute [M: `:33-40`]; bonus seeding +0.1% ceiling [M: `:45-46`]. | Sampler flags are already on in the launcher [M: `76…/evidence/knobs.md:43-46`]. Do not re-propose. |
| 43 8-bit drafter | aborted (HTTP 503) [M: `43-…/evidence-r1-aborted.log:28`], no verdict. Prior codebook-int8 alone: −79 MB, τ unchanged, exact, tg/s −1.5% (noise) [M: `43-…/spec.md:4-5`]. | Memory lever only; 8-bit cannot change the output distribution [M: `:8-9`]. Full 8-bit was +2.0% < +3% gate and footprint went UP [M: `73…/work/w0/w0-F8b-a.md:8`, `w0-F8b-b.md:6`]. |
| 44 residency-biased q̃ | KILL by bound. ≤8.8% of draft misses are in the ≤3 predictable layers, ≤6.5% of bytes, realistically ~2% [M: `44-…/implementation_notes.md:8-10`]. | Acceptance *drops* as bias rises; private `.cpp` edit needed (`:11`). Do not re-propose. |
| 68 learned proofreader | T2 oracle GO → T3 learned probe NO-GO. Rescored α 69.91/58.87/56.86% [M: `68…/evidence/t3/t3-report.md:31-39`]; oracle top-8 τ=4.234@W8 → 17.79 tok/s [M/D: `:6`]; learned probe 16.64 vs 16.81 tok/s as-is (−1.01%), gate +30% → NO-GO [M/D: `:150-159`]. | Root cause: `τ = 1 + α1 + α1α2 + …`; one false switch truncates the chain; candidate 0 already has 50–70% base acceptance while predicted-switch precision is only 5.6–8.5% [M: `:131-140`]. **Any re-ranking/tree idea needs per-position precision high enough to survive the product, not merely >50%.** |
| Drafter fine-tunes (splash-draft-finetune, ft3, ft4, ft4b) | all flat or negative: T5 pilot −78…−98% (buggy loss), T5b −0.26%, ft3 +0.8%, ft4 −0.1% [M: `68…/spec.md:20`; `73…/work/w0/w0-F8e-c.md:10-16`; `splash-drafter-postmortem/evidence/postmortem.md:7-8`]. | Structural reason in §3.3. Check A later triggered: B_phys(8)=1773 > 1150 MB [M: `76…/report.md:21`]. |

Exactness invariant inherited from this history: the proposal token and the `q_probs` written for
verification must be **one distribution**; greedy acceptance is token equality and ignores q magnitudes
[M: `44-…/implementation_notes.md:4-6`; `18-…/feasibility.md:236-239`; `21-…/report.md:19-22`]. Any idea
that changes q must change proposal draw, acceptance q, and residual q together.

---

## 2. R2 — how drafting works (brief, path:line)

- **Drafter**: a separate trained DFlash2 checkpoint per target family [M:
  `wt-59-t4i/DEVELOPMENT.md:1905-1906`; `README.md:166`], 5 or 6 layers (fixtures), hidden = target hidden,
  reads target hidden states at ≤8 `target_layer_ids` [M: `DEVELOPMENT.md:1919`, `:1991-1995`;
  `ModelDescriptor.mm:657-676`]. Projections quantized to af4g64 at load [M: `DEVELOPMENT.md:1997-2002`].
  Footprint ≈0.523 GB = 0.25 (5 layers) + 0.254 (2 BF16 selector codebooks) [M/D:
  `73…/FACTS.md:56`]; codebook dims 2×248320×256×2 B ≈254 MB [D from `DFlashDraft.cpp:449-457`].
  Shares the target's vocabulary head [M: `DFlashDraft.hpp:263-265`; `Runtime.cpp:2694-2696`].
- **Cycle order**: draft (row 0 anchor, rows 1–7 proposals) → verify-row choice → target verify → sampling
  /accept/reject → commit [M: `Runtime.cpp:4113-4134`, `:2946-2955`; `DEVELOPMENT.md:1938-1941`].
  The drafter consumes target hidden captured by *earlier* cycles; it cannot see target logits from the
  cycle it is drafting [M: `Runtime.cpp:4113-4114`; `18-…/feasibility.md:29-30`].
- **16 candidates × 7 positions**: constants 8 query rows / 7 proposals / 16 candidates / rank-256
  selector [M: `metal/abi/ExecutionGeometry.h:5,6,46,48`]. Top-16 per position from full vocab by unary
  score [M: `sampling.metal:1069-1073,1176-1208`]; a 16×16 predecessor→candidate edge table from
  rank-256 codebooks [M: `sampling.metal:1248-1340`]; one thread walks 7 positions, `score = unary +
  edge`, picks one token each and chains it as next predecessor [M: `DraftSelector.hpp:64-70`;
  `sampling.metal:1354-1529`]. 112 candidate entries → **7 surviving proposals + anchor = 8-row block**
  [M/D: `DEVELOPMENT.md:1938-1940`]; `K ≤ 8` rows verified [M: `sampling.metal:1547-1609`].
- **Sampler matching**: `SPLASH_DRAFT_MATCH_SAMPLER` is read once with getenv, **off unless "1"**
  [M: `ops/DraftSelector.cpp:26-32`; `DraftSelector.hpp:73-77`]; temperature comes from the request
  always, top_k/top_p/min_p are applied to the *draft's 16 candidates* only when the flag is on
  [M: `DraftSelector.cpp:82-91`; `sampling.metal:1435-1507`]. q is over the draft's top-16, not the
  target's full vocabulary — it matches the filters, not p itself [M/D: `sampling.metal:1424-1520`].
  `SPLASH_DRAFT_MATCH_PENALTIES=1|2` adds request penalties [M: `DraftSelector.cpp:34-48,92-108`].
- **Verify budget**: `logit(p_pos) = slope·logit(confidence) + intercept[pos]`, confidence = largest
  candidate prob at temperature 1 [M: `VerifyBudget.hpp:8-16`; `sampling.metal:1342-1352`]; sampled prior
  intercepts `{0,−2,−3,−3.5,…}` [M: `VerifyBudget.hpp:84-92`]; refit every 64 cycles on last 4096 labels
  [M: `VerifyBudget.hpp:63-72`; `VerifyBudget.cpp:279-331`]; survival-sorted greedy row selection by
  expected tokens / cost [M: `sampling.metal:1572-1607`; `DEVELOPMENT.md:1965-1970`]. Sampled lanes cap at
  4 rows by default [M: `VerifyBudget.hpp:77,140-141`; `76…/evidence/knobs.md:11-12`]. Verifying any
  prefix is exact [M: `VerifyBudget.hpp:44-46`].
- **Acceptance**: q written as normalized filtered softmax over candidates [M:
  `sampling.metal:1424-1520`]; target's p for the draft token is `kept_weight/kept_mass` under the
  target's *filtered* distribution [M: `sampling.metal:830-833`]; exact test `u·q < p` with
  `uniform[ACCEPTANCE + pos]` [M: `sampling.metal:1649-1672`, literal at `:1664-1665`]; rejection draws
  from `(p−q)^+/Z` by subtracting `q·kept_mass` [M: `sampling.metal:669-676,747-802`].
- **What the drafter does NOT see**: target logits/probs, target KV pages, expert routing, or target
  hidden states from the current cycle [M: `Runtime.cpp:4113-4134`; `DFlashDraft.cpp:290-295`;
  `ExpertLookahead.hpp:3-36`]. Non-retained verify rows still run target dense layers but route no
  experts and are discarded [M: `DEVELOPMENT.md:1979-1981`]. No tree drafting, no prompt/history lookup,
  no reuse of rejected rows [M/D: `DraftSelector.hpp:64-70`; `NgramEmbedding.hpp:3-9`].

---

## 3. R6 (PRIMARY) — how to get a near-perfect drafter

### 3.1 Reachable α, and the memory/byte cost of each direction

Table legend: α values are the *best realistic* per-position acceptance if the direction were pushed
as far as its mechanism allows on this box; all are `G` unless cited. Memory is *incremental resident*
over the 0.523 GB drafter. tok/s is via the ledger at the row count shown (all `D`).

| Direction | Best realistic α1 / α2 / α3 / α4 | Incremental memory | tok/s at chosen K | Cheapest test |
|---|---|---|---|---|
| **A. Target-as-drafter** (hot experts only / early exit / low-bit copy) | 1.00 / 1.00 / 1.00 / 1.00 **only if q≡p** = full target forward; hot-expert-only approximation today: 0.75–0.85 / 0.7–0.8 / … `G` (12–21% routes missing/blocked, 0/180 tokens fully resident [M: `73…/work/w0/w0-F8a-a.md:10`]) | +0 to +125 MB if int8 codebook swap [M: `73…/FACTS.md:56,61`]; a low-bit hot-expert copy must fit in the same 0.5 GB | with q≡p, τ=K → 15.3 @K4, 17.9 @K8 [M ceiling: `76…/report.md:20`]; but draft cost ≈ full verify cost → **net speedup ≈0** `D`. At α≈0.8: τ(K4)=2.95 → 11.3 `D`. | Offline: run the target's own layers on the 7 draft rows from an existing dump, compare its next-token distribution to the committed target distribution; needs no new model load if dump has logits. |
| **B. Distributional self-distillation** (same-size drafter trained so `q ≈ p(filtered)`, autoregressive across positions; seeded from target) | 0.90–0.96 / 0.86–0.94 / 0.84–0.93 / 0.84–0.93 `G`. Ceiling α1=1.0 [D from identity]. Today 0.72/0.65/0.65 [M: `76…/report.md:17`]. | **0 MB** (same 0.523 GB) [M: `73…/FACTS.md:56`; T5b confirmed inference memory unchanged] | α=0.96, K=5 → 14.98; K=6 → 15.33; K=8 → 15.60 `D`. α=0.95, K=8 → 15.08 `D`. | Offline, zero model runs: on the existing draft dump compute `α = 1 − TV(q_stored, p_target)` per position and the TV after a candidate log-shift; if TV cannot be driven below ~0.05 at same size, 0.95 is dead. Then one held-out τ run. |
| **C. Sequential self-conditioning** (drafter conditions each position on its own emitted token; reuse non-retained rows' target hidden for the next cycle) | α1 unchanged ≈0.76 [M baseline]; α2/α3 +0.05–0.15 `G` (positions 2,3 are 0.54–0.62 / 0.30–0.40 offline vs 0.906 target top-1 [M: `postmortem.md:10,16`]) | +0.2 MB per lane for cached hidden rows (8 rows × 5 layers × 2560 × 2 B) `D` | α1=0.80, α2/3=0.75 at K=4: τ=1+0.8+0.6+0.45=2.85 → 10.9 `D`. As a *booster* to B, not standalone. | Offline from the dump: recompute position-2/3 q with true drafted-prefix conditioning vs blind; compare TV(q,p). |
| **D. Tree / multi-candidate in the SAME rows** (RRSw over the 16 candidates inside `accept_sampled_lane`) | single-chain α unchanged; effective level-1 lift 0.7131→0.7842 at k=1→4 [M: `73…/work/w1b/w1b-GB1.md:12`] → "α1-equivalent" ≈0.78. To reach 0.95-equivalent needs k≫16, which the row's 16 candidates cannot supply. | ≈0 MB (a few fp32 slots) [M: `w1b-GB1.md:12`] | τ ×1.10 at flat bytes → 13.1–13.4 tok/s claimed there [D]; with today's 747 MB and τ 2.27→2.50 → 12.4 `D`. | One model run: flip the k-candidate accept loop behind a flag; exactness proof exists (RRSw Thm 3.1, cited `w1b-GB1.md:12`) and residual already subtracts all candidates [M: `sampling.metal:763-769`]. |
| **E. Conversation lookup / copy mix** (one-hot q for a matched span, else DFlash; per-position branch) | α=1.0 exactly *for positions whose copied token is correct* [D: one-hot q admissible, `02-…/tasks.md:2`]; but copy-right ≈45% vs DFlash ≈90% [M: `w0-F8a-a.md:8`] and best whole-block switch +0.03% τ [M: `w0-F8c-a.md:5`]. Blended α1 ≈0.76→0.78 `G`. | <5 MB | +0.01–0.02 τ at 747 MB → 11.2–11.3 `D` | Offline from the multi-turn dump: fraction of positions where a suffix match of length ≥8 predicts the committed token AND DFlash's q puts <0.5 on it; that fraction is the maximum gain. |
| **F. Read target state more fully** (all 48 layers / target KV of accepted prefix instead of ≤8 projected layers) | α1 +0.03–0.08 `G` (today sees only ≤8 layers [M: `DEVELOPMENT.md:1919,1991-1995`]) | +50–100 MB `D` (48/5 × 5.625 MB window/lane [D from `DraftAttention.h:94-100`]); offset with int8 codebook −125 MB [M: `73…/FACTS.md:56`] | α1 0.82 at K=3: τ=1+0.82+0.67+0.55=3.04 → 14.1 `D` | Offline: train/eval a linear probe from stored 5-layer features → target top-32 distribution; if 5-layer features already recover p, extra layers are dead. |
| **G. Reuse rejected-row information** (non-retained rows' target hidden [M: `DEVELOPMENT.md:1979-1981`] as next-cycle draft context; no same-cycle q rewrite) | α2/α3 +0.02–0.05 `G` | +0.2 MB/lane `D` | small; same order as C `D` | Offline: append discarded-row hidden to the next cycle's draft features and re-score TV(q,p). |

Exactness of each: **A** exact iff q is genuinely the distribution used (a full target forward makes
q≡p trivially; a hot-expert approximation must still write its own q) — greedy token-identical, sampled
distribution-exact [M: `77/spec.md:19-20`]. **B/C/F/G** exact automatically because they only change the
drafter's q, which the acceptance and residual already read [M: `44-…/implementation_notes.md:4-6`].
**D** exact under RRSw for any q *if the candidate q written covers the support used* [M: `w1b-GB1.md:12`;
residual subtraction `sampling.metal:763-769`]. **E** exact iff the branch is selected before the draw
and the corresponding one-hot/mixed q is written [M: `02-…/tasks.md:2`; `44…:4-6`]. None relaxes
verification.

### 3.2 Why α ≥ 0.95 is *not* reachable today — the gap, stated plainly

- Best per-position acceptance ever measured here is α1 ≈ 0.82 (T5b held-out [M:
  `splash-draft-finetune/implementation_notes.md:112`]); in sampled chat α1 = 0.72–0.76 [M:
  `21-…/report.md:11`; `76…/report.md:17`]. α1 = 0.95 would require TV(p,q) ≤ 0.05 versus today
  TV ≈ 0.24–0.28 [D from the identity]. That is a ≈5× reduction in distributional distance.
- A perfect **mode** proposer reaches only 0.906 [M/D: `postmortem.md:10` + identity]; 0.95 therefore
  requires the drafter to reproduce p's *shape*, including the 26% of positions with top-1 < 0.9 [D
  from `postmortem.md:10,60`].
- The only drafter that can *guarantee* α = 1.0 is the target itself (q≡p), which costs a full target
  forward per proposal and therefore no speedup [D]. A cheaper approximation of the target (hot experts,
  early exit) is currently a poor match: 12–21% routes missing/blocked, 0/180 tokens fully resident
  [M: `73…/work/w0/w0-F8a-a.md:10`], and "draft during verify" is forbidden by the strict conditioning
  [M: `18-…/feasibility.md:29-30`].
- **Reported gap: α ≈ 0.72–0.82 measured → 0.95 requested; no existing artifact closes it. 0.95 is
  theoretically possible (q≈p) but empirically distant.** The realistic near-term win is α ≈ 0.85–0.92,
  which at K≈5–8 gives ≈13–15.6 tok/s, not a guaranteed 15+.

### 3.3 ONE recommended path to near-perfect acceptance

**"Distil the target's distribution, not the target's token — then widen rows."** A same-size (0.523 GB),
*autoregressively conditioned* DFlash trained with a distributional objective (KL to the target's filtered
top-32 distribution with T² scaling, decode records only; CE on realized tokens as a minor term), so that
the written q satisfies `TV(p,q) → ≤ 0.05`; then force K=5–6 rows (sampled cap is 4 by default [M:
`VerifyBudget.hpp:77`], so the cap must be raised behind a flag) to convert α into tok/s.

Stages, each independently falsifiable:
1. **Offline TV audit (0 model runs).** On the existing draft dump compute `α_pos = 1 − TV(q_stored, p)`
   for positions 1–4 and the ceiling under an idealized q. If even an idealized same-size q cannot get
   TV ≤ 0.05, stop: 0.95 is unreachable without q≡p.
2. **Cheap probe (≤1 model run).** Add discarded-row target hidden [M: `DEVELOPMENT.md:1979-1981`] and
   self-conditioned position features to the drafter input; re-measure TV offline. This is the C/F booster.
3. **Same-size fine-tune only if stage 1–2 pass**, with the postmortem's conditions: ≥200k decode tokens
   from ≥500 prompts, 20% multi-turn, hold out ≥20 requests, ~5.2 GB [D: `postmortem.md:70-71`], merge
   LoRA before export (`:80`), kill if held-out CE rises while train CE falls (`:77`). The user's keep bar
   is ≥+30% tok/s [M: `77/spec.md:22-23`]; at flat bytes that means held-out τ 2.27 → ≥2.95, which at
   K≈4 requires α≈0.78+ [D]. Given Check A [M: `76…/report.md:21`], the fine-tune must show its τ gain
   **at flat bytes first**; the row widening is a second, separately measured step.

**Why the earlier fine-tunes failed and how this avoids it** [M/D: `postmortem.md:5-19,48-64`;
`21-…/report.md:11-15`; `68…/t3-report.md:131-140`]:

```text
earlier:  CE on realized token / τ surrogate  →  mode-seeking q  →  α1 ≤ 0.906 ceiling
          + 20k tokens (overfit) or 200k flat (ft3 +0.8%)
          + parallel block cannot see its own drafted tokens → positions 2,3 stuck at 0.54/0.35
          + Check A (196 MB/row) killed generic training

new:      KL to target's FILTERED DISTRIBUTION (T²) → spread-out q → α = 1 − TV(q,p), ceiling 1.0
          + ≥200k decode tokens, decode-only, held-out acceptance gate
          + autoregressive conditioning (C/F) fixes positions 2,3
          + stage 1 TV audit costs 0 model runs and kills the idea before Check A applies
```

The proofreader failure is especially instructive: replacing candidate 0 with a predicted alternate
replaced a 50–70% acceptance with an 8% one because precision was 5.6–8.5% [M: `68…/t3-report.md:131-140`].
The recommended path does not re-rank alternatives — it improves the *probability assigned to candidate 0
itself* (q's shape), so the product chain is strengthened rather than gambled.

---

## 4. R3/R4 — idea catalog (unified with §3), ranked

Ranking metric = expected tok/s gain ÷ effort, with the user's primary R6 weight on α. All gains `D`
unless cited.

| Rank | Idea | Effort | Predicted Δ at today's K (τ / tok/s) | Falsification test |
|---|---|---|---|---|
| **1 ★** | **B — distributional self-distillation + C self-conditioning** | high (data + train), but stage 1 is free | α→0.9+ ⇒ τ ~2.7 at K≈3–4; 14.4–15.3 tok/s at K=5–6 | Offline TV audit, 0 runs; then 1 held-out τ run |
| **2 ★** | **D — RRSw multi-candidate in same rows** | low (one kernel loop) | level-1 lift 0.7131→0.7842 [M: `w1b-GB1.md:12`]; τ~2.50 at 747 MB → 12.4 tok/s | 1 flag-on model run; exactness already proven |
| 3 | A — hot-expert self-drafter | high | q≈p gives τ=K but net speed ≈0; α≈0.8 gives ~11.3 | Offline distribution comparison |
| 4 | E — lookup mix (per-position one-hot) | medium | +0.01–0.02 τ → 11.2–11.3 | Offline suffix-match × committed-token check |
| 5 | F — richer target-state readout | medium | α1 +0.03–0.08 → ~14 at K=3 | Offline linear-probe sufficiency of 5-layer features |
| 6 | G — reused rejected-row hidden | low | +0.02–0.05 α2/3 | Offline feature append |
| kill | Sampler alignment / dynamic block / bonus seed / residency bias / proofreader / ANE / 8-bit drafter | — | ≤+0.6%, −1%, or no α change (§1) | already falsified |

**Top 2 to test first: B (after its free offline TV gate) and D (one flag run).** They are complementary:
D is a cheap, exact τ lift at zero bytes; B is the only path that can approach the user's 0.95 bar.

---

## 5. R5 — memory (brief)

**(a) Arena → bytes → speed curve** [M: `69-ten-gb-no-loss/implementation_notes.md:16-23`, flags OFF,
τ not measured per arm; MB/cycle = MB/token × 2.055 `D` using `73…/FACTS.md:15`]:

| total mem (idle GB) | expert memory / arena | MB/token | tg/s (median) | MB/cycle `D` | τ needed for 15 tok/s `D` |
|---|---|---|---|---|---|
| 15.01 | 9200M shared | 273 | 14.2 / 14.9 | 561 | 2.36 |
| 13.86 | 8100M shared | 323 | 12.6 / 12.9 | 664 | 2.72 |
| 12.70 | 7000M shared | 365 | 10.8 / 11.2 | 750 | 3.03 |
| 11.63 | 6000M shared | 415 | 9.6 / 10.2 | 853 | 3.39 |
| 10.43 | 4950M / 4738 MiB | 452 | 9.5 / 9.9 | 929 | 3.66 |

Shipped flags-ON reference: 10.7 GB / 747 MB/cycle → τ needed for 15 = **3.016** `D` (vs τ ≤ K≈2.55
today). Page cache adds +1.72 tok/s at identical footprint [M: `69…/implementation_notes.md:107-115`]
but grows Cached Files from ~1.8–2.3 GB to ~3.7–3.9 GB (`:108-113`).

**(b) τ needed per memory point** is in the last column above (`τ = 15·(MB/4.25 + 25.3)/1000`).
Per-idea plausibility: **B** at α≈0.96, K=5–6 reaches τ≈4.6–5.4 `D` — clears every row in the table
including 10.43 GB; **D** at τ~2.5 clears none (needs 2.36 only at 15 GB); **A** with q≡p gives τ=K
and clears all rows if K≥5, but has no net speedup. So near 10.7 GB, only the distributional path (B)
can plausibly deliver 15 tok/s.

**(c) Memory-only savings, no speed cost:**
- Drafter codebook int8: **−125 MB Metal / −79 MB footprint**, τ unchanged, exact — but sampled
  exactness of the written q is unproven, must be checked [M: `73…/FACTS.md:56,61`; `w0-F8c-a.md:26`].
- af4g64 selector codebooks: ≈**−190 MB** at −0.047% tok/cycle [M: `w0-F8e-c.md:178`].
- File-cache duplicate copy: flags increase Cached Files ~1.5–2 GB at same footprint [M:
  `69…/implementation_notes.md:108-113`]; a dedup (mlock) attempt was rejected [M: `FACTS.md:118`].
- Prefill scratch 789 MB and 48 harvest buffers 491.6 MB are **peak-only**, not steady levers [M:
  `FACTS.md:59`; `48-harvest-buffers-into-slots/implementation_notes.md:12`].
- Non-movable: dense weights ≈3.62 GB, lane/GDN state 0.276 GB, state staging 0.119 GB (feature loss),
  KV resident 0.109 GB, non-Metal residual 0.35–0.40 GB [M: `FACTS.md:55-60`].
- **Arena floors: shared 4711 MiB, isolated 7901 MiB** [M: `69…/implementation_notes.md:25-26`]; 3900M is
  refused. This is the hard floor on this box.

**(d) Lowest memory at which 15 tok/s is plausible.** At today's α (0.72–0.76) and adaptive rows,
none of the measured points reach 15 tok/s below ~15 GB [M table above]. With the recommended path
(α≈0.96, K=5–6), 15 tok/s is plausible at **~10.4–10.7 GB** — i.e. at the shared-arena floor with
flags ON — but not below it: the shared arena cannot shrink under 4711 MiB [M: `69…:25-26`], and at
that floor flags-OFF traffic is 929 MB/cycle requiring τ=3.66 [D], which needs K≥5 and α≈0.98.
**Plainly: 15 tok/s at materially less than 10.7 GB is not plausible with any idea in this report
unless a near-perfect (α≥0.98) drafter is achieved; with today's drafter it needs ~15 GB.**

---

## 6. Caveats and open questions

- Every spec-76 arm is one rep; K=8 covers 153/481 cycles due to trace cap; sampled K=4–7 cannot be
  forced [M: `76…/report.md:24-27`].
- α values from different specs use different metrics (sampled `min(1,p/q)` vs greedy token equality):
  spec 68's 69.91% is token equality, **not** sampled acceptance [M: `68…/evidence/t2/report.md:20`;
  `68…/tools/analyze_proofreader.py:119`]. Do not mix them.
- Config mixing: most fine-tune numbers are @15 GB / 9200M; spec 76 is @10.7 GB / 4950M [M:
  `73…/work/w0/w0-F8a-b.md:69`]. The 747 MB/cycle flags-ON sweep and the 929 MB/cycle flags-OFF sweep
  are different binaries [M: `69…/implementation_notes.md:88-93`].
- No sabotage-backed coverage claim exists for any prior kill [M: `73…/work/w0/w0-F8b-c.md:43`]; this
  report makes none.
- Open: (1) can a 0.523 GB drafter represent `q` with TV ≤ 0.05? Unknown; stage-1 offline audit answers
  it for free. (2) Does raising the sampled cap above 4 rows change the adaptive fit's stability?
  Unmeasured. (3) Is int8-codebook q bit-exact under the sampled residual path? Unproven.
- The worker wrote only this file; no engine source, git state, build artifact, or model process was
  touched.
