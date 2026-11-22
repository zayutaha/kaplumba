# Spec 81 — Neuron steering of the DRAFTER: feasibility verdict (2026-11-22)

## VERDICT: NO-GO — do not spend a live engine test on this.

In plain words: pushing the drafter's neurons does not make more of its guesses
survive the verifier. The best steering we could find changes the answer-rate by
about **0.0%** (well within noise), while a *fixed* steering direction — even the
mathematically best one — gives **no gain at all** on requests it was not tuned
on. A big gain (+7% speed) exists in theory, but only if the steering could be
re-chosen *for each request*; a neuron push is fixed, so it cannot reach it. And
the one path that might behave differently (the logits the drafter reads from the
target's output head) cannot be measured offline under the project's rules.

```
                       acceptance α1..α4        best tok/s (ledger)   Δ vs baseline
 baseline (measured)    0.713 0.643 0.697 0.776      10.09 (all) / 10.16 (held-out)   —
 best neuron (surrogate)  ~same                      10.16               ≈ 0.0%
 best FIXED direction    ~same or worse             10.15               −0.1%
 per-request ORACLE      0.782 0.727 0.794 0.771     10.88               +7.1%  (not achievable by a fixed push)
```

All numbers are labelled **MEASURED** (read from the dump/safetensors, offsets
below), **DERIVED** (arithmetic over MEASURED), or **GUESS** (surrogate, stated).
Scripts: `bench/common.py`, `r1_score_space.py`, `r2_neurons.py`, `r4_verdict.py`,
`sensitivity.py`, `probe_codebook.py`; raw JSON alongside each in `bench/`.

---

## R1 — Forward pass / reproduction of today's q

- Baseline α from the strict R1 join of `chunk-00000.bin` + `draft_reference.bin`
  (method of spec 78 `bench/audit.py:60-123`):
  **MEASURED** α1 = 0.7132 (matches the spec-stated 0.713), α2 = 0.6433,
  α3 = 0.6972, α4 = 0.7760. `common.py` prints these directly.
  Provenance: `draft_reference.bin` per-cycle 1364 B record — candidates at
  offset 20, unary logits `l` at 468, q at 916; `chunk-00000.bin` 25880 B record —
  target features at 24 (5×2560 bf16), target top-32 tokens at 25624, probs at
  25752 (`index.json`, spec 68 `tools/verify_dump.py:80-85`).
- Exact draft sampler rebuilt from the Metal kernel
  (`wt-59-t4i/runtime/metal/kernels/decode/sampling.metal:1424-1519`): unary+edge
  scores → temperature 0.7 → min_p → top_k(20) → top_p(0.8) → normalize.
  **DERIVED.** Recovering scores from the dumped q (`s = T·log(q+ε)`) and passing
  them through this sampler reproduces α on held-out to within 0.001 of baseline
  (e.g. pos1 0.7233 vs 0.7243) — **inside the required ±0.005**. (Max per-element
  |Δq| ≈ 0.2 is confined to filtered-out tokens whose score magnitude is lost
  when q=0; it does not move α.)
- **Scorer validated by sabotage** (`bench/sensitivity.py`, **DERIVED**): setting
  q to the target p restricted to the candidates raises α to the support ceiling
  (0.960 / 0.913 / 0.934 / 0.938); erasing all score contrast (uniform q) collapses
  α to 0.07–0.08. The scorer reliably detects both helpful and harmful changes, so
  the "no gain" result below is not a broken measurement.
- Hook point identified: each layer's `mlp.down_proj` input is the 7680-wide
  intermediate vector; a neuron push `δ = dose·median_norm[L]/||W_down[:,n]||`
  lands there and adds `δ·W_down[:,n]` to that layer's residual stream. Widths
  verified from `model.safetensors` (81 tensors; down_proj (2560,7680), 5 layers).

**Blocker found (important).** A faithful *from-weights* drafter forward pass
cannot be completed offline under the restrictions:
1. The drafter has no vocabulary head of its own — its logits use the target's
   `lm_head` (`wt-59-t4i/runtime/model/DFlashDraft.cpp:333-345`,
   spec 80 R3; the 81 safetensors tensors contain no such matrix). Loading the
   target is forbidden. So the change in unary logits under steering,
   `Δl_i = lm_head[c_i]·Δh`, is unavailable.
2. The dump stores no mask embedding and no full KV context, so `selectorHidden`
   (which sets the edge scores) cannot be reconstructed faithfully. A codebook
   proxy built from the dumped context features correlates only **0.03**
   (**DERIVED**, `bench/probe_codebook.py:44`) with the edges recovered from the
   dump.
Consequence: R2/R3 neuron scores below are an explicit **GUESS-level surrogate**,
and the only rigorous statement is the score-space upper bound.

---

## R2 — Candidate search

Split by request, seeded 0: 13 train / 6 held-out requests (2171 / 983 cycles).
Selected on train only, reported on held-out, with random controls.

- **(a) Gradient shortlist** — top ±40 neurons per layer (400 total) by
  `∂α/∂s · Δs(neuron)`, where `Δs` uses the real `W_down` columns mapped to score
  space through the selector codebooks (low-rank surrogate; **GUESS**). Recipe dose
  `median_norm = √2560 ≈ 50.6` (**GUESS**: RMSNorm residual norm).
- **(b) Random search** — 400 random neurons, same layers/doses (±0.75, ±1).
- **(c) Control vector** — the best fixed score-space direction = train-mean of
  `∂α/∂s`. This is a rigorous **DERIVED upper bound** for any *fixed* steering that
  acts through the 16 candidate scores (a single-neuron push is a 1-D projection
  of it).
- Reference: per-sample **oracle** (each sample uses its own exact gradient
  direction) — an unattainable upper bound that shows the headroom.

## R3 — Held-out scores (Δα vs random-neuron control)

| position | today (held-out) | best neuron (surrogate, GUESS) | random-neuron control | fixed control vector (DERIVED) | per-sample oracle (upper bound) |
|---|---|---|---|---|---|
| 1 | 0.7243 | −0.0013 | −0.0011 | −0.0009 | +0.0573 |
| 2 | 0.6462 | +0.0041 | −0.0012 | 0.0000 | +0.0804 |
| 3 | 0.7218 | −0.0016 | −0.0007 | −0.0244 | +0.0720 |
| 4 | 0.7431 | +0.0028 | −0.0017 | −0.0007 | +0.0279 |

- The surrogate's only positive positions (2, 4) gain ~+0.003–0.004, about 2σ
  above the random control; positions 1 and 3 are negative. This is inconsistent
  across positions — the signature of noise/overfitting, not a real effect.
- The **fixed control vector never helps** (Δα ≤ 0 everywhere): the optimal score
  direction is request-specific, so a fixed direction learned on train does not
  transfer. The random control is also flat/negative.
- The **oracle** headroom (+0.03–0.08 α) confirms the 16 candidates leave room,
  but it requires re-choosing the direction per request. A neuron push is one
  fixed rank-1 direction in 2560-D hidden space; a dense request-specific
  direction cannot be expressed by it (expected overlap ≈ 1/√2560 ≈ 2%).

## R4 — Ledger tok/s and decision

Ledger (spec 81 / spec 77 M constants):
`tok/s = τ·1000 / ((222+196·K)/4.25 + 25.3)`,
`τ(K) = 1 + Σ_{j=1}^{K-1} Π_{i=1}^j α_i`. **DERIVED** (`bench/r4_verdict.json`).

- Baseline (all cycles, MEASURED): α=[0.713,0.643,0.697,0.776] → best **10.09 tok/s** at K=2.
- Best surrogate steering (held-out, GUESS): **10.16 tok/s** — Δ ≈ 0.0%.
- Fixed control vector (DERIVED): **10.15 tok/s** — Δ −0.1%.
- Per-sample oracle (upper bound): 10.88 tok/s — +7.1%, **not realizable** by a fixed push.

**Decision: NO-GO for the env-gated engine hook.** There is no measured
held-out gain to justify it: the best fixed steering is flat, the rigorous upper
bound for fixed steering is flat/negative, and the only large gain needs
per-request adaptivity that a neuron push cannot provide. The dominant unary-logit
path is unmeasurable offline here (no `lm_head`, target load forbidden), so a live
test would be a shot in the dark rather than a confirmation of a measured effect.

If the idea is ever revisited, the only version with a plausible payoff is a
*learned per-request steering vector* (a control vector conditioned on the target
features), not single-neuron pushes — but that is a different, larger change and
still needs a live harness to score the unary path.

---

### Reproduce
```bash
cd spec/ideas-25tps/81-neuron-steering-feasibility
python3 bench/common.py            # baseline α (MEASURED)
python3 bench/sensitivity.py       # scorer sabotage/ceilings
python3 bench/r1_score_space.py    # q reproduction + control vector + oracle
python3 bench/probe_codebook.py    # why from-weights forward pass is blocked
python3 bench/r2_neurons.py        # surrogate neuron shortlist + random control
python3 bench/r4_verdict.py        # ledger + verdict
```
No target model, no engine build, no gpujob. Only the dump files and the drafter
safetensors (read-only); all computation is numpy/torch on CPU.
