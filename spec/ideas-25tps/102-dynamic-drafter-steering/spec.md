# spec 102 — DYNAMIC (per-step) steering of the DFlash2 drafter, closed-form, no retraining

## Goal
User 2026-11-24: "don't retrain it; do the neuron thing (read the LLM's neurons, then edit them to fix stuff) — try
that with dflash, keep trying until you get somewhere." Spec 81 tried a FIXED neuron push / fixed control vector:
NO-GO (held-out Δα −0.001…+0.004, inside the random control), and its forward pass was not faithful (it did not use
the target's output.weight as the drafter's vocab head). New angle from the literature: "Steering Pretrained
Drafters during Speculative Decoding" (Berdoz et al., AAAI 2026, arXiv 2511.09844): a steering vector computed
EACH STEP from the verifier's hidden states and injected into the drafter (+22% greedy / +35% sampled accepted
tokens on their drafters). Spec 81 found a per-request ORACLE direction worth +0.03..0.08 α — dynamic steering is
how to approach it. Here: estimate whether a per-step, input-dependent steering vector, obtained in CLOSED FORM (no
gradient training of drafter weights), raises held-out acceptance α.

## Restrictions
- Drafter weights unchanged (no fine-tune / LoRA / distillation). Allowed: (1) read activations ("neurons"),
  (2) closed-form linear maps (least squares / ridge / PCA / mean differences, ROME-style rank-1 solves) from
  features available at draft time (target features the drafter already receives, drafter states, previous accepted
  tokens) to a residual-stream steering vector at one or more drafter layers, (3) neuron-level edits found by reading
  activations (e.g. which intermediate neurons separate accepted vs rejected drafts) applied as input-dependent
  scalings. Any learned parameters must total ≤ 8 MB and cost ≤ 0.2 ms per draft step.
- Exact output stays guaranteed by verification (drafter-only change). No target-model load, no engine build, no
  gpujob; reading single tensors (e.g. the target's output.weight from the GGUF) is allowed. One drafter copy, RAM
  ≤ 6 GB. No new hardware.
- Train/held-out split BY REQUEST. Every gain must beat a shuffled-feature control (same map, permuted inputs).

## Requirements
R1 Faithful drafter forward on ~/.kaplumba/data/draft-proofreader/ reproducing today's q with the real vocab head
   (target output.weight); α1 within ±0.005 of spec 78's audit (0.713). Reuse spec 81 bench/common.py and spec 78
   audit.py.
R2 Per-step "ideal" correction: for each train draft position, the residual delta at layer L that most raises
   Σ min(q,p) (or lowers KL(p‖q)), e.g. via the logit-space target pushed back through the head/last layer
   (least-squares / a few Newton steps on that single vector — this is solving for an activation, not training).
   Report the oracle Δα of these ideal deltas (upper bound).
R3 Closed-form predictors of the ideal delta from draft-time features (ridge, low rank r ∈ {8,32,128}); also
   neuron-reading variants (activation-conditioned scaling of top-separating neurons). Held-out α1..α4.
R4 Verdict with the ledger tok/s = τ·1000/((222+196·K)/4.25 + 25.3); list what an engine hook would need. Keep
   iterating on new variants while held-out Δα > control and improving; stop after 3 consecutive variants with
   no held-out gain. Report: evidence/report.md (MEASURED/DERIVED/GUESS).
