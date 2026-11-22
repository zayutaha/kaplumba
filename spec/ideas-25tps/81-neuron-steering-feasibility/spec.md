# Spec 81 — neuron steering of the DRAFTER to raise acceptance (2026-11-22, rescoped)

## Goal
The user means steering the DRAFTER's neurons, not the target's. That is the Reddit single-neuron activation-steering
recipe: add `dose * median_residual_norm[L] / ||W_down[:, n]||` to one MLP intermediate neuron n of drafter layer L
before down_proj, at every position. Find neuron pushes (or small sets of them, or per-layer control vectors) that
RAISE the drafter's sampled acceptance α = Σ min(q, p). Outputs stay exact by construction: the target verifies
every guess, so steering the drafter can only change how many guesses are accepted, never the answer.

## Facts
- Drafter: DFlash2, 5 layers, `~/.kaplumba/models/incoai/Qwen3.8-Flash-Next-DFlash2/` (model.safetensors 1.2 GB,
  config.json). It is read-only; never write to it.
- Offline scoring data:
  - `~/.kaplumba/data/draft-proofreader/` (6275 decode records with 5-layer target features and the target's
    post-filter top-32 p; draft_reference.bin with today's q);
  - the scoring method is `spec/ideas-25tps/78-drafter-tv-audit/bench/audit.py`;
  - today's α1 = 0.713.
- The engine's q comes from the 16-candidate selector (unary + edge score + sampler filters;
  `~/.kaplumba/dev/wt-59-t4i/runtime/` `sampling.metal:1069-1529`). A steered drafter changes the unary logits.

## Restrictions
- No target-model load, no engine build, no gpujob. Only the small drafter is loaded, ONE copy, in one process
  (PyTorch or MLX), and RAM stays under ~4 GB.
- Split by request into train and held-out halves. Select neurons on train only and report on held-out. Any
  "improvement" must survive a control: random neurons in the same layer at the same dose.

## Requirements
- R1 Build a drafter forward pass on the dump that reproduces today's q (α within ±0.005 of the audit), with a
  hook point at each layer's down_proj input. If spec 80 W2's trainer exists, reuse it.
- R2 Find candidates:
  - (a) a gradient shortlist: d α / d(neuron push) on train, top 40 per layer, both polarities;
  - (b) random search over ~200 neurons at dose ±0.75 / ±1;
  - (c) a per-layer control vector, i.e. the best residual direction, as an upper bound.
- R3 Score each candidate on held-out α1..α4 against the random-neuron control.
- R4 Verdict: the best held-out Δα and its tok/s via the ledger tok/s = τ·1000/((222+196·K)/4.25 + 25.3). Is this
  worth a live test (it needs a small env-gated engine hook)?

## Acceptance
`evidence/report.md`, verdict first, numbers labelled MEASURED / DERIVED / GUESS.
