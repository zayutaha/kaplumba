# Spec 81 — neuron steering feasibility on the Splash engine (2026-11-22)

## Goal
The user asked: "check if you can do the neuron thing". This is single-neuron activation steering as described in
a Reddit guide on Qwen3.5-4B:
- add `dose * median_residual_norm[L] / ||W_down[:, n]||` to one MLP intermediate neuron n of layer L, before
  down_proj, at every token;
- find interesting neurons by random search, a gradient shortlist, or activation mining.
Decide whether, and how, this can be done on OUR model and engine. Also decide whether any version of it could help
the active goal (drafter acceptance / decode speed) without changing outputs.

## Facts
- Model: Qwen3.8-Flash-Next IQ3_S MoE, 48 blocks × 512 experts, top-10 routed, plus any shared expert/dense parts
  (check). It runs in the Splash C++/Metal engine (`~/.kaplumba/dev/wt-59-t4i`), source read-only. Weights are in
  `~/.kaplumba/models/` (splash-iq3*). There are 24 GB of RAM, so PyTorch/transformers cannot load the 51 GB model.
- Steering CHANGES outputs, so it can never ship as a speed feature (exactness rule). It is fine only as an
  experiment.
- One model process at a time, via gpujob, and only after the coordinator approves. This spec is read-only
  research: no model loads.

## Requirements
- R1 Where "neurons" live in this architecture: dense MLP vs routed experts vs shared expert. Counts per layer.
  What steering means when the neuron's expert is not routed for a token. Cite path:line in the engine and
  config.json.
- R2 How to implement it in Splash with the fewest changes:
  - which kernel or buffer to add to (the down_proj input of the shared or dense MLP, or the residual stream
    directly as a control vector, as llama.cpp's --control-vector does);
  - an env-gated design;
  - the cost per token;
  - how to get median_residual_norm (an existing dump such as `SPLASH_DUMP_STATE`?).
  Name files and functions (path:line).
- R3 Cheaper equivalent: a residual-stream control vector (one vector per layer) versus a single neuron. Does the
  engine already have any hook for that?
- R4 Relevance to the speed goal. Could steering, or the activation mining it uses, help drafter acceptance or
  decode without changing outputs (for example, using neuron or activation statistics as drafter features)? Be
  honest; "no" is an acceptable answer.
- R5 A minimal experiment plan: which neurons, which prompts, the judge setup, the number of model runs and the time
  needed.

## Acceptance
`evidence/report.md`, verdict first, every claim with path:line.
