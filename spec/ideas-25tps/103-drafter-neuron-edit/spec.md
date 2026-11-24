# spec 103 — coordinator edits drafter neurons directly (sparse neuron edit through the REAL unary path)

## Goal
User 2026-11-24: "then edit the neuron, do it yourself". Spec 102: per-step ideal corrections reach α1 0.95 (vs 0.713)
but no closed-form map predicts them. Finding: spec 80's trainer (ft3 LoRA, +0.8%) used the dump's STORED unary
logits, so gradients reached only the selector edge — the drafter body's main output path (final hidden · target
output.weight) was never optimised. Here: pick a small set of drafter MLP neurons by gradient attribution on train
requests and edit only their weights (down_proj columns, gate/up rows) with gradients flowing through the faithful
unary path (spec 102 GgufOutputHead) + edge + engine sampler; held-out α by request.

## Restrictions
Edits only to selected neurons' weights (report count, ≤ 1% of drafter params unless a stage says otherwise);
drafter file untouched (edited copy saved separately); exact output by verification; no target load (output.weight
rows only), no engine build; one drafter copy; held-out split by request; random-neuron control with the same budget.

## Requirements
R1 Faithful differentiable forward (unary = h·W_cand + edge, engine sampler) matching spec 102 R1 α (±0.005).
R2 Attribution: per-neuron |∂loss/∂down_proj[:,n]| on train; top-N per layer.
R3 Edit top-N (N ∈ {64, 256, 1024}) in the last 1–2 layers; held-out α1..α4 vs baseline and random-N control.
R4 If held-out gain > control: scale N/layers until it stops improving; ledger tok/s; record what live test needs
   (engine loads an edited safetensors → convert path).
