# Implementation notes — spec 81
- 2026-11-22 created from a user request (Reddit neuron-steering guide pasted).
- Result: NO-GO. Best held-out Δα from a fixed neuron push is ≈ −0.001…+0.004, inside the random-neuron control.
  The score-space fixed-direction bound is ≤ 0. Only a per-request oracle shows +0.03-0.08, and that is not
  realisable.
- Caveat: the neuron level is GUESS-grade. The worker could not run a faithful forward pass, because the drafter
  has no vocab head and uses the target's `output.weight` in the GGUF. The worker treated reading that tensor as
  "loading the target", which is too strict; reading one tensor is fine.
- Coordinator argument: a constant neuron push is a fixed bias added to that layer's down_proj output, so it is a
  strict subset of what weight fine-tuning can learn. ft3 (gradient LoRA fine-tune, soft KL) got only +0.8%, so
  a fixed push will not beat it. Not pursuing further.
