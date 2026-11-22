# 77 Tasks — Shared-Expert Speculative Draft Tree

- [ ] T01 Capture offline candidate-expert overlap distribution on standard chat dataset (`data200k` / `heldout`) to calibrate overlap boost $\beta$.
- [ ] T02 Implement expert-overlap candidate rescoring in `runtime/metal/kernels/decode/sampling.metal` and `DraftSelector.cpp`.
- [ ] T03 Ensure exact $\tilde{q}$ probabilities are written to `q_probs` and consumed by `accept_sampled_lane`.
- [ ] T04 Sabotage verification: intentionally corrupt $\tilde{q}$ normalization or invert overlap, verify statistical rejection / identity failure, and revert.
- [ ] T05 Run Gate 1 unit tests and test greedy identity across `short`, `mid`, `chat4`, `paste5k`.
- [ ] T06 Measure live multi-turn decode speed via `gpujob.py` under strictly 10.70 GB config, verifying $\ge 25.0\text{ tok/s}$.
