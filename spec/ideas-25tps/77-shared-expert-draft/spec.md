# 77 — Shared-Expert Speculative Draft Tree (Exact 25+ tok/s at 10.7 GB)

## Goal
Achieve **$\ge 25.0\text{ tok/s}$** multi-turn decode speed at strictly **$\le 10.70\text{ GB}$ steady-state resident memory** with **zero quality loss** (100% distribution-exact under rejection sampling, greedy token-identical). Cuts cycle SSD read volume from 971 MB to $\le 400\text{ MB}$ by guiding multi-candidate draft proposals toward tokens whose routed experts overlap with already-scheduled / resident experts.

## Non-goals / Restrictions
- **No memory increase**: Zero additional heap allocation. Operates strictly inside the existing 2,362-slot arena (~4,738 MiB) and 10.70 GB footprint ceiling.
- **No quality loss**: Output must be mathematically distribution-exact for sampled decoding (via standard rejection sampling $\min(1, p/q)$) and greedy token-identical.
- **No KV quantization**: Retains standard int8 symmetric KV-cache format.
- **No Python in engine runtime**: Implementation in C++/Metal within `runtime/model/` and `runtime/ops/`.
- **No new hardware**: Single M4 Pro box (20 GPU cores, 273 GB/s unified memory, internal SSD).

## Requirements
1. **R1 Candidate Overlap Scoring**: In draft selection (`draft_select_dflash` in `sampling.metal` / `DraftSelector.cpp`), score candidate tokens at proposal positions $1..7$ by their expert overlap with the cycle's anchor and preceding draft proposals.
2. **R2 Exact Proposal Tracking**: Record the modified proposal distribution $\tilde{q}(x)$ faithfully into `q_probs`, ensuring the target model's rejection sampler (`accept_sampled_lane` in `sampling.metal`) computes exact acceptance $\min(1, p(x)/\tilde{q}(x))$ and residual sampling without divergence.
3. **R3 Fallback Invariance**: If candidate tokens exhibit no expert overlap advantage, gracefully fall back to the unweighted top-1 candidate, matching baseline behavior.
4. **R4 Sabotage Verification**: Per AGENTS.md §3.4, deliberately sabotage the overlap scoring or $\tilde{q}$ tracking, confirm that acceptance/identity tests fail with clear diagnostic output, and revert.
5. **R5 Identity Verification**: Greedy token identity confirmed on standard test scenarios (`short`, `mid`, `chat4`, `paste5k`).
6. **R6 Performance & Memory Gate**: Demonstrate $\ge 25.0\text{ tok/s}$ sampled decode speed on multi-turn chat at $\le 10.70\text{ GB}$ steady-state memory.

## Acceptance Criteria
- Multi-turn sampled decode speed $\ge 25.0\text{ tok/s}$ measured via `gpujob.py`.
- Steady-state footprint $\le 10.70\text{ GB}$ (0 MB swap growth).
- Greedy identity: 100% match on test suite.
- Sabotage test passes (coverage verified).
