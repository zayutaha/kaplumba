# 76 — Context-Elastic Expert Arena (2,362 → 3,562 slots on short/medium context)

## Goal
Double expert cache efficiency for short and medium context chat turns ($\le 2,048$ tokens) by dynamically lending unused KV-cache reservations into expert slots. Expands the expert arena from **2,362 slots (~4,738 MiB) to ~3,562 slots (~7,140 MiB)** during common chat turns, lifting the cache hit rate from **52% to ~75%**, cutting SSD read volume by ~50%, and lifting decode speed to **21–24 tok/s**, while strictly guaranteeing **$\le 10.70\text{ GB}$ steady-state resident memory** and **zero quality loss**.

## Non-goals / Restrictions
- **No memory increase**: Steady-state `phys_footprint` must remain strictly $\le 10.70\text{ GB}$ (zero swap growth, transient prefill peak $\le 11.61\text{ GB}$).
- **No quality loss**: Output must be 100% token-identical (greedy) and distribution-exact (sampled).
- **No KV quantization**: KV-cache format remains int8 symmetric as currently shipped.
- **No Python in product code**: Engine logic remains C++/Metal in `runtime/model/`.
- **No new hardware**: Single M4 Pro box (20 GPU cores, 273 GB/s, internal SSD).

## Requirements
1. **R1 Elastic Headroom Derivation**: Derive the exact available memory delta between maximum context (16,384 tokens) and short context ($\le 2,048$ tokens).
2. **R2 Dynamic Slot Provisioning**: Implement `SPLASH_CONTEXT_ELASTIC_ARENA=1`. When active context length $\le 2,048$, allocate up to ~3,562 expert slots.
3. **R3 Graceful Downscaling**: Between 2,048 and 4,096 tokens, smoothly scale slot budget down from 3,562 to 2,362 slots.
4. **R4 Safe Eviction on Growth**: When context expands, the LRFU slot recycler evicts the coldest unreserved slots down to the target capacity without stalling in-flight token generation.
5. **R5 Exactness Verification**: Greedy token identity on `short`, `mid`, `chat4`, `paste5k`. Sabotage check required per AGENTS.md §3.4.
6. **R6 Memory & Performance Gate**: Multi-turn chat decode speed $\ge 21.0\text{ tok/s}$ at $\le 2,048$ tokens, with steady footprint $\le 10.70\text{ GB}$.

## Acceptance Criteria
- Measured sampled decode speed $\ge 21.0\text{ tok/s}$ (gain $> 8\text{ tok/s}$ over 12.2 tok/s baseline).
- Output identity verified: 100% match on all standard test scenarios.
- Steady-state footprint $\le 10.70\text{ GB}$ confirmed by `footprint -p PID -f bytes`.
- Config guard and memory pressure checks pass 100%.

## Open Questions
None. Clarified and confirmed with user on 2026-11-22.
