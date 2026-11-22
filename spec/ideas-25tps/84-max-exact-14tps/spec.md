# 84 — Max-Exact 14 tok/s at 10.7 GB

## Goal
Achieve **$\ge 13.8\text{ to }14.1\text{ tok/s}$** multi-turn decode speed on Apple M4 Pro under strictly **$\le 10.70\text{ GB}$ steady-state resident memory** with **100% exact output** (greedy token-identical, sampled distribution-exact). Squeezes the maximum possible throughput from the hardware by:
1. Re-ordering SSD read emission from projection-major to expert-major ($k$-contiguous) to maximize hardware SSD read bursts.
2. Eliminating forced 8-row full-block exploration spikes in sampled decoding.
3. Adding page-cache-aware victim tie-breaking in the expert cache.

## Non-goals / Restrictions
- **Strictly 10.70 GB Steady-State Footprint**: Steady-state `phys_footprint` must not exceed 10.70 GB (0 MB swap growth, `--expert-memory 4950M`).
- **Zero Quality Loss**: Output must be 100% bitwise/token-identical for greedy decoding and distribution-exact for sampled decoding.
- **No KV Quantization**: Retains standard int8 symmetric KV cache.
- **No New Hardware**: Single Apple M4 Pro (20 GPU cores, 273 GB/s unified memory, internal SSD).
- **No Python in Runtime**: Implementation in C++/Metal inside `runtime/model/`.
- **One Model Process**: All live runs serialized via `bench_common/gpujob.py` with `assert_config.sh` verification.

## Requirements
- **R1 Expert-Major Emission Order**: In `ExpertStore.cpp:1823-1830`, change the deferred packed read dispatch from projection-outer ($z \in [0, 2]$) to expert-outer ($k \in [0, \text{count}-1]$). This places all 3 projections of an expert adjacent in the reader queue, enabling contiguous SSD preads.
- **R2 Exploration Waste Elimination**: In `VerifyBudget.hpp` / `Runtime.cpp`, disable wasteful 8-row exploration spikes for sampled batches (`SPLASH_VERIFY_EXPLORE_CYCLES=0`), preventing catastrophic ~1,790 MB SSD read spikes on exploratory cycles.
- **R3 Page-Cache Aware Eviction Tie-Break**: In `GlobalSlotPool.hpp:306-329`, when multiple L2 victim slots share the oldest touch time (or within a narrow recency window), prefer evicting slots whose backing expert is marked resident in the OS file cache.
- **R4 Sabotage Verification**: Per AGENTS.md §3.4, deliberately sabotage each change (e.g. invert emission offsets, corrupt victim selection), verify that the tests detect the sabotage and fail with diagnosable errors, then revert.
- **R5 Bitwise Identity**: 100% greedy token identity verified against baseline across test suite (`short`, `mid`, `paste5k`).
- **R6 Live Decode Performance & Memory**: Demonstrate $\ge 13.5\text{ to }14.1\text{ tok/s}$ sampled decode speed on multi-turn chat at $\le 10.70\text{ GB}$ steady-state footprint.

## Acceptance Criteria
- Multi-turn sampled decode speed reaches $\ge 13.5\text{ tok/s}$ (target 13.8–14.1 tok/s) measured via `gpujob.py`.
- Steady-state footprint $\le 10.70\text{ GB}$ confirmed by `assert_config.sh`.
- Greedy test suite produces 100% identical outputs (matching baseline MD5s).
- All sabotage tests pass.
