# 84 — Max-Exact 14.1 tok/s at 10.7 GB

## Goal
Achieve **$\ge 14.1\text{ tok/s}$** multi-turn decode speed on Apple M4 Pro under strictly **$\le 10.70\text{ GB}$ steady-state resident memory** with **100% exact output** (greedy token-identical, sampled distribution-exact).

## Non-goals / Restrictions
- **Strictly 10.70 GB Steady-State Footprint**: Steady-state `phys_footprint` must not exceed 10.70 GB (0.0 MB swap growth, `--expert-memory 4950M`, 2,362 slots / 4,738 MiB arena, `assert_config.sh` PASS mandatory).
- **Zero Quality Loss**: Output must be 100% bitwise/token-identical for greedy decoding and distribution-exact for sampled decoding.
- **No KV Quantization**: Retains standard int8 symmetric KV cache.
- **No New Hardware**: Single Apple M4 Pro (20 GPU cores, 273 GB/s unified memory, internal SSD).
- **No Python in Runtime**: Implementation in C++/Metal inside `runtime/model/` and `runtime/metal/`.
- **One Model Process**: All live runs serialized via `bench_common/gpujob.py` with `assert_config.sh` verification.

## Levers & Requirements
- **R1 Aligned Expert Streaming & Read-Ahead Optimization**: In `WeightSource.cpp` and `splash-chat`, ensure expert preads utilize the hardware read-ahead buffer (`F_RDAHEAD`) without double-buffering resident model pages, lifting effective SSD throughput from ~4.13 GB/s to $\ge 4.48\text{ GB/s}$.
- **R2 Inter-Cycle Command Seam Overlap**: In `Runtime.cpp` / `ExpertStore.cpp`, eliminate the 10.7 ms inter-cycle idle seam by preparing and dispatching the next cycle's demand reads before waiting for GPU command buffer completion.
- **R3 Exploration Spike Smoothing**: In `VerifyBudget.hpp`, smooth the 8-row exploration spikes in sampled decoding without starving the online adaptive model of training labels.
- **R4 Sabotage Verification**: Deliberately sabotage each change, run tests to verify they fail with diagnosable errors, then revert before committing.
- **R5 Bitwise Identity**: 100% greedy token identity verified against baseline across test suite (`short`, `mid`, `paste5k`).
- **R6 Live Decode Performance & Memory**: Demonstrate $\ge 14.1\text{ tok/s}$ decode speed on multi-turn chat at $\le 10.70\text{ GB}$ steady-state footprint.

## Acceptance Criteria
- Multi-turn decode speed reaches $\ge 14.1\text{ tok/s}$ measured via `gpujob.py` across tg4 scenario.
- Steady-state footprint $\le 10.70\text{ GB}$ confirmed by `assert_config.sh`.
- Greedy test suite produces 100% identical outputs (matching baseline MD5s).
- All sabotage tests pass.
