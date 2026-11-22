# 75 — Integrate and verify P10 (typeahead cut) and P29 (fixed split-K)

## Goal
Integrate the two validated winning ideas from spec 72 into the production splash engine and splash-chat launcher:
1. **P10 (2048-aligned typeahead prefix cut)**: Pre-computes prompt KV cache in the background during user typing, aligned to 2048-token chunk boundaries. Cuts post-Enter TTFT by ~5.5 seconds with exact answer identity.
2. **P29 (Fixed split-K on narrow projections)**: Replaces variable splits with fixed $S=4$ split-K partitioning on narrow projections ($N \le 640$) in prefill under `SPLASH_SPLIT_INVARIANT=1`. Delivers a verified ~120 ms speedup on long pastes with bitwise identical output.

## Non-goals / Restrictions
- **Strict 10.7 GB memory limit**: Resting memory footprint must remain $\le 10.7\text{ GB}$ (arena strictly 4950M / 2362 slots). NEVER use 9200M. The mandatory guard `assert_config.sh` must pass on every start.
- **Zero quality loss**: Bitwise identical outputs for P29 across all matrix dimensions $M=1..1664$; greedy identical output for P10 against cold prefill baseline across test prompts.
- **No KV cache quantization**: KV cache stays int8 as configured.
- **Single-model serialization**: All model benchmarks run via `gpujob.py` with zero concurrency.

## Requirements
- **R1 (Engine)**: Apply the fixed split-K patch to `runtime/ops/LinearGguf.cpp` in `splash-exact`. Ensure split scratch buffers are properly allocated when `splits > 1`.
- **R2 (Client)**: Update `~/.kaplumba/bin/splash-chat` to implement `cut_2048_aligned(text)` under `SPLASH_CHAT_TYPEAHEAD=1`, preserving `--expert-memory 4950M` and the 10.7 GB guard.
- **R3 (Verification & Sabotage)**:
  - P29: Re-verify bitwise identity across $M$ and confirm sabotage breaks.
  - P10: Re-verify greedy output md5 match across prompts and confirm post-Enter TTFT reduction.
- **R4 (No Regressions)**: Existing multi-turn decode throughput must not regress.

## Acceptance Criteria
- **A1**: `assert_config.sh` prints `GUARD PASS: 10.7 GB config confirmed (2362 slots, 4738 MiB arena)` on server start.
- **A2**: Bitwise identity test passes for P29; sabotage test fails as expected.
- **A3**: Greedy identity suite (`short`, `chat4`, `mid`, `paste5k`) matches md5 hashes 100%.
- **A4**: Typeahead active reduces post-Enter TTFT by $\ge 4.0\text{ s}$ on a $\sim 4,000$-token prompt without memory growth.
