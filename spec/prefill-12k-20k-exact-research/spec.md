# Exact prefill acceleration at 12k–20k

## Goal

Find, qualify, and implement reproducible prefill improvements on current branch `stepwise-clean-3724c01`, Gxma-repacked chat, and Apple M4 Pro. The user expanded the confirmed research scope to implementation and requested at least 150 prompt tokens/s. Measure fresh prompts without prefix reuse; prioritize 12k–20k tokens and report TTFT and end-to-end prompt tokens/s. No numerical or token changes are acceptable. The performance target is a required measurement, never an assumed or fabricated result; report it unmet if the hardware and exactness constraints prevent it.

## Non-goals / restrictions

- Initial phase uses temporary probes; the user's subsequent explicit instruction authorizes implementation and testing without another approval request.
- Preserve exact raw FP32/FP16 outputs, greedy tokens, and fixed-seed sampled tokens.
- No quantization changes, KV quantization, approximation, token dropping, speculative prefill, or prefix-cache shortcuts.
- Preserve single-user Rust/raw Metal architecture, online attention, and fixed, explicitly owned scratch independent of context length. No quadratic score storage or retained allocation pools.
- One GPU workload/model instance at a time through `scripts/gpuq try --`. The user's prior authorization to load despite low reported unused memory remains applicable; record paging and memory rather than assuming validity.
- Do not claim a probe speedup as an integrated chat speedup.

## Requirements

1. Pin current source and identify actual prefill dispatches on Gxma-repacked, distinguishing historical row-major measurements.
2. Establish current long-prompt attribution and baseline where the machine permits; label unsupported or invalid measurements.
3. Research existing implementations and failed experiments before choosing candidates.
4. Use small isolated probes derived from shipping source; demonstrate that deliberate candidate corruption fails the correctness gate.
5. Preserve live arithmetic order, exact raw state, and FP16 outputs. Identify boundaries, cache/ring ordering, causal masks, query blocks, and pass continuation interactions.
6. Recommend only measured candidates; include negative results and bounded benefit estimates.
7. Specify future production-path mutation gates, real-weight quality checks, interleaved end-to-end benchmarks, and memory checks at 12k/16k/20k, with short-prompt/decode regressions.
8. Implement only qualified candidates in independently verified steps; distinguish kernel speedups from integrated acceptance and record whether 150 prompt tokens/s is achieved.
9. Qualify moving the existing BQ2 full-attention crossover from 16,384 to 8,192 keys. Require exact state/output equivalence and production route/mutation checks; retain the existing explicit BQ overrides and reject the change if integrated gain is not reproducible.
10. Audit native-rate instruments before using them for feasibility: count actual operations, store each chain/SIMD group's outputs separately, use correctly typed finite inputs, and validate deliberate measurement corruptions. Treat measured fixture rates as observations, not universal hardware ceilings.

## Acceptance criteria

Acceptance requires exact production-path outputs/tokens and reproducible end-to-end improvement exceeding A/A variation, with at least 150 prompt tokens/s on fresh 12k–20k prompts. Kernel-only results cannot satisfy it. Preserve reproducible evidence, rejected experiments, and an honest acceptance status if the target remains unmet.

## Open questions

None about user scope. Whether a candidate is correct, profitable, and sufficient at each prompt length is an experimental result, not assumed acceptance.
