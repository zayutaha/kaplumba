# Goal
Reduce active Inkling KV RAM in a single long, still-generating chat by bit-exact compression of older global-attention pages, keeping the live local window raw. Previous 32k/64k estimates of 290/585 MiB are hypotheses. Measure active allocation and total physical footprint. Idle savings do not count.

## Requirements
1. Implement a reversible BF16 block codec and measure real active KV, independently for K and V, including headers, offsets, raw fallbacks, alignment and workspace. Use generated public test text, not private user conversations. Cover raw fallback, unusual bit patterns and corruption handling.
2. Probe whether attention can consume compressed pages incrementally with bounded scratch. Keep temporal ordering, precision and arithmetic identical. Benchmark the ordinary attention entry as well as decode for representative long contexts. Avoid full-history materialization, quantization, eviction of required history, extra disk traffic or extra hardware.
3. Keep only changes that save physical memory and preserve quality. Report actual byte and time measurements separately from projections. If codec or access path fails its gate, leave production alone and document the limiting measurement. Capture a runnable prototype even if live integration is blocked.

## Acceptance
Bitwise BF16 restoration; unchanged attention output/logits and greedy tokens for any runtime candidate; lower matched active KV allocation and OS footprint; no repeatable regressions in decode or first-token time outside baseline spread. Include active 8k/32k/near-64k where supported. Run interleaved pairs on one model at a time. Open questions: measured savings and feasible read bandwidth.
