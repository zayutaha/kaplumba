# Design and sequence
1. Instrument subsetFinish and compare real singles, pairs, tails and four-full-tile runs. Replay exact listed passes with shared 32x32 weights on the same matrix descriptor.
2. Move ready shared FFN branches to CPU, preserving slice order, rounding and dependencies. Measure exposed joins.
3. Audit overlapping expert read ranges. Evaluate removal of redundant reads and exact repack where physical traffic and memory permit.
4. Specialize small-M split-invariant prefill using the original 32x64x64 operation. This is a follow-up latency lane and gets no paste speed credit without measurement.
5. Combine only passing paths on a common revision. Serialize GPU runs via gpujob. Alternate baseline and candidate at least five times, recording medians, spread, swaps, bytes, peak and decode. Check deliberate faults fail identity before claiming coverage.
6. Independent research evaluates the compute floor and additional exact work elimination. If a candidate misses, retain evidence and reject the change for production.
