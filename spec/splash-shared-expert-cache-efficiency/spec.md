# Shared expert cache efficiency

## Goal

Reduce the physical memory needed by Splash's expert cache while maintaining or improving end-to-end token generation speed, by investigating a byte-budget cache shared across expert layouts. Evaluate the change on Qwen3.8 Flash Next with native MTP, distinct prose prompts and sustained generation.

## Restrictions

- Preserve exact target routing, greedy output and distribution-exact sampled decoding; never skip or change a required expert. Preserve DFlash and target-only operation.
- Do not change the target checkpoint, quantize KV, bypass the 18 GiB process guard, violate the model lock, or download the explicitly excluded second abliterated shard.
- Existing per-layout behavior remains available as a control. Do not claim saved RAM from reduced logical allocation alone, or claim a speedup from offline cache hits alone.

## Requirements

1. Establish production-equivalent baseline memory by phase, cache occupancy by layout, physical SSD traffic, exposed wait, decode rate, and target correctness. Specify model identities and memory pressure.
2. Investigate and design a single byte-budget cache spanning every expert layout, including currently resident singleton layouts. Account for native formats, alignment, fragmentation, slot tables, GPU bindings, staging, in-flight leases, pinned routes, admission failure, and safe rollback. Bound metadata and transient allocations.
3. Replay candidate replacement and admission policies against held-out prompt traces and the existing two captures. Report byte-weighted demand misses and capacity, separating hindsight bounds from causal policies. Preserve exact demand priority; predictions may not change routing.
4. If experiments justify it, implement behind an explicit option and compare with the existing cache at equal physical footprint, then at reduced footprint. Before candidate runs, collect at least three interleaved control/control pairs per workload; use the largest absolute within-pair throughput difference as the noise envelope, report all individual rates, and compare candidate versus baseline medians and minima over at least three interleaved A/B pairs. Both candidate median and minimum must be no lower than their baseline counterparts minus that envelope on each workload; any control failure, inconsistent environment or insufficient repetitions fails the criterion. The minimum is a conservative observed worst case, not a statistically estimated percentile.
5. Test with the user's policy: temperature 0.7, top-p 0.80, top-k 20, min-p 0, presence penalty 1.5, repetition penalty 1.0. Use at least three distinct real prose prompts, one of at least 2,000 input tokens, each with 1,000 generated tokens unless EOS prevents it. Record exact prompts/tokens, seeds, output lengths, acceptance and timings. Include multi-request reuse, cold and warm cache, cancellation and memory pressure.

## Acceptance criteria

- A production-equivalent experiment demonstrates reduced measured generation-phase physical footprint relative to matched baseline without reducing useful cache capacity through unaccounted OS page cache; report exact reduction and peak memory, and keep within 18 GiB.
- Interleaved repeated A/B runs meet requirement 4 and report medians, spread and lower-tail rates. Report SSD bytes and exposed wait, TTFT and prefill throughput. At least three independent A/B pairs per workload; no 25 tok/s claim without meeting that target consistently.
- Greedy matches target-only; sampled acceptance and rejection are distribution-exact; demand correctness, boundary, failure and rollback cases pass, including fail-first negative controls for claimed coverage.
- No model/code checkpoint ambiguity: identify target and draft, and label mixed-variant results. An incomplete matched checkpoint leaves matched-checkpoint acceptance open.
- Sampled correctness uses an independent CPU probability reference and deliberate negative controls for proposal probabilities, acceptance, residual correction and state rollback; exercise zero and full acceptance, rejection at each position, EOS and requested penalties. Statistical end-to-end sampling checks supplement but do not alone prove exactness. Track implementation and confidence limitations explicitly.
- Report phase-synchronized process physical footprint, Metal allocation categories and host memory/swap alongside physical storage traffic. Fix and report the file-cache policy for each A/B arm. If OS file-cache effects cannot be isolated or bounded in the unified-memory budget, state that and leave the physical-saving criterion open.

## Open questions

- What reduction can be achieved without a measurable speed loss on independent 1,000-token prose outputs? Existing replay suggests up to 1.50 GB arena reduction on two short DFlash traces; production overhead and MTP generalization remain unknown.
- Which allocator and replacement policy safely manage variable-size planar expert formats without excessive fragmentation, staging or synchronization? Resolve by design and measurement.
- Which complete matched target/MTP files are available within the user's restriction on downloading shard 2?
