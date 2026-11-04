# Plan

## Existing evidence

`spec/splash-mtp-memory-lifetime/research.md` is the related research and records fixed-layout and idealized all-seven-layout cache replay. On two short DFlash traces, a 5.8 GB global variable-size LRU produced less logical missed payload than a 7.296 GB fixed arena. A reuse-aware candidate was chosen on those traces and also screened on a 128-output continuation of the same short prompt. These are not production allocations, measured SSD reads, independent sampled MTP performance, or proof of a 1.50 GB physical saving.

## Architecture and sequence

T1 establishes production-equivalent physical phase and cache accounting. T2 captures a diverse, prompt-disjoint and long-output route/slot/read dataset; construct causal offline replay with exact expert bytes, event ordering and validation. For MTP decode, capture the proposal token IDs and request/cycle identity at the first target streamed-expert host handoff, where the proposal command has already completed and the target graph is already paused. The capture must use the existing shared decode buffer and add no command, event, or CPU/GPU readback barrier; it is diagnostic-only and must be disabled unless the existing route-trace opt-in is enabled. Record proposal count from bounded verify-row metadata and reject invalid/missing buffer spans. This trace is evidence for offline prediction only; it does not establish predictive value or enable admission. T3 designs an allocator capable of variable-sized format-specific plane regions and per-expert descriptors, sharing memory across all layouts. It must preserve lease generations, pinned routes, GPU completion lifetime, contention, and staging ownership. Investigate reclaimable chunks or slabs, compaction-free alternatives and bounded fragmentation before selecting a representation. Compare the existing policy, global LRU and a reuse-aware candidate at matched bytes; use only prior information for live decisions. No target route may depend on speculative prediction.

T4 implements one small independently verified step at a time if evidence justifies it: `runtime/model/ExpertStore.*`, `SlotRecycler.*`, expert routing/Metal binding and memory accounting under `runtime/engine/MemoryPlan.*` / `MemoryGovernor.*`; exact touchpoints follow the design audit. Maintain a rollback option and old path. T5 verifies greedy and sampled correctness, failures, cancellation, concurrency, lease safety, no regressions and production memory. T6 runs trace-off interleaved A/B/A/B comparisons, including control/control noise measurement and the user's workload. Use the real force-load path and one model process; record `/usr/bin/time -l` peak and supported phase-specific physical-footprint sampling.

T4.1 implements the first reversible allocator experiment step: honor `SPLASH_EXPERT_SLOTS_BY_LAYOUT` in the `ExpertStore` constructor. The variable already parses and validates a fixed slot count per shared layout pool in `capacityPlanOf()` and is used during `grow()`, but startup previously passed `allowTable=false`. Constructor startup now honors the table when set; empty/unset keeps the existing automatic capacity plan. This enables static per-layout repartitioning under the existing aggregate arena budget, with separate per-layout Metal buffers unchanged. It is an experiment control, not a dynamic shared allocator or performance claim. Count, per-pool min/max, aggregate budget, per-buffer cap and block-isolation validation remain enforced.

Before T4, record checkpoint identities and resolve whether a complete matched pair exists without violating the shard restriction; mixed-pair experiments remain labeled and cannot close matched-pair acceptance. T1/T2/T6 together record phase boundaries, actual allocations, occupancy by layout, physical SSD activity, exposed waits, decode rates, correctness and system pressure. Fix file-cache policy across arms and record host memory, swap and disk counters; leave physical-saving acceptance open if OS cache cannot be bounded. Preserve raw artifacts and hashes; reserve prompt-disjoint traces for evaluation and distinguish causal replay from hindsight bounds. Use a documented fixed seed schedule, exact prompt text/token IDs, output counts and explicit EOS handling; run cancellation and pressure as separate correctness cases, not timed throughput samples.

## Requirement mapping

- R1: T1, T2 and T6.
- R2: T3 and T4, safety validation T5.
- R3: T2 and T3.
- R4: T4 through T6.
- R5: T2, T5 and T6.

## Risks and fallbacks

Shared layouts currently have distinct planar allocations and GPU descriptors. Dynamic packing may require repacking, fragmentation or synchronization that exceeds the saving. Large prefill scans and incorrect prediction may evict hot experts. SSD reads and GPU work can overlap; distinguish resident misses from physical read and wait. If any check regresses or the permitted noise envelope cannot be established, retain the existing path and leave acceptance open. The current sampled MTP graph, real production workspace release, matched checkpoint and 1,000-output throughput remain independent prerequisites, not assumed passes.
