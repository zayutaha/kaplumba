# Plan

## Evidence and design

The working Splash checkout is `/private/tmp/splash-s2-integrated`, branch `experiment/s2-integrated`, with uncommitted MTP changes. In `runtime/model/Runtime.cpp`, `encodeMtpDraftBatchGraph` reads stem, auxiliary, linear and `prefillBuffers` from `prefillArena`; the production completion path can release that arena. The instrumentation build suppresses this release. `Qwen4ExpTarget::addMtpDraftStep` and `addMtpPrefill` use `Qwen4Steps::prefillScratch` and block records; that accessor calls `ensurePrefillScratch`, which can reallocate the entire Qwen prefill buffer after retirement. Therefore moving stem buffers alone is insufficient. The production failure is a code-path finding, not a reproduced end-to-end crash.

Build a complete access inventory from both MTP draft and final KV-only step, including scratch fields, block/index records, alignment, per-lane and proposal dependencies. Introduce bounded decode-lifetime storage and explicit views sized from actual dispatch requirements, not assumed one-row sizes. Keep it alive through command completion; avoid aliasing any buffers with overlapping GPU graph lifetimes. Retain a temporary controlled baseline mode for measurement and remove it after evidence collection if not useful.

Prompt processing retains its full arenas until all relevant lanes and retries finish. Generation uses the bounded owner. A later prompt re-admits and rebuilds prompt scratch with failure propagated without corrupting active requests. Update `RuntimeArenas.*`, `Runtime.cpp`, `Qwen4Steps.*`, `Qwen4ExpTarget.*`, planning/accounting in `ModelSizing.*` and `MemoryPlan.*`, and focused engine tests as the inventory requires. Preserve actual allocation admission and cache-growth rollback in `Runtime::Impl::growExpertArena`; do not promise its full freed byte count is usable under pressure.

## Measurement and verification

First establish an allocation ledger with production-equivalent scratch release and OS `phys_footprint`; the existing `/usr/bin/time -l` peak alone cannot show phase-specific usage. Select a supported OS measurement method or external phase sampling and validate it against `/usr/bin/time -l`; do not use `ru_maxrss` as footprint. Compare baseline and candidate on the same checkpoint, memory budget and prompt suite in interleaved A/B order. Separate prefill, first-token and decode phases, GPU time, read bytes, request waits and CPU wall time. An `iostat` rate is system-wide activity, not proof of model wait. Avoid concurrent model instances; record guard, swap and memory pressure.

Use at least three distinct real prose prompts, one with at least 2,000 input tokens and each with at least 1,000 generated tokens, with fixed reproducible seeds and the user policy in the spec. Do not substitute repeated token IDs or concatenated fragments for prose. Repeat independent A/B pairs at least three times where feasible, report all runs and medians/ranges, and state if early EOS prevents the requested output. The previously interrupted 1,024-token oracle run provides no sustained rate. Its 7 GiB configuration was refused under critical pressure when extra KV was allocated; 6 GiB started but was interrupted.

## Sequencing and requirement mapping

- R1: T1 inventory and measurement harness.
- R2 and R3: T2 scratch ownership, T3 retirement/recreation and accounting, T4 correctness/lifetime tests.
- R4: T3 admission and cache handoff, T5 cache/read instrumentation.
- R5 and acceptance: T4 correctness and negative controls, T5 interleaved long-workload A/B and evidence audit.

## Risks and fallbacks

One-row MTP kernels may require padded rows or shared prefill layouts; derive sizes from actual operators and validate boundaries before freeing anything. Multiple lanes and asynchronous GPU commands may overlap, so lifetime must be proven, not inferred from host completion alone. If 256 MiB is not saved, record the measured result and leave acceptance open; investigate other allocations under an amended plan. If a complete matched target cannot be assembled within the user's download constraint, label mixed-pair evidence and leave matched-model acceptance open. If admission denies cache growth, retain or restore the original usable cache and report the refusal.
