# Expert-policy options for the 8 GB active-memory cap

## Goal

Determine whether an exact expert-retention and fetch policy can fit the Inkling 2 Mini target within the approximately 3.3 GB available for expert residency, staging and attributable source pages while preserving the current sampled decode throughput. Use the existing M4 Pro, weights, BF16 KV and captured real route trace. The result is a research decision: identify one credible policy for an isolated prototype, or document a measured no-go and the missing evidence.

## Non-goals / restrictions

- Do not edit or deploy product/runtime code, change the live service, or start any model process. This work is offline analysis only.
- Do not alter model weights, sampling distribution, KV precision, or output quality. No lossy compression, added hardware, cloud, batching, or additional model instance.
- Count expert source pages in the physical-memory budget; an OS file-cache page is not free memory.
- Treat replayed misses and packed-byte estimates as proxies. Do not claim read timing, prefetch overlap, speed, quality or active-memory acceptance from a trace alone.
- Use no Python in project code. Prefer the existing Ruby replay and tests.

## Requirements

1. Read the full trace at `spec/inkling-joint-performance/evidence/live-route-trace-20261130/routes.log`, its request ranges and prepared-byte ledger; record model/build identity and limitations.
2. Compare the existing stage-aware LRU with plausible exact policies, including per-layer quotas, popularity pins learned only from earlier requests, and reuse-aware retention for the three-pass layer loop. Mark any future-informed result as an oracle bound, not a deployable policy.
3. Evaluate budgets no larger than 3,300,000,000 B for all expert residency plus any staging/source-page allowance. Do not double-count or assume source pages are evicted.
4. For decode, compare predicted packed bytes against the measured decode-sized I/O screen and the remaining cycle deadline. Separate measured values from derived bounds and assumptions.
5. Recommend one isolated prototype and its exact output, memory, read-timing and fail-first tests, or state that no candidate is currently supported. Identify additional measurements needed to resolve uncertainty.

## Acceptance criteria

- A concise research report names each policy, its budget, training/test trace ranges, miss counts and packed-byte proxy; it states what the replay cannot prove.
- All calculations are reproducible from committed trace/ledger inputs and existing repository tools, without model/GPU access.
- Existing route-replay tests pass. No runtime or live-service files change.
- The report does not claim the 8 GB or speed gates pass.

## Open questions

None. The user already confirmed the model, device, exactness, speed and whole-stack memory constraints.
