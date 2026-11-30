# Inkling joint speed and memory targets

## Goal

Run the current Inkling 2 Mini model through Studio on the existing 20-core M4 Pro at 1,000 or more cold prompt tokens/s and over 100 sampled output tokens/s, with active stack memory no greater than 8,000,000,000 bytes after excluding KV allocations. The same candidate build and service settings must meet all three targets without changing answer quality.

## Restrictions

- Preserve exact installed weights, BF16 KV and current user-facing reasoning and sampling settings. Speculative decoding must be distribution-exact for sampled output and greedy-identical.
- One model instance, one user, existing hardware and local storage only. No quantization changes, cloud, request batching, longer-lived prefill graph or context-dependent prefill scratch.
- Isolated research may revisit expert layout and fetch policy. Leave the live service settings and its 8 GiB expert setting unchanged. A brief idle engine stop/restart is allowed only for an explicitly user-approved, one-model trace capture; do not change the Studio gateway configuration, and restore and verify the original engine immediately afterward.
- Include memory consumed by native engine, API, Studio, any added helper, and attributable resident file cache. Exclude only KV, counted once. Idle release and lower process footprint alone do not meet the active cap.

## Requirements

1. Continue the benchmark contract in `spec/inkling-performance-100tps/spec.md` for cold prefill and sampled decode. Use 1K, 2K, 8K and 16K cold prompts with three repeats, and prose, code and an 8K follow-up with three seeds and 256 generated tokens each.
2. Record peak active non-KV memory for the stack on each workload, including attributable file-backed pages without double counting. Report uncertainty and require a defensible upper bound below or equal to the cap.
3. Establish exactness at relevant execution entry points. Deliberately break claimed gates, observe diagnostic failure, then restore and rerun.
4. The coordinator derives and tests candidate paths in isolation. Validate end to end with one model process and retain the existing Studio experience.

## Acceptance

All 12 cold-prefill samples reach at least 1,000 tok/s. All nine sampled decode runs exceed 100 tok/s. Each workload meets the active non-KV stack cap and the same build passes the output and Studio checks. Archive build/model IDs, raw timing and memory data, commands and matched interleaved comparisons. Report baselines and rejected candidates separately from verified results.

## Open questions

None about scope. Candidate feasibility and measurement design are research outputs.
