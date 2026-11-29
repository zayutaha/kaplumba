# Inkling exact-weight expert offload sweep

## Goal

Find whether reducing Inkling's 8 GiB expert cache can lower measured physical memory while preserving exact model/KV values and maintaining the best possible sampled decode and prefill speeds. Confirm which CPU-memory and SSD-backed expert paths this installed Splash build actually supports, then test only supported reversible settings on the existing M4 Pro service and restore the original 8 GiB configuration.

## Non-goals / restrictions

- No model conversion, weight/KV quantization, changed sampling distribution, answer-quality tradeoff, new hardware, cloud, external storage, or llama.cpp.
- Do not increase the current 17 GiB process limit or 8 GiB expert-cache cap.
- Keep the exact active model and executable hashes from `spec/inkling-performance-100tps/evidence/baseline-summary.md`.
- Only one model process may run. Do not let Luna workers start a model, contact ports 9321/18821, or benchmark.
- Do not edit the launcher or persistent service settings. Any cap change must be a temporary direct restart with an exact restoration command recorded first.
- A candidate must never exceed the 8 GiB baseline's matching physical footprint; compare the same prompts/settings and report cold and warm cache separately.
- Current end-to-end targets remain 100 sampled decode tok/s in every required sample and 1,000 prefill tok/s in every required sample. A memory-only improvement below those targets is a tradeoff result, not acceptance.

## Requirements

1. Audit the installed Splash command/source and runtime counters to identify supported expert-memory, CPU-page-cache, and SSD-streaming controls. Distinguish model weight streaming from the separate chat-state disk cache.
2. Record a safe stop/restart/restore sequence for the running service. The original 8 GiB launch arguments must be restorable without changing `~/.kaplumba/bin/splash-studio` or persistent config.
3. If lower expert-cache settings are supported, screen progressively lower caps (starting at 7 GiB, then 6 GiB) while retaining the exact model binary, model hash, bf16 KV, context, sampler, concurrency, and disk-cache setting. Stop the sweep when a cap has a clear speed regression; smaller caches only increase file-backed expert misses and cannot qualify for the no-regression target after that result.
4. For each screened cap, capture startup physical footprint, resident expert slots, representative sampled decode and cold-prefill speed, and cache-reuse metadata. Use matched short prompts/seeds from the 100 tok/s benchmark; one model process at a time. Restore 8 GiB after each candidate. Run the full sample matrix only for a cap that passes the screen. If the runtime does not expose per-run expert hit rates, record that limitation rather than inferring a rate.
5. Reject candidates that change model/KV identity, increase matched memory footprint, break the Studio request path, or regress below the 8 GiB baseline beyond measured noise. Report the lowest tested cap and its speed/memory tradeoff even if no candidate meets full acceptance.
6. Keep any future code change separate and write its own focused spec first. This task is primarily a runtime configuration experiment, not permission to alter engine math.

## Acceptance criteria

- The installed build's CPU vs SSD expert behavior and relevant controls are documented from source/help/runtime counters, with unsupported modes explicitly identified.
- At least one supported lower-cache cap is measured against the 8 GiB baseline with exact model/KV/build identities and matched memory/performance evidence, or the audit proves no reversible supported control exists.
- The original 8 GiB service is restored, Splash and Studio are healthy, and the model hash/KV identity remains unchanged.
- No claim of success unless the current decode/prefill targets are met; report medians, spread, cache hits, current/peak footprint, and any failed cap attempts.

## Open questions

None. User previously authorized both CPU-memory and SSD-backed offload experiments, exact weights/KV, minimum memory, and restoring the existing Studio path.

## Whole-service follow-up

Target at most 8,000,000,000 bytes summed OS footprint at fresh ready state with loaded weights and zero active chat KV, including native engine, API and Studio gateway. Preserve vision, model weights, exact KV and sampler behavior. Require paired baseline parity on first visible reply latency, prompt processing, and sampled throughput before accepting; report active and peak footprint as well. A delayed allocation that makes the first real request slower fails acceptance.

## T6 production-kernel mapped-weight gate

Test mapped-file-backed, exact repacked expert planes as inputs to the production MoE compute path. Compare against anonymous Metal buffers using identical bytes, routes, kernels, and outputs. First prove exact nonzero output and warm timing parity in an isolated fixture; then measure each backing separately, including cold reads and process plus host physical memory. This fixture is a go/no-go gate only; it does not qualify as whole-service acceptance. Do not change service launch settings or ship a runtime path based only on a synthetic blit.

## T7 whole-service mapped-image trial

If the isolated T6 result warrants it, make an opt-in Splash build that uses an immutable file-backed mapping for prepared GGUF weight images, preserving exact repacked bytes and BF16 KV. Run it only as a temporary direct service candidate. Measure summed ready-state process footprint with model loaded and zero active KV, host pressure/swap, first-request latency, repeated sampled decode and prefill, and Studio streaming. Accept only if whole-service footprint reaches 8,000,000,000 bytes or less and speed/output parity pass; otherwise restore the existing service and report the gap. No launcher or persistent service changes.
