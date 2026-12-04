# Inkling 13k active-decode footprint check

## Goal

Verify whether the active-decode scratch-release build still saves memory with an approximately 13k-token resident context, compare it with the original build under matched conditions, and explain the source of the reported 12.6 GiB process footprint.

## Non-goals / restrictions

- Do not change model quality, KV format, context length, model weights, expert-memory setting, or concurrency settings to make the result look better.
- Do not change product source or deploy a new binary as part of this diagnostic. Leave the already-deployed fixed build running after the comparison.
- Keep the Studio protocol and active model package unchanged.
- Run one model process at a time. The user explicitly authorized a brief backend stop for the comparison.
- Measure memory during active decode, not after the cache is offloaded or the engine is idle.
- Report both engine footprint and the surrounding service footprint; do not infer physical footprint from RSS alone.

## Requirements

1. R1: Run the original and fixed Splash binaries with the same model, 13k-token prompt, server settings, generation settings, and active cached context. Confirm the actual resident cache length from runtime telemetry.
2. R2: Interleave five original/fixed pairs. Record engine and service physical footprint during active decoding, TTFT, prompt-processing speed, and decode speed.
3. R3: With deterministic verification and a fixed seed, compare generated token IDs and output for exact parity at the same context length.
4. R4: Attribute the fixed build's active 12.6 GiB-class footprint using engine allocation/account counters and OS process-footprint measurements. Separate fixed model/runtime, KV actively holding context, KV allocated but reclaimable, scratch, and surrounding service processes where telemetry permits. Trace the reclaimable KV pages to their allocator/lifecycle and decide whether they are required during active decode; label any unaccounted remainder.
5. R5: Restore the fixed build and confirm API and Studio gateway readiness after the diagnostic. Do not leave the original build installed.

## Acceptance criteria

- Evidence contains five interleaved paired trials, verified context length, engine and service footprint, TTFT, prompt speed, and decode speed.
- Deterministic output/token parity is either exact or its divergence is captured with a diagnosable cause.
- A memory-accounting report explains the measured footprint as far as available instrumentation permits, distinguishes active KV bytes from allocated/reclaimable KV bytes, and traces their source in the engine; uncertainty is stated explicitly.
- The fixed binary is restored and Studio reports ready.

## Open questions

- If reclaimable KV pages are unnecessarily resident during active decode, what is the safest point to release them without slowing the next prefill? Resolve from allocator ownership and lifecycle before proposing a code change; never evict live or reusable prefix pages blindly.
- The user asked for an original-versus-fixed comparison at 13k active context, attribution of the 12.6 GiB resident footprint, and a deeper explanation of why the KV cache appears smaller than the total resident memory. The user authorized stopping the live backend briefly.
