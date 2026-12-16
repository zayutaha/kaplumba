# Reclaim spare KV pages after prefill

## Goal

During long decode, release empty KV pool extents when the engine releases prefill-only scratch, reducing active memory while retaining the prompt's cached KV pages. Add regression coverage at the production engine lifecycle boundary so spare extents do not silently remain resident again.

## Non-goals / restrictions

- Do not evict or alter KV pages that hold a cached prompt prefix.
- Keep one allocation runway for each page form using the existing `releaseEmptyExtents(true)` policy.
- Do not change KV format, quantize KV, alter model output, or add work to decode commands.
- Do not load a model as part of the unit regression.

## Requirements

1. When `Engine::releaseIdleWeights` successfully releases prefill scratch, it also releases empty KV extents with the existing keep-runway policy.
2. If prefill scratch is not released, or an engine command is pending, spare extents are not reclaimed through this hook.
3. Reclaiming empty extents preserves the cached prompt prefix and leaves one empty allocation runway per page form.
4. Add a regression that fails before the lifecycle fix and passes after it using synthetic cache pages and the test model.
5. Verify decode results remain unchanged and quantify any decode-speed change using the existing production A/B artifacts or an interleaved model run; do not claim zero change from inspection alone.
6. At a 16k-token prompt during active decode after scratch release, keep the engine's measured physical footprint at or below 11.9 GiB and live KV bytes at or below 0.65 GiB.

## Acceptance criteria

- The engine regression is demonstrated failing before the fix and passing after it.
- Tests verify only extra empty extents are reclaimed, cached prompt pages remain addressable, and one runway remains.
- Relevant engine tests pass.
- A 16k-token active-decode measurement after scratch release reports engine physical footprint ≤11.9 GiB and `kv.active_bytes` ≤0.65 GiB.
- The existing deterministic parity and speed measurements are compared against a post-fix run; output token IDs must match in exact-verification mode and any speed difference must be within measured run-to-run spread.

## Open questions

- The user set a 0.65 GiB live-KV ceiling at 16k. The measured BF16 layout needs about 0.8 GiB before decode advances and 0.903 GiB at the end of a 512-token active decode; only about 3 MiB was reclaimable then. Meeting 0.65 GiB appears to require changing KV representation or attention/context semantics, which conflicts with the standing no-KV-quantization and no-quality-loss restrictions. Should the work preserve those restrictions and report the measured BF16 floor, or should a new, explicitly approved scope investigate a different KV representation with a quality gate?
