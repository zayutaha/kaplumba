# Inkling cold-prefill profiling

## Goal

Identify which production Splash GPU kernels consume the most time on exact cold 8K and 16K Inkling prompt token streams, so the next prefill optimization can target measured cost instead of guessing.

## Non-goals and restrictions

- This is measurement only; do not change engine, UI, kernel, model, or prompt behavior.
- Keep the exact served weights, BF16 KV, sampler, 8 GiB expert cache, 17 GiB memory limit, and one request at a time.
- Do not add memory, quantize weights/KV, or alter model quality.
- Do not load a second model or benchmark beside another model process.
- Treat profiler timings as attribution only; profiling overhead makes them unsuitable as ordinary throughput acceptance numbers.

## Requirements

1. Record the model hash, loaded layout hash, baseline and profile build IDs, served settings, Metal-library hashes, and OS footprint before/after profiling.
2. Capture per-dispatch GPU timings for the exact 8,189- and 16,379-token streams produced by the baseline prompt generator. Use Splash’s `decode-profile` production-executor harness with BF16 KV, one lane, and one measured decode cycle. The harness may verify several draft tokens in that cycle; this is separate from the prefill being attributed. Keep ordinary served-request measurements separate from attributed timings.
3. Record per-kernel GPU timings; separately preserve normal served-request prompt progress, TTFT, token counts, and errors from the baseline harness.
4. Keep the existing Studio gateway available at port 18821 and restore the original backend after profiling.
5. Do not claim the 1,000 tok/s target is met from profiled requests; report normal baseline measurements separately.

## Acceptance criteria

- Both profile utility invocations finish successfully and emit a prefill table for the exact token counts. Their sampled decode cycles are diagnostic only.
- Logs from Splash’s built-in `decode-profile` harness include per-dispatch GPU timings for both exact prompt streams and identify the largest timed kernels.
- Original backend build ID is restored and the Studio gateway returns HTTP 200.
- Evidence includes commands, raw outputs, exact environment, and footprint snapshots.

## Open questions

None.
