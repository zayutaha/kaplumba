# Inkling cold-prefill profiling

## Goal

Identify which Splash GPU kernels and host waits consume the most time when the existing Inkling model processes cold 8K and 16K prompts, so the next prefill optimization can target measured cost instead of guessing.

## Non-goals and restrictions

- This is measurement only; do not change engine, UI, kernel, model, or prompt behavior.
- Keep the exact served weights, BF16 KV, sampler, 8 GiB expert cache, 17 GiB memory limit, and one request at a time.
- Do not add memory, quantize weights/KV, or alter model quality.
- Do not load a second model or benchmark beside another model process.
- Treat profiler timings as attribution only; profiling overhead makes them unsuitable as ordinary throughput acceptance numbers.

## Requirements

1. Record the model hash, loaded layout hash, baseline and profile build IDs, served settings, Metal-library hashes, and OS footprint before/after profiling.
2. Capture one profiled cold prefill at each 8,192 and 16,384 target prompt tokens, matching the baseline prompt generator and sampler, with unique salts and one generated token.
3. Record per-kernel GPU timings and request-level prompt progress, TTFT, token counts, and errors.
4. Keep the existing Studio gateway available at port 18821 and restore the original backend after profiling.
5. Do not claim the 1,000 tok/s target is met from profiled requests; report normal baseline measurements separately.

## Acceptance criteria

- Both profile requests return HTTP 200 and complete with exactly one generated token.
- Logs include GPU profile phase/kernel attribution and identify the largest timed kernels.
- Original backend build ID is restored and the Studio gateway returns HTTP 200.
- Evidence includes commands, raw outputs, exact environment, and footprint snapshots.

## Open questions

None.
