# Inkling active 2k decode memory

## Goal

Reduce Inkling-2-Mini's engine footprint while actively decoding with a 2,048-token cached prefix from about 12.3 GiB to at most 11.3 GiB, without changing generated tokens, TTFT, or decode speed. Measure and report both the engine and the full Studio service.

## Non-goals / restrictions

- No KV or weight quantization, context reduction, smaller expert store, or cache offload changes.
- Keep the model's current weights, 65,536-token context, 8 GiB expert memory, and quality.
- Do not introduce a startup or decode slowdown beyond the measured run-to-run spread.
- Keep the existing Studio server protocol and current deployed model package compatible.
- Only one model process may run at once. The user approved a brief Studio backend stop for A/B verification and deployment if all gates pass.
- Do not change web search behavior in this task.

## Requirements

1. R1: Release Inkling prefill-only arena and target-step scratch after a completed prompt is no longer using them; preserve any rotary-frequency data required during decode.
2. R2: Restore full scratch before the next full prefill. Use a compact one-chunk layout for a cached prompt suffix of at most 128 tokens, when safe for the active lanes.
3. R3: Keep the current native protocol version and Studio server package compatible.
4. R4: Measure active decode after a 2,048-token cache hit, generating 512 tokens. Record engine and deduplicated service `phys_footprint`, prompt/decode timings, and output.
5. R5: Generated tokens and output must match the baseline exactly. Matched TTFT and decode speed must not regress beyond run-to-run spread.
6. R6: Deploy to the active Studio package only if R1-R5 pass; otherwise restore the original binary and bring Studio back up.

## Acceptance criteria

- Engine active-decode footprint is at most 11.3 GiB (12,133,282,611 bytes), with the whole-service total separately reported.
- The cache-hit trial reports `cache_n=2048`; the measured decode emits 512 tokens.
- Five interleaved baseline/candidate pairs at the production verification setting show no TTFT/decode-speed regression beyond the measured spread. Matched baseline and candidate under repeatable verification (`--verify-rows all`, fixed seed) produce identical output.
- The current protocol-17 Studio backend and gateway both return ready after deployment.
- Scratch release/restore tests pass, including a deliberate sabotage that the test detects.

## Open questions

- None. The user clarified that the metric is during active decoding after the cache is resident, had no preference between engine-only and whole-service figures, so both will be reported, and approved stopping the backend briefly for validation and deployment if it passes.
