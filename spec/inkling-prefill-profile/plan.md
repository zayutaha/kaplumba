# Plan

## Architecture and data flow

The Studio server does not expose Splash per-kernel timings. The earlier attempt to set `KAPLUMBA_GPU_PROFILE=1` was invalid: that switch belongs to the separate Rust engine, not Splash. The served requests completed as normal baselines but produced no kernel attribution. `xctrace` and Apple's Metal compiler are unavailable in the active Command Line Tools environment.

Use Splash's own `dev/benchmarks/decode_profile.mm` harness. Generate the exact 8,189- and 16,379-token prompt streams with the same baseline generator and the live gateway's `/apply-template` tokenizer, write token IDs to temporary files, and run `make benchmark-decode-profile` with the already verified Metal libraries, BF16 KV, one lane, and one output token. The profiler runs one model process at a time. Treat its per-dispatch GPU measurements as diagnostics only, then restore the original serving backend and verify Studio.

```text
baseline prompt generator -> /apply-template -> exact token ID files
                                                    |
                                  Splash decode-profile / Metal dispatch timing
                                                    |
original serving backend restored -> Studio HTTP smoke check
```

## Touchpoints

- `spec/inkling-performance-100tps/bench/prefill_baseline.mjs`: canonical prompt generation and sampler settings.
- Splash `dev/benchmarks/decode_profile.mm` and `dev/native.mk`: production-executor dispatch attribution and `benchmark-decode-profile` target.
- `spec/inkling-prefill-profile/evidence/`: token-id input files, raw profiles, commands, request records, status, and footprint.

## Sequence

1. Record the live build, model/layout hashes, settings, and exact footprint.
2. Generate exact token IDs from the baseline prompt generator using the existing Studio `/apply-template` endpoint; verify counts 8,189 and 16,379.
3. Stop the serving process, build the profile utility with the verified installed Metal libraries, and run the 8K and 16K prompts sequentially with `--kv-format bf16 --widths 1 --cycles 1 --answer-tokens 1 --attribute on`.
4. Record per-dispatch timings and list the dominant pipelines, while noting that standalone profiler overhead differs from live HTTP throughput.
5. Stop the profiler, restore the original backend and settings, and verify Studio HTTP 200 and original build ID.

## Risks and fallback

- Profiling splits fused dispatches and changes the timings; do not use these values as ordinary throughput acceptance numbers.
- If the harness cannot build without changing Metal libraries or cannot load the exact model, stop and record the limitation without interpreting timings.
- If the profiler emits no dispatch events, preserve the run and do not claim attribution.
- If profile startup fails, restore the original backend immediately.

## Requirement mapping

| Requirement | Task |
|---|---|
| 1 identity/settings/footprint | T1 |
| 2 exact 8K/16K token streams | T1 |
| 3 dispatch attribution | T1 |
| 4 restore gateway/backend | T1 |
| 5 no profiler throughput claim | T1 |
