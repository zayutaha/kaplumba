# T3c resident-error probe: incomplete baseline

The user requested a commit of work in progress after the trace-off half of
T3c3. The trace-on half and cross-run token-ID parity have **not** run. Do not
interpret this directory as a validated resident-error result, a speedup, or
completion of T3c3.

Splash `6e33d67` was built in `/private/tmp/splash-read-ahead-42-build`; binary
and library SHA-256 hashes are in `build-sha256.txt`. `screen.rb` ran one
process, force-load and live memory guard enabled, pinned IQ3_S model, INT8 KV,
FP32 recurrent state, one-lane expert staging and `--verify-rows all`. It sent
two different greedy prompts, each requesting 128 outputs. `off/tokens.jsonl`
has a complete footer, zero dropped records, contiguous token offsets, and 128
emitted IDs for each request. No probe was enabled in this run.

System swap used was 1,070.12 MiB before launch, 1,744.50 MiB after startup,
and 2,052.75 MiB after both requests. The swap increase disqualifies this as a
throughput or memory acceptance result. The single short screen recorded
5.11 tok/s for the first request; the screen's second `decode_tokens_per_second`
is cumulative, not a separate second-request rate. The fixed `all` verify mode
also differs from the normal adaptive profile. No improvement is demonstrated.

## Trace-on attempts

Full-model tracing failed during decode warmup with Metal's 512-command-buffer
event limit, first with two trace callbacks per block and again after coalescing
to one. Attempts with the coalesced, selected-block probe for blocks
`0,12,24,36,47` and then only block `0` failed with the same event-limit error
before readiness. Both sampled runs have valid zero-event trace footers and no
token IDs, so no local contribution or parity result exists. See
`on-sampled-5/` and `on-sampled-1/`; T3c3 remains incomplete.
The earlier coalesced full-trace failure is preserved in `on-merged/`; its
partial route trace is gzip-compressed to keep the evidence manageable.
