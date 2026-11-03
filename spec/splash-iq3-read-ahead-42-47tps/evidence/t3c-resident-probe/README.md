# T3c resident-error probe: measured, sampled result

## Result

Two different greedy prompts were run with the diagnostic off and on. Each
off/on pair produced identical 128-token ID sequences. Diagnostic-on runs sampled
blocks `0,12,24,36,47`; their GPU summary traces contain 470 valid records total,
with no dropped or truncated records. Results apply only to those five blocks
and two prompts; they do not estimate all 48 layers or establish a speedup.

Across the 470 samples, missing-route norm divided by full MoE norm had p50
10.9%, p90 49.9%, and p99 78.7%. No full norms were zero and no ratios were
invalid. Block 47 was fully resident in all 94 samples and had zero missing
contribution. Blocks 0, 12, 24, and 36 had nonzero missing contributions whose
medians ranged from 10.3% to 28.2%. This variation argues against assuming a
cache-only approximation is negligible; any candidate still needs exact target
verification.

The screens forced `--verify-rows all` for diagnostic parity. Off/on rates were
5.18/5.11 tok/s on prompt 1 and 5.96/6.04 tok/s on prompt 2; the five-block
summary runs measured 5.01 and 6.01 tok/s. These single-run differences are
diagnostic overhead checks, not throughput evidence. Use the separate `auto`
profile screens for performance comparisons.

## Reproduction and files

Build and model identities are recorded in `current-build.txt`. Each run
directory contains the request, server log, status before/after, swap readings,
response, and token trace. Diagnostic-on directories also contain
`resident.jsonl`. `screen.rb` accepts `PROMPT1` so the held-out prompt can be
replayed identically with tracing off and on.

Successful paired screens:

- `off-awake-queue-fix/` ↔ `on-awake-queue-fix/`: prompt 1, block 0.
- `off-heldout-awake/` ↔ `on-heldout-awake/`: prompt 2, block 0.
- `on-prompt1-five-blocks/` and `on-heldout-five-blocks/`: five-block local
  contribution summaries; token IDs also match their corresponding off runs.

## Queue-limit finding

Earlier trace-on attempts failed during warmup because the backend preflight
counted 601 buffers for a host-only chain against a queue depth of 512. Splash
`c50d7cf` permits long host-only chains, whose host runner guarantees progress,
while retaining the cap when a graph contains external signals or waits. A
focused test covers 300 ordered awake steps, deferred chains, and rejection of a
blocked mixed graph. Restoring the old cap makes the 300-step test fail at 513
required versus 512 allowed. The original failed attempts remain in
`on-sampled-1/`, `on-sampled-5/`, and `on-merged/` as historical evidence.

The earlier trace-off-only partial screen and idle-mode diagnostic runs are also
preserved. Idle mode measured only about 4.4 tok/s and is not the normal path.
