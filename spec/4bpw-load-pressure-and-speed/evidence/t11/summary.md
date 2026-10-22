# T11 — Chat prefill submission

## Decision

Changing the interactive prefill command-buffer cap did not produce a gain
larger than the A/A spread. The temporary production override was removed.
Interactive chat retains the established cap of 50; one-shot generation,
decode submission, and scratch allocation are unchanged. The opt-in timeline
now reports actual prefill token, buffer, dispatch, and cap counts.

The candidate did not change arithmetic: a forced full-checkpoint comparison
of materialized logits for cap 50, cap 100, and cap 50 again passed bit for bit.
That test exercises the same internal cap setter, while the production chat
entry point always leaves the encoder at its existing default. No quality-loss
candidate was retained.

## Measurements

Runs used the verified Gxma 4-bit checkpoint, ordinary desktop workload,
temperature 0, seed 42, and `KAPLUMBA_DECODE_TIMELINE=1`. Each run used a fresh
process. All short-run streamed outputs matched. For a 24-token prefill, cap
50 A/B/A took 509.685/503.610/500.391 ms (rounded TTFT 510/504/501 ms), with
44/23/44 command buffers and 2,149 dispatches each. Cap 25/200/500 runs took
505.601/502.094/504.280 ms; all used the same dispatch total. The cap-50 A/A
spread was 9.294 ms, greater than the cap-100 difference from A1, so the
apparent improvement does not qualify.

At 7,214 prompt tokens, cap 50 A/B/A prefill took 114,639.941/114,529.215/
114,519.534 ms, with 345/177/345 buffers and 17,136 dispatches. First-turn
TTFT was 114,650/114,540/114,531 ms. At the following 19-token turn, timings
were 587.920/584.447/587.470 ms. The first-turn A/A spread was 120.407 ms;
the 110.726 ms candidate-vs-A1 difference is within that spread. The second
turn difference is too small to distinguish from measurement noise. All
reported speed observations remain pressure-limited because T9 found swap
activity and failed the memory-fit acceptance criteria.

Raw stdout/stderr, exact input fixtures, host samples, and failed mutation logs
are stored beside this file. The full-logit comparison command was:

```text
KAPLUMBA_TEST_MODEL="$HOME/.kaplumba/models/Gxma-4-bit-split-repacked-verified-20261020" scripts/gpuq try -- cargo test -p kaplumba-engine --lib model::chat_prefill_dispatch_cap_tests::chat_prefill_dispatch_caps_preserve_every_logit_bit -- --exact --ignored --nocapture --test-threads=1
```

It passed: 1 test, 0 failed, after loading with all 16,059,351,040 eligible hot
bytes locked. GPUQ status immediately before that load reported 0.9 GiB
top-unused and 3,238 MiB swap; the run was allowed by the user's force-load
instruction. It is an exactness result, not a memory pass.

## Verification

`cargo fmt --all --check`, `cargo test -p kaplumba-engine --lib
chat_prefill_dispatch_cap_tests`, the focused and full `multi_turn_chat`
integration tests, and `cargo test -p kaplumba-engine --test probe_chat_ttft`
passed. The targeted cap test is ignored in normal suites because it loads the
full checkpoint; it was run explicitly as described above.

Removing `encoder.set_max_dispatches(cap)` caused the current production-path
cap test to fail at its setter-reachability assertion. Replacing the chat
prefill call with the one-shot forward path caused compilation to fail with
`E0308` due to the distinct return contract. Both mutations were restored.
The original cap-bound mutation also failed its range assertion. Logs are
`current-cap-mutation-failure.log`, `current-route-mutation-failure.log`, and
`cap-bound-mutation-failure.log`.
