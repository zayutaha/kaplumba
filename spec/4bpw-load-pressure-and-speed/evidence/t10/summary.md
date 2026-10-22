# T10 decode timeline and attribution

Date: 2026-10-22. Hardware: 24 GiB M4 Pro, ordinary desktop session left open.
Checkpoint: `Gxma-4-bit-split-repacked-verified-20261020`.

## Default-route observer check

The interactive chat command used temperature 0, seed 42, 32 generated-token
limit, and the prompt in `chat-input.txt`. Runs were interleaved A/B/A: default,
`KAPLUMBA_DECODE_TIMELINE=1`, default. Every invocation was preceded by
`scripts/gpuq status` and run through `scripts/gpuq try --`. All three completed
with 24 prompt tokens and 32 generated tokens. Their streamed output line is
identical byte-for-byte (`diff` on stdout line 2): `1, 2, ... 10, 1`.

| Run | TTFT | Decode | Load |
|---|---:|---:|---:|
| A1 | 503 ms | 14.05 tok/s | 1,922 ms |
| B, timeline enabled | 506 ms | 14.08 tok/s | 1,518 ms |
| A2 | 504 ms | 14.07 tok/s | 1,522 ms |

At this short duration, the observer produced no visible change beyond the
A/A spread. This is an observer check, not a speed result. T9's memory verdict
failed; all speed readings remain pressure-limited.

The opt-in report correctly identified `dt_route=pipelined` and
`dt_route_perturbed=false` with the default chat K4 tile enabled. It recorded
24 prefill tokens / 506.102 ms; 32 emitted tokens; 31 encoded and submitted
forwards; 163 command buffers; 58,559 dispatches; effective cap range 50–500;
172.430 ms host encode; 2,097.883 ms existing host waits; and 2,232.985 ms GPU
own time across 162 timestamped buffers. One buffer had no valid timing. The
aggregate GPU span was 2,271.678 ms, including 38.693 ms between buffers. Host
wait and GPU time overlap with pipelined work and must not be summed.

The 215-sample host window is preserved in `host-samples-window.tsv`. It spans
the timeline attempt and adjacent T10 runs rather than isolating one turn;
`swapouts` stayed at 191,490,072 and swap usage was approximately 3,318 MiB.
The sampled unused-memory percentage moved from 84% to 83% over the window.
This does not reverse T9's observed swap-out increase or satisfy its memory
acceptance criteria.

## Dispatch and kernel attribution

Separate diagnostic processes used `KAPLUMBA_TRACE_GEMV=1` and, in another
run, `KAPLUMBA_GPU_PROFILE=1 KAPLUMBA_GPU_PROFILE_DECODE=1
KAPLUMBA_DECODE_PROFILE=kernel KAPLUMBA_DECODE_PROFILE_WARMUP=0` with two
generated tokens. The actual dispatch trace contained
`linear_gemv_ishizuki_k<unknown>` and
`linear_gemv_ishizuki_k4_colmajor_w2_exact_bench`. The cumulative decode
attribution reported 104.272 ms GPU span/token and 73.038 ms stamped own time
per token across 60 layer invocations. Largest own-time groups were down-proj
14.580 ms, up-proj 14.181 ms, gate-proj 14.166 ms, output-proj 6.866 ms,
Q-proj 6.789 ms, and vocabulary head/GEMV 5.469 ms. The kernel profiler forces
synchronous profiling boundaries, so these shares locate work only; profiled
wall speed is invalid for comparison.

## Reproduction and test evidence

```sh
cargo fmt --all
cargo test -p kaplumba-engine decode_profile::tests --lib
cargo test -p kaplumba-kernels --lib encoder::tests::opt_in_gpu_summary_reads_completed_rolls_without_changing_the_route -- --exact
cargo test -p kaplumba-engine --test multi_turn_chat
cargo test -p kaplumba-engine --test probe_chat_ttft
cargo test -p kaplumba-engine --test perf_probe_host_ops reading_a_staged_token_requires_waiting_on_its_encoder_first
cargo build --release -p kaplumba-cli
```

All listed checks passed. The mutation checks were also run and restored:

- Removed the default chat tile exemption from the route classifier; its unit
  test failed at `assert!(!is_route_override_key("KAPLUMBA_K4_32X64_4SG"))`.
- Added `KAPLUMBA_DECODE_TIMELINE` to the pipeline selector; the integration
  test failed with “the diagnostic flag must not disable the default pipelined
  chat path”.

Build warnings were pre-existing unused/dead-code and Objective-C macro cfg
warnings. Identity hashes are in `checkpoint-identities.txt`; the release
binary SHA-256 was recorded during the run as
`1560e55d75c8f6ec1014ffc7903146539822429ea8e6671229e4b2180321515c`.

Raw A/B/A stdout/stderr and separate route/kernel diagnostic logs are in this
directory. OS samples and raw timing values are supporting diagnostics only;
`/usr/bin/time -l` resident/footprint values are not used as a physical-memory
acceptance metric.
