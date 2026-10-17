# T97 — Current Gate/Up compiler and limiter profile

Date: 2026-10-17. One real shipped `linear_gemv_ishizuki_k3_fused2_2col` dispatch was captured from the existing `mcg_throughput` production-shape comparison test (K=5376, N=21504, 1,008 groups × 256 threads). The test used synthetic packed and activation data; no model was loaded. The capture contains one command buffer, one encoder, one dispatch. The raw capture is temporary at `/tmp/kaplumba-t97-r21-retry.gputrace`; counter JSON exports are retained beside this summary.

## Commands

```sh
MTL_CAPTURE_ENABLED=1 MTLCAPTURE_WAIT_FOR_SIGNAL=1 scripts/gpuq try -- \
  target/debug/deps/mcg_throughput-fc5cef4f92af39d1 \
  --exact source_derived_projections_match_production_raw_bits \
  --nocapture --test-threads=1
gpucapture boundaries
gpucapture start --boundary 1 --count 1 \
  --output /tmp/kaplumba-t97-r21-retry.gputrace
scripts/gpuq try -- gpudebug -t /tmp/kaplumba-t97-r21-retry.gputrace \
  --timeout 300 -c status \
  -c 'profile run --gpu-state default --exec serial --embed'
gpudebug -s 11 -c 'go /performance/shaders' -c 'info comp0' \
  -c 'go /performance/timeline/counters/integer_and_complex' \
  -c 'info integer_and_complex_limiter' \
  -c 'fetch integer_and_complex_limiter --out /tmp/t97-r21-integer-complex.json' \
  -c 'go /performance/timeline/counters/instruction_throughput' \
  -c 'info instruction_throughput_limiter' \
  -c 'fetch instruction_throughput_limiter --out /tmp/t97-r21-instruction.json'
gpudebug --terminate 11
```

The production-shape raw comparator passed all seven projections/shapes. An initial capture attempt disconnected before producing a trace; retrying with the documented device-ready wait and no explicit PID succeeded. An explicit `--pid` was incorrectly rejected by `gpucapture boundaries` on both attempts, while single-process target selection succeeded without it. No capture/debug sessions or test processes remain.

## Results

| Metric | T93 pre-R21 | T97 current source | Delta |
|---|---:|---:|---:|
| Compiler instructions | 502 | 505 | +3 (+0.6%) |
| ALU | 452 | 456 | +4 (+0.9%) |
| FP16 | 48 | 48 | unchanged |
| FP32 | 63 | 63 | unchanged |
| INT16 | 35 | 36 | +1 |
| INT32 | 96 | 97 | +1 |
| Temp registers | 52 | 53 | +1 |
| Uniform registers | 32 | 32 | unchanged |
| Spilled bytes | 0 | 0 | unchanged |
| Integer+Complex limiter | 85.16% | 85.31% | +0.15 pp |
| Integer+Complex utilization | 65.30% | 65.30% | unchanged |
| Instruction-throughput limiter | 87.78% | 88.84% | +1.06 pp |
| Instruction-throughput utilization | 28.64% | 28.65% | +0.01 pp |

The current compiler result does not show a reduction in FP16 work or instruction count; it is marginally higher on both total/ALU instructions and temp registers. Limiter/utilization values are effectively unchanged. These are one-dispatch replay/compiler diagnostics and cannot establish end-to-end speed or attribute the differences solely to R21: current source also contains subsequent vectorized loads, unrolling, and barrier changes since T93. This profile therefore does not support another source-only claim that R21 reduced the live Gate/Up instruction bottleneck. Do not infer that the 18 tok/s target is impossible.
