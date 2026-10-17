# T93 focused feasibility validation — 2026-10-17

Outcome: **the revised diagnostic route works on this M4 Pro**. It does not
validate a target-closing kernel change. No model/checkpoint was loaded and no
end-to-end decode benchmark was repeated. Production source was unchanged.

## Checks and failures

- `cargo test --offline -p kaplumba-engine --test mcg_throughput --no-run --message-format=json`
  built the existing test executable. `hashes.txt` pins executable/shader.
- `xcrun metal --version`: exit 1, Metal Toolchain component missing.
  `metal-objdump` was unavailable. No component/system repair attempted.
- `xcrun xctrace list templates` and `list instruments`: Metal System Trace
  and Metal GPU Counters exist. A 15-second first trace killed the launched
  test before results (trace target termination SIGKILL; xctrace exit 54).
  It is not evidence of kernel correctness or a successful bottleneck capture.
- Direct existing `source_derived_projections_match_production_raw_bits`:
  pass, 5.36 s. The seven raw comparisons exercise shipped Gate/Up and SK2
  production/boundary shapes. With `KAPLUMBA_MCG_SABOTAGE=1`, the generated
  comparison kernel's multiplier changes from `0xCBAC1FED` to `0xCBAC1FEC`;
  the production raw-FP32 comparison fails at Gate/Up K=5376/N=21504/index=0
  (exit 101, 4.39 s). Remove the environment mutation: clean pass in
  `restored-probe.txt`. This checks the comparator; it is not a claim that
  every production arithmetic branch has newly been sabotaged.
- One existing T86 control workload under Instruments completed in 12.64 s;
  trace ends normally after 13.307 s, target exit 0. The requested Performance
  Limiters/Shader Timeline configuration appears in metadata, but exported
  limiter profiles and shader samples have **zero rows**. Counter-info has
  only `RT Unit Active`; that does not diagnose this compute workload.
  `instruments-*.xml` preserves these small exports. Do not use its instrumented
  timestamp rates as new baseline/acceptance evidence.

## Working capture/replay route

macOS 27 supplies `/usr/bin/gpucapture` and `/usr/bin/gpudebug`. Read their local
man pages; they are independent of the missing command-line Metal compiler.
[Apple programmatic-capture documentation](https://developer.apple.com/documentation/xcode/capturing-a-metal-workload-programmatically)
documents `MTL_CAPTURE_ENABLED=1`. No project source changes were needed.

Commands used (substitute the built executable and target PID on a rerun):

```sh
scripts/gpuq status
MTL_CAPTURE_ENABLED=1 MTLCAPTURE_WAIT_FOR_SIGNAL=1 scripts/gpuq try -- \
  target/debug/deps/mcg_throughput-fc5cef4f92af39d1 \
  --exact source_derived_projections_match_production_raw_bits \
  --nocapture --test-threads=1
# In a separate shell/tool call, after the process registers:
gpucapture boundaries --pid 84521
gpucapture start --pid 84521 --boundary 1 --count 1 \
  --output /tmp/kaplumba-t93-projection.gputrace
# After the probe exits and releases its engine GPU lock:
scripts/gpuq status
scripts/gpuq try -- gpudebug -t /tmp/kaplumba-t93-projection.gputrace \
  --timeout 300 -c status \
  -c 'profile run --gpu-state default --exec serial --embed'
# Use the returned session ID, not a fixed pre-existing session:
gpudebug -s 9 -c 'go /performance/shaders' -c 'info comp0'
gpudebug -s 9 -c 'go /performance/timeline/counters/integer_and_complex' \
  -c 'info integer_and_complex_limiter' \
  -c 'fetch integer_and_complex_limiter --out /tmp/integer-complex.json'
gpudebug --terminate 9
```

`gpucapture list` transiently returned no capturable processes, while explicit
`boundaries --pid` found the paused device. The explicit PID route succeeded.
The capture contains **one actual shipped PSO dispatch**, not the generated
comparison kernel: `mcg_throughput.rs:296–301` encodes `actual` first.
Pipeline is `linear_gemv_ishizuki_k3_fused2_2col`, K=5376/N=21504,
1008 groups × 256 threads, production default `CompileOptions::new()`.
It uses synthetic packed/activation data, not a checkpoint's tensor contents.
Capture produced 5 resources and 83 MiB downloaded GPU data; the profiled
bundle is 195 MiB after embedding diagnostics. Probe exits normally; replay
profile collection took 8.0 s. Session 9 was terminated; no active sessions
remain. Temporary artifacts are `/tmp/kaplumba-t93-projection.gputrace` and
`/tmp/kaplumba-t93-counters.trace` (63 MiB); neither is committed. The exported
text/counter JSON is committed and does not depend on those paths surviving.

## Observed diagnostics, limited to this captured dispatch

| Metric | Reported value |
|---|---:|
| Profiled encoder span | 603.12 µs |
| Compiler instructions / ALU | 502 / 452 |
| Compiler INT16 / INT32 | 35 / 96 |
| Compiler FP16 / FP32 | 48 / 63 |
| Compiler temp / uniform registers | 52 / 32 |
| Compiler spilled bytes | 0 |
| Instruction-throughput limiter / utilization | 87.78% / 28.64% |
| Integer and Complex limiter / utilization | 85.16% / 65.30% |
| Integer and Conditional limiter / utilization | 62.50% / 48.04% |
| F32 limiter / utilization | 20.38% / 14.51% |
| F16 limiter / utilization | 16.43% / 14.32% |
| Compute shader launch limiter | 82.41% |
| Total occupancy / occupancy-manager target | 31.35% / 35.02% |
| GPU read bandwidth | 134.62 GiB/s (tool's units) |
| MMU limiter / utilization | 12.37% / 12.19% |
| Last-level-cache limiter / utilization | 12.95% / 12.76% |
| L1 buffer / register residency | 87.10% / 8.65% |

These are profiler-reported compiler statistics and captured timeline averages,
not dynamic instructions/code, GPU cycles, or model-wide constants. Compiler
spilled bytes zero does not prove absence of dynamic cache/resource stalls.
Do not sum limiter percentages; execution units overlap and limiter includes
stall effects. A one-dispatch replay with default performance state and
synthetic weights is not the streaming/model acceptance workload. In
particular 603.12 µs is not a new production per-layer timing.

**Supported inference:** Integer and Complex pressure warrants inspection
before another bitfield spelling change. The broad historical "92% integer
issue" claim cannot replace these separate counters. Occupancy is managed
below maximum, but these data do not establish a legal way to increase useful
throughput. High buffer residency alone is not proof of pathological cache
thrashing. The missing compiler component is no longer a blocker to obtaining
useful diagnostics. T94 must identify actual removable work and test its
contribution; T95 has no supported candidate yet. **No evidence currently
ensures 18 tok/s or establishes that a new product rewrite is worth building.**
