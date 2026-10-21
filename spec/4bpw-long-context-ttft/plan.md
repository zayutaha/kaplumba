# Technical plan: 4 bpw long-context decode stability and TTFT

## Architecture and data flow

The benchmark separates two paths. A cold prompt pays full prefill and reports
TTFT/prefill throughput. A warm-history chat turn reuses resident KV and reports
the cost of rendering and prefilling only the new delta. Decode begins after the
first selected token; its rate is measured over a fixed generated-token window
so first-token work and EOS variation do not distort tok/s.

For each context, capture host timings, model metrics, OS physical-footprint and
swap data, selected KV capacity and growth transitions. First establish whether
the observed decline appears in the memory counters or in an unprofiled
kernel/host path. Use GPU profiling only to attribute a confirmed issue; do not
use profiler-instrumented rates as acceptance measurements.

## File and module touchpoints

| Path | Current behavior | Intended work |
|---|---|---|
| `crates/engine/src/chat.rs` | Retains prior turn KV and records TTFT, but timing starts around turn processing and does not establish a 300 ms bound | Audit TTFT boundary and first visible output; add precise phase telemetry only if a measurable gap requires it |
| `crates/cli/src/chat.rs` | Displays per-turn TTFT and decode rate | Make benchmark/output telemetry expose first-visible timing consistently |
| `crates/engine/src/model.rs` | Runs prefill and pipelined one-token decode; owns layer/KV routing | Attribute prefill/decode and inspect cache preparation/growth only after a measured defect |
| `crates/engine/src/gpu_cache.rs` | FP16 shared KV buffers grow geometrically and preserve sliding/full cache semantics | Measure capacity, transition overlap, and long-context KV traffic; change only if evidence shows avoidable work or allocation |
| `crates/engine/src/admission.rs` | Prices cache steady-state and transition peak | Keep estimates aligned with any measured cache behavior; reject unsafe runs rather than hiding paging |
| `crates/kernels/src/attention.rs` and Metal sources | Selects split decode attention and prefill kernels by shape | Change only the measured bottleneck; preserve exact arithmetic/output |
| `crates/engine/tests/` | Existing focused and model-backed probes | Add regression probes that exercise the production dispatch and can fail when sabotaged |
| `spec/4bpw-coherence-memory-pressure/` | Owns 4 bpw correctness, memory and 15.8 short-rate acceptance | Cross-link results; do not weaken parent gates |

## Interfaces and formats

No checkpoint, KV, or external API format changes are planned. The benchmark
evidence records binary/checkpoint identity and phase timing. New telemetry must
be diagnostic and must not add synchronization or allocation to the hot decode
loop unless its measured cost is below the noise floor.

## Sequencing

1. Freeze benchmark definitions and inspect current TTFT, cache, and attention
   paths; repair existing source probes that do not match current code.
2. Establish TTFT phase accounting and a repeatable no-model test for timing and
   streaming order. This work may proceed before full-model admission is safe.
3. Diagnose 16k/32k decode and capture an unprofiled baseline only when
   `gpuq status` shows enough available memory; run the model solely through
   `scripts/gpuq try --`.
4. If the machine cannot meet admission or headroom, continue static/unit/probe
   work and wait for a safe benchmark window; do not force-load for acceptance.
5. Implement one measured candidate at a time, with exactness and fail-first
   tests, update task/notes, then commit.
6. Interleave baseline/candidate measurements and close the 300 ms, flat-rate,
   15.8 short-rate, output-equivalence, and no-swap gates.

## Risks and fallbacks

- 32k may not pass normal admission on a 24 GiB host with the current pinned
  4 bpw working set. If so, the safe-context limitation is evidence; do not
  change the acceptance route to force-load.
- KV reads and prefill arithmetic necessarily grow with context. A strict flat
  decode rate may be infeasible at current bandwidth; quantify the lower bound
  and continue testing candidates without weakening the user target.
- The verified checkpoint's minimum weight+KV traffic gives an optimistic
  13.95 tok/s ceiling at 32k. With the 15.8 short gate, R3's ≤2% drop requires
  15.484 tok/s. This is a measured-by-census roofline contradiction, not a
  kernel hypothesis; user must choose a revised threshold before joint
  acceptance can be claimed.
- OS swap is global and process counters can miss Metal paging. Capture several
  independent signals and mark attribution limits.
- 300 ms TTFT may be limited by prefill itself, not host overhead. The target is
  for warm model and resident history; include cold-prompt measurements as
  separate results.

## Requirement-to-task mapping

| Requirement | Tasks |
|---|---|
| R1 baseline | T1, T4 |
| R2 TTFT | T2, T5 |
| R3 flat long-context decode | T1, T1c, T1d, T3, T4, T6 |
| R4 short 15.8 rate | T1c, T4, T6 |
| R5 exactness | T3, T6 |
| R6 paging | T1, T4, T6 |
| R7 root-cause attribution | T1–T3 |
