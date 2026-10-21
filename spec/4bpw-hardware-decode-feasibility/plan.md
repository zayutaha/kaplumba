# Plan: measure the hardware mechanism before recommending integration

## Architecture and data flow

```text
CLI prompt/tokenizer -> prefill -> GPU token -> decode loop -> output metrics
                                      |
                         model layers / attention / K8 head
                                      |
                    Rust encoders -> Metal PSOs / command buffers
                                      |
                 Metal compiler + driver/firmware -> GPU cores/cache/DRAM
```

Investigate the public Metal boundary and observed execution. Neither replacing
the driver nor controlling undocumented firmware is a prerequisite. The required
output is a removable cost in the application's critical path, with evidence.

## 1. Freeze the actual baseline

- Record Git revision, dirty paths, release SHA-256, checkpoint identity,
  tokenizer, compiler options, OS/Xcode versions, context capacity, and complete
  relevant environment. An unrelated dirty worktree cannot silently become the
  baseline for a later rebuild; use an isolated target if building is needed.
- Verify the default exact K4 branch in the actual encoder, not just the route
  naming helper. Existing `KAPLUMBA_TRACE_GEMV` reports each distinct PSO once;
  it cannot certify invocation counts, shapes, offsets, or all 410 matrices.
- Keep `KAPLUMBA_K4_FUSED_QKV_EXPERIMENT` and `KAPLUMBA_K4_TRANSFORM_REUSE` unset
  for primary default runs. A comparison enabling either must be its own arm.
- Run admission and inspect lock status before loading anything. Do not make a
  model load merely to demonstrate already-known memory pressure. If conditions
  cannot support a valid run, record unavailable evidence and continue analysis.
- Obtain fresh fixed-prompt unprofiled measurements. Historical 13.363 and
  preliminary 13.663 are not substituted for current route-qualified results.

Future fixed benchmark, after an environment audit and a successful admission:

```sh
scripts/gpuq status
scripts/gpuq try -- env -u KAPLUMBA_FORCE_LOAD \
  -u KAPLUMBA_NO_K4_COLMAJOR_W2_EXACT -u KAPLUMBA_OWN_GEMV \
  -u KAPLUMBA_K4_FUSED_QKV_EXPERIMENT -u KAPLUMBA_K4_TRANSFORM_REUSE \
  -u KAPLUMBA_GPU_PROFILE -u KAPLUMBA_GPU_PROFILE_DECODE \
  -u KAPLUMBA_PROFILE_PHASES \
  ./target/release/kaplumba \
  --model "$HOME/.kaplumba/models/Gxma-4-bit-split-repacked-verified-20261020" \
  --prompt 'Write a detailed explanation of why the sky is blue. Continue until the explanation is complete.' \
  --max-new-tokens 200 --temperature 0 --metrics
```

Audit remaining switches as well; this example does not claim to sanitize every
possible env flag. Preserve the default 16,384-token capacity in both arms.
Route tracing is a separate diagnostic run; all timed runs have tracing off.

## 2. Establish trustworthy observation

Start with existing `gpucapture`/`gpudebug` and Instruments tooling, existing
archived sources, and existing executables. Rebuilding an existing archived
probe unchanged outside the repository is permitted verification; it creates
no new source. Record source and executable hashes. New probes are deferred.

Prefer a system trace for complete decode because it need not duplicate every
weight resource. First confirm exports have actual compute events/counters.
Prior Instruments captures advertised the requested tracks but exported zero
rows. A trace directory's existence is insufficient.

Use bounded projection captures for source costs, shader execution history,
compiler statistics, and native counters. The F3 probe captures the exact K4
PSO, with at most about 184 MiB of historical trace data, not a whole model.
Do not capture a full model's resources without first accounting for capture
RAM/disk cost; duplicating approximately 16 GB of weights would invalidate the
memory experiment. GPU replay is serialized under the existing lock wrapper.

Important current-source caveat: `model.rs:5545–5558` shows that decode profiling
can force synchronization and disable deferred sparse embedding behavior.
`GpuProfile` also stamps command buffers. Therefore profiled gaps and sums cannot
be subtracted from ordinary decode to predict a gain. Use them to rank regions,
then test causes under normal execution and quantify observer perturbation.

Full native assembly is optional. Earlier `xcrun metal --version` reported a
missing component and `metal-objdump` was unavailable; that is historical status.
Recheck availability without installing anything. Compiler counts, source cost
annotations, and resource counters can still support a testable mechanism.

## 3. Diagnose the complete step

Build a time ledger with GPU-active intervals, CPU submission, dependency waits,
sampling/readback, K4 FFN/QKV, K8 head, attention, utility kernels, and residual.
Count overlaps once. Identify warm-up/first-step separately from steady state.

For the expensive regions, export limiter AND utilization counters, occupancy
and occupancy-manager target, register counts/spills/residency, supported cache/
MMU/memory counters, and source-level execution costs. Capture actual shape,
PSO, packed/transformed offsets, thread geometry, and math options. Treat static
compiler counts separately from executed instruction measurements.

Decision tree:

| Observation reproduced in relevant work | Candidate to investigate | Required disproof/control |
|---|---|---|
| Long integer/dependency cost in dominant K4 code | Address/unpack scheduling or shorter live ranges preserving FP expressions | Compiled behavior differs beneficially; raw bits still match |
| Resource pressure coincides with occupancy throttling | Reduce live temporaries or tune a legal geometry | Higher occupancy actually lowers whole-chain time |
| GPU waits on CPU submission with runnable work | Existing command grouping/synchronization options | Gap exists without the intrusive profiler; dependencies remain correct |
| Significant memory waits / unexpected traffic | Eliminate redundant traffic or alter legal access scheduling | Counter scope/units identified; gain survives streaming weights |
| K8 head dominates a meaningful interval | Optimize that existing format and route separately | Full vocabulary, logits, output and dispatch guards unchanged |

These are conditional designs. No table row is currently an accepted candidate.
Do not spend effort forcing a named bottleneck when the timeline contradicts it.

## 4. Quantify whether a mechanism can matter

Let B be measured baseline tok/s, T = 1000/B ms, and C be a measured candidate
step. Worth requires C <= T/1.05, or saving >= T/21. Target requires
C <= 1000/15.8. At historical B=13.363, these are 3.5635 ms and 11.5424 ms.

For a non-overlapping affected fraction f improved locally by factor s, estimate
new time as T*((1-f)+f/s), plus measured integration costs. Example: a region
covering half of decode needs about 10.53% local speed improvement to yield 5%
overall. A region taking less than T/21 cannot qualify alone even if eliminated.
Use a dependency-aware critical-path model where work overlaps.

Every proposal gets an evidence card: affected source/PSO, causal observation,
measured fraction, local comparison, memory cost, numerical invariants, forecast
range, failure condition, and cost of the next check. Missing local evidence
means permission to test a hypothesis later, not permission to integrate it.

### Current evidence cards and gate outcome

| Hypothesis | Evidence now | Missing discriminator | Decision |
|---|---|---|---|
| Shorter unpacking/live ranges reduce K4 stalls | Fresh limiter/utilization mismatch,48 temporary registers, original unroll4 source | Source/compiled execution cost plus a legal bitwise-identical faster variant | Investigate; no implementation value estimate |
| Fewer submissions remove decode bubbles | Existing intrusive profiler can change synchronization itself | Ordinary complete-step timeline with runnable work and true gaps | Defer; no removable milliseconds established |
| Better cache/access scheduling raises useful bandwidth | Fresh bounded read counters with native units | Full-model streaming traffic and measured stalls on critical path | Defer; no250 GB/s or whole-model gain claim |
| Existing QKV grouping supplies >=5% | Prior6.45% local gain; forced model comparisons unqualified | Region must cover>=78.59% of relevant non-overlapping time at that local factor, or demonstrate a stronger measured mechanism | Does not pass integration gate |
| Existing transform reuse alone supplies >=5% | Historical forced arm medians13.361/13.409 | Independent valid gain exceeding5% and A/A | Existing evidence insufficient and far below threshold |

The live-range hypothesis must preserve all original FP expressions and their
order; later load scheduling could also worsen memory-latency hiding. No new
variant is specified as a guaranteed optimization. There is no measured local
improvement to insert into the budget for this hypothesis yet.

## 5. Reuse the negative evidence

| Prior experiment | Recorded outcome | Re-entry requirement |
|---|---|---|
| Native-32 extraction / finalizer rewrite | Compiled raw/rounding mismatches | Different mechanism and adversarial raw/half-boundary proof |
| Partial-sum partitioning | Added cost; no gain above A/A | New scheduling reason supported by current critical path |
| Neighbor-word SIMD exchange | Neutral or slower | Measured changed compiler behavior, not another equivalent shuffle |
| Adjacent 64-bit loads | Roughly 2–3% slower | Proven new load/dependency mapping |
| Packed MCG arithmetic / MCG LUT | Slower; LUT real Gate about 5.15x baseline time | No repeat without a new memory/instruction mechanism |
| Private weight storage | Unresolved sub-1% effects; duplicate-memory problem | Existing admission budget and independent speed evidence |
| Transform reuse | Forced full-model median +0.36% in prior screen | New evidence showing a larger affected fraction; alone below 5% |
| Fused QKV/finalizers | Some local/forced improvements | Valid default comparison under normal admission, not old 7–8 tok/s arms |

Exact numbers/provenance are retained in the parent implementation notes. Do not
sum microbenchmark percentages or recycle a 3 bpw result as 4 bpw evidence.

## 6. Later candidate verification and integration gate

Implementation is now authorized. Use an isolated Rust/Metal experiment
or worktree with its own target, one candidate at a time. First prove actual
candidate reachability, deliberately corrupt its selected PSO/output and route,
observe a diagnosable failure, restore, and pass exact raw/final comparisons.
Exercise tile/ring wrap, tails, offsets/alignment, signed zero, half-rounding
boundaries, real Gate/Down/QKV/head shapes, and unsupported codebooks/rates.

Then verify all generated IDs and per-step logits against unchanged default,
plus preserved source/repack identity. Test greedy and same-seed sampling with
sampling behavior unchanged. Compare normal unprofiled rates in at least ten
paired runs per session for two independent sessions, with A/A controls in each.
Use whole run/pair units for a seeded paired bootstrap; do not pretend individual
tokens are independent samples. Publish each session and exclusions separately.

Require both median paired gain >=5% and arm-median ratio >=1.05 in each session,
95% paired lower gain bound >0, and median gain above the A/A 95th percentile
of absolute apparent gains. Report medians, ranges, MAD, and all raw runs.
Failure of a noise gate means unresolved, not a favorable selected subset.

Normal admission, full requested pinning, unchanged context capacity and no swap
growth are required for speed qualification. OS footprint, memory allocations,
locked pages, and global swap are separate measures; `peak_resident_pages_bytes`
alone is insufficient. Characterize load/TTFT/prefill/reset/16k and 3 bpw against
A/A; any measured regression requires resolution before recommendation.

Integrate only the qualified mechanism, with a fallback and no diagnostic cost
on the normal path.
At >=5% but <15.8, record progress and retain the parent target. At no qualifying
gain, write the failed hypotheses and next evidence needed rather than inventing
a replacement performance claim.

## Touchpoints and interfaces

| Path | Current behavior | Possible later change, contingent on evidence |
|---|---|---|
| `crates/kernels/src/linear_repacked.metal:5396` | Exact K4 W2 shader, original K/FP ordering | Isolated scheduling/resource variant preserving arithmetic |
| `crates/kernels/src/linear.rs:2705` | Actual raw GEMV encoder and route priority | Route identity/guard or qualified candidate selection |
| `crates/kernels/src/encoder.rs` | Deferred submission, dispatch tally, commit/wait | Only measured submission/dependency optimization |
| `crates/engine/src/model.rs:1026` | Intrusive per-command-buffer profiling | Existing diagnostics first; no new always-on instrumentation |
| `crates/engine/src/model.rs:5545` | Profiling can force sparse-decode synchronization | Control observer effects before interpreting gaps |
| `crates/engine/src/generate.rs:1314` | Counts generated IDs minus first token for decode | Preserve metric definition and actual-forward accounting |
| `scripts/gpuq`, `crates/engine/src/gpu_lock.rs` | Status/wrapper and engine-owned lock | Reuse unchanged |
| Current engine exactness/memory tests | Existing routes and scoped assertions | Later selected-path mutations/regressions only if needed |

No public API, model format, on-disk checkpoint, or KV layout change is planned.
Evidence files are spec-only text/JSON exports; large GPU trace bundles stay in
temporary storage and are deleted after the relevant records are exported.
Each run record includes run/session/pair ID, arm, executable/source hashes,
model, flags, context, counts, admission/pinning/swap, timings, units, trace
scope, and validation/exclusion reason. Omit secrets from environment records.

## Dependencies, risks, and fallbacks

Execute T0 -> T1 -> T2a -> T2b -> T3 -> T4. T4 can reject or defer a mechanism
early when required evidence is unavailable. With the user's implementation
authorization, T5a may screen a causal scheduling hypothesis while normal-model
conditions prevent T2b/T3; final integration still requires the full budget and
T6 gates. T6 follows exactness; T7 owns the final decision.

### T5a: shorten K4 tile live ranges

Add `crates/engine/tests/k4_load_schedule.rs`, a bounded opt-in Rust/Metal probe.
Extract the shipped exact K4 kernel and change only the order of independent
weight/activation declarations relative to consumption. Preserve each tile's
FP expression, accumulation sequence, SG8 geometry and reduction. Compile the
baseline and candidate with the same default options. Compare raw FP32 words
on tail/unroll boundaries, offset buffers, adversarial inputs and real projection
dimensions. Corrupt the selected candidate's decoded state and require a clear
bit mismatch before claiming sensitivity. Interleave GPU-timed A/B and A/A
dispatch sequences on rotating weight buffers; report every paired time.
Reject a candidate on any mismatch or a gain within A/A noise. A local gain
alone cannot pass T6 or establish whole-model benefit. Extra storage is bounded
to four copies of one projection (at most 231,211,008 packed bytes), plus inputs,
outputs and compiled pipelines; no full model is loaded by the probe.

Empty exports, unavailable compiler tools, perturbation, noisy clocks/cache
state, memory pressure, and changed FP compilation are explicit failure modes.
Use available supported counters or archived evidence with their stated scope;
do not install/repair tools, force a model load for acceptance, or lower quality
to bypass them. If a reliable full-model comparison is unavailable, publish
insufficient evidence and leave implementation unqualified.

### T5b: reduce unroll depth without changing accumulation

Extend the bounded T5a probe with one- and two-tile loop bodies. Keep SG8, each
lane's increasing K sequence, each tile's exact FP expression and the original
reduction. This tests whether fewer simultaneous temporaries improve useful
occupancy enough to outweigh loop overhead. Compare all prior exactness cases,
including unroll/tail boundaries, and corrupt the changed loop before any
coverage claim. Increase timed repetitions to128 (1024 for the narrow shape) to
reduce fixed command overhead. Local A/B must exceed A/A variation; full-model
gates remain mandatory. Reference review: oMLX `quantized.h:715–790` bounds
thread-local loads; `qwen35_verify_qmm.py:25–31,138–167` discusses geometry and
unrolled load/consume tradeoffs. No code is copied from those different formats.

### T5c: pack K4 activation reads into aligned words

The current exact K4 loop loads four adjacent `half` values from two aligned
pairs per lane. Test reading those pairs as two aligned `uint` words and
bitcasting each word back to `half2`, then convert the same four halves to
`float` at the same points. Keep weight decode, multiply/add expressions,
accumulation order, thread geometry, route, dispatch, and tail loop unchanged.
Generate only an isolated benchmark kernel from the shipped K4 source; do not
change the product kernel based on this experiment alone.

Prove alignment and indexing from `r0=(lane%4)*2` and the 32-byte-aligned probe
input offset. Exercise raw FP32 identity on ordinary and adversarial half inputs
at all existing shapes, including both full projection shapes. Corrupt one
candidate-only word load and require the real-shape comparison to fail, then
restore and pass. Measure paired/A/A command-buffer timings for rotating
projection buffers and all three real K4 shapes. Reject on any raw-bit mismatch,
no improvement beyond A/A spread, or no credible route from the local result to
the >=5% whole-step gate. The hypothesis is fewer load instructions; fewer
source-level loads alone do not prove fewer machine instructions.

### T2c: forced diagnostic trace and OS memory regions

The user authorized forced loading. Collect a bounded Metal System Trace with
all-process capture while a single `gpuq try` CLI run executes the fixed31/200
request with the explicit force/unpin flags needed for this host. Capture the
model PID, `/usr/bin/time -l` footprint and `vmmap -summary` during loading and
generation, plus before/after global swap. Export the trace TOC and actual GPU
event tables; zero rows cannot count as a timeline. This avoids resource capture
and does not duplicate model weights. Record instrumentation cost and exclude
these observations from normal-admission performance acceptance.

| Requirement | Tasks |
|---|---|
| R1 comparison identity | T1, T6 |
| R2 instrument validation | T1, T2a, T2b |
| R3 complete-step diagnosis | T2b, T3 |
| R4 causal mechanism | T3, T4 |
| R5 time budget | T4 |
| R6 exactness/reachability | T5, T6 |
| R7 >=5% worthwhile gain | T6, T7 |
| R8 other metrics/memory | T1, T6, T7 |
| R9 honest decision | T4, T7 |
| R10 provenance/reproduction | T0–T7 |
