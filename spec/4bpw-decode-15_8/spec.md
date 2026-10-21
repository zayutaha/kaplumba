# Specification: 4 bpw decode at 15.8 tok/s

Status: **implementation authorized; F0–F4 feasibility complete; 15.8 tok/s
and full-model acceptance remain unproven**.
The user authorized implementation and directed continued work until the
ordinary decode target reaches 15.8 tok/s. Begin with the tested F2 transform
reuse mechanism, then continue with measured, bit-exact candidates until the
whole-model acceptance gate passes. Do not treat microbenchmarks as that gate.

## Goal

Reach a median of at least **15.8 tok/s** for ordinary, single-user, one-token
autoregressive decode of the verified Gxma 4 bpw checkpoint on this 24 GiB,
20-GPU-core M4 Pro, using the established 31-prompt-token / 200-generated-token
greedy CLI benchmark. Preserve the source checkpoint's output bits and current
memory safeguards. Diagnose actual GPU memory bandwidth separately from useful
weight throughput; **250 decimal GB/s is a diagnostic milestone**, not a
substitute for the token-rate requirement or a promise that the target is feasible.

This replaces the 15.7 tok/s speed target in
[the parent spec](../4bpw-coherence-memory-pressure/spec.md), R13/T15. Its memory,
coherence, sampler, 3 bpw protection, and 16k characterization requirements remain
in force. This spec does not close those requirements merely by measuring speed.

## User steering — restore the exact K4 route by default

The CLI reproduced13.397 tok/s with
`KAPLUMBA_K4_COLMAJOR_W2_EXACT=1`; the existing fallback measured about12.6
tok/s. The exact route remains opt-in in the current binary, which explains the
reported CLI rate. Per the user's instruction, select the bit-exact K4
column-major W2 kernel by default and provide an explicit fallback switch for
diagnosis. This default-route change does not relax memory admission or claim
that the15.8 tok/s acceptance gate passed. Fused-QKV and transform-reuse
experiments remain opt-in.

## Confirmed scope and restrictions

- The speed gate applies to the fixed short CLI benchmark; 16k is characterized
  for regressions, without a new 15.8 tok/s requirement there.
- Ordinary decode only: no speculative/multi-token verification, draft model,
  request batching, reduced vocabulary, skipped layers, or altered termination.
- No requantization, changed EXL3 values, KV quantization, lower precision,
  approximate arithmetic, or relaxed equality tolerances. Bit equality includes
  raw FP32 projection/logit boundaries and FP16 materialization where applicable.
- Preserve each SIMD accumulator's K visitation, product/addition grouping,
  reduction order, MCG half addition, and every intermediate FP16 rounding point.
  Mathematical equivalence is insufficient if compiled output bits differ.
- No global compiler-math-mode change to make a candidate match a newly changed
  baseline. No K3 kernel may consume K4 payloads by weakening a dispatch guard.
- Select the exact-order K4 column-major W2 route by default for eligible
  tensors. `KAPLUMBA_NO_K4_COLMAJOR_W2_EXACT=1` selects the old fallback for
  comparison. QKV fusion and transform reuse stay opt-in.
- No second model in memory. Use `scripts/gpuq status` and `scripts/gpuq try --`;
  the engine remains the sole model-lock owner, and exit 75 means GPU busy.
- No relaxation of admission, pinning, reset, zero-swap, or headroom gates.
  Force-loaded evidence remains explicitly diagnostic.
- No retained pool, context-dependent scratch growth, O(L²) attention, extra
  expanded-weight copy, or new on-disk weight format. Reuse existing bounded
  scratch; record any fixed allocation change before accepting it.
- No Python in new project code; Rust and raw Metal remain the engine stack.
  Read reference checkouts without modifying or importing AGPL code.
- No unrelated server/frontend edits or staging of existing dirty files.

## Evidence and feasibility budget

The existing three-pair checkpoint reports **13.363 tok/s**, range
13.363–13.372, with the exact-order K4 route enabled; its fallback arm reports
12.613, range 12.613–12.652. These are historical measurements to reproduce,
not fresh acceptance results. See
[the recorded evidence](../4bpw-coherence-memory-pressure/evidence/t15-exact4-speed.json).

Metadata for the installed checkpoint identifies **410 K4 layer trellises plus
one K8 row-major head**, totaling **16,052,649,984 B = 16.052650 GB =
14.950195 GiB** per complete weight pass. This excludes embedding, vision,
signs/norms, activations, KV, alignment, and page-lock padding. The separately
reported 16,059,351,040 locked bytes are not the streaming numerator.

| Quantity | Derived value |
|---|---:|
| Existing candidate step, 1000 / 13.363 | 74.8335 ms |
| Required step, 1000 / 15.8 | 63.2911 ms |
| Required saving | 11.5424 ms / step |
| Required rate increase | 18.2369% |
| Useful weight throughput at 13.363 | 214.5116 GB/s |
| Useful weight throughput at 15.8 | 253.6319 GB/s |
| One weight pass at 250 GB/s | 64.2106 ms |
| Weight-only rate at 250 GB/s | 15.5738 steps/s |
| One weight pass at Apple's 273 GB/s peak | 58.8009 ms |
| Budget left at that peak | 4.4902 ms |

These are a **one-pass traffic model**, not measurements of DRAM transactions.
If each trellis byte comes from DRAM once, sustained 250 GB/s cannot deliver
15.8 steps/s even with zero other work. At 1/2/3/4 ms of additional serial
non-weight time, the corresponding required weight rates are approximately
257.70/261.91/266.25/270.74 GB/s. Overlap, cache hits, extra reads, and KV traffic
must be measured before turning this model into a hardware bound.

No currently qualified candidate demonstrates the required 11.54 ms saving.
The plan therefore starts with a feasibility gate and retains the hard target
when a candidate or the entire approach fails.

## Feasibility results and continued research

F0 has tested the first proposals; see [results](research/results.md).
The native-32 rewrite passes CPU/GPU state equivalence but changes compiled
projection bits. The fused finalizer passes random and real-weight fixtures yet
fails three adversarial half-boundary shapes. Both are rejected as written.
Exact launch grouping matches tested outputs, but its measured effect is not
separable from A/A variability and reverses in a later screen. No speed win or
15.8 tok/s route has been established.

Continued tests rejected exact partial partitioning (F1) for added cost. F2
found a concrete existing waste: all60 ordinary K4 layers prepare distinct
transform rows and then recompute170 QKV and120 MLP transforms per step.
Binding their correct existing offsets preserves every tested raw/final stage
bit on real sliding/full projections and MLP tensors with synthetic inputs.
Two long rotating sliding-QKV screens improve the complete local chain by
3.21% and2.58%, with16/16 paired wins each; MLP/full-QK effects are smaller.
Wrong offsets and missing transform/finalizer writes fail deliberately.

**Prioritize validated reuse in an isolated implementation screen.** Utility
geometry alone is not a repeated benefit. F3 collected actual K4 native
instruction/limiter evidence; F4's four word-sharing variants preserve tested
bits but are neutral or slower. Keep rejected arithmetic/partition/load changes
out of integration. No extra scratch is needed for reuse; actual engine
lifetime, logits, sampling, memory and end-to-end speed still require proof.
These local results do not establish a path that closes the11.54ms target gap.

## Requirements

### R1 — Freeze a reproducible ordinary-decode benchmark

Use exactly this prompt, temperature zero, 200 generated tokens, effective
context limit 16,384, and the verified repacked checkpoint:

> Write a detailed explanation of why the sky is blue. Continue until the explanation is complete.

Assert 31 prompt tokens and 200 generated tokens without EOS truncation. Count
actual completed one-row forwards; the first generated token comes from prefill.
Keep CLI decode timing semantics fixed and report the completed-forward count
and duration. Archive the build/tree identity, executable and checkpoint digests,
OS/SDK, flags, actual route frequencies, raw logs, tokens, and memory telemetry.

### R2 — Separate throughput, attribution, and physical bandwidth

Report independently: unprofiled CLI tok/s; useful trellis bytes per completed
step divided by decode duration; native DRAM read/write counters with units and
sampling scope; and a standalone cold streaming control if used. State whether
each diagnostic is observed, below milestone, or unavailable. A cache bandwidth,
load-count ratio, standalone sweep, or replay counter cannot establish whole-model
DRAM bandwidth. Do not infer removable time by summing profiler rows.

### R3 — Establish the bottleneck and a measured target budget

Reproduce source, current production fallback, and current exact-order candidate
under comparable conditions. Capture K4 Gate/Up, Down, Q/K/V/O and K8 head routes
with actual shapes. Separate integer/complex instruction pressure, memory stalls,
occupancy/register pressure, reduction/barrier work, and submission overhead.
Attribute the 11.54 ms gap using calibrated unprofiled measurements. If available
bandwidth or exact arithmetic rules out a proposed plan, record the failed gate;
do not replace it with an unmeasured prediction or lower the target.

### R4 — Qualify K4-specific integer extraction

Investigate the fixed K4 ring's native 32-bit state extraction before more generic
unrolling or shuffle changes. Keep both packed loads, packed layout, floating-point
expressions, K order, reduction, and compile options unchanged initially. Prove
state extraction independently, compare actual compiled raw/final outputs, and
measure cold rotating buffers and real-model decode. Source-level removal of
`ulong` alone is not a speed result.
F0 has completed the initial numeric investigation and rejected its rewrite.
Do not implement it unless a revised mechanism preserves the existing compiled
FP contract. F4 also rejects the tested exact word-sharing alternatives on speed.

### R5 — Qualify exact K4 orchestration

After F0–F4, prioritize binding each already prepared Q/K/V/Gate/Up row at its
validated offset and skipping repeated transforms. Require proof that the row
was prepared for that exact projection and remains alive; preserve ordinary
finalizers, GELU and normalizations. Use no new scratch or arithmetic changes.
Measure reuse independently from utility geometry or other candidates.

Launch grouping and a new K4 finalizer remain conditional research after the
failed initial experiments. Any later finalizer must reproduce FP16 Gate, FP16
Up, FP16 activation and down-input transform boundaries exactly. Require complete
input-sign/scale vector equality before sharing one row across projections;
otherwise use their distinct rows. K3-only guards remain intact; unsupported
rate/codebook/layout/offset/shape/preparation cases use their established fallback.

F10 screened one exact K4 QKV dispatch with bit-identical isolated outputs and
a positive but noisy paired timing signal. F11 will test an opt-in product
prototype with the existing per-projection transform rows and fallback. No
model-level gain is established; the feature remains disabled by default until
the exactness, coherence, memory, and repeated timing gates pass.

F12a reuses the existing exact three-output finalizer after fused QKV GEMV to
remove two additional dispatches per eligible layer. This remains opt-in and
requires bitwise raw/final verification and a route mutation before model
measurement.

### R6 — Preserve the actual numerical and behavioral contract

Require independent CPU state/MCG checks, actual production-PSO raw FP32 and
finalized FP16 identity, real checkpoint activations, teacher-forced per-layer
and raw/softcapped logit identity, and all 200 source/repack generated token IDs.
Run the parent corpus, fixed-seed shipped sampler, reset, and 16k regressions
before promotion. Preserve ties, NaN/Inf rejection, stopping rules, and sampler
RNG consumption. No near-tie waiver or tolerance may excuse a changed bit here.

### R7 — Prove tests reach the candidate

Before claiming coverage, corrupt the candidate's actual state decode or output
store and observe a diagnostic test failure. Also sabotage production routing
and an FP16 rounding boundary in fusion tests. Restore each mutation and rerun
the affected test. A helper-only comparison, route-name assertion, or environment
setting that bypasses the candidate does not qualify.

### R8 — Use repeated, valid end-to-end evidence

Use at least three interleaved pairs for screening and at least ten for final
source/candidate and current-best/candidate comparisons; shared multi-arm rounds
may satisfy both. Include an A/A control, median, min/max, MAD, paired latency
deltas, and a documented uncertainty estimate. Preserve every raw run and
excluded-run reason. Reject memory/pinning/swap violations, profiler-enabled
acceptance runs, contaminated environments, and concurrent GPU work.

### R9 — Integrate without memory or performance regressions

Stage new paths behind explicit candidate controls. Promote a qualified path
only after R6–R8 pass with normal admission, complete required pinning, zero
system swap growth and process swap-outs, and the parent's pressure/headroom
limits. Demonstrate no measured regression beyond A/A noise in 3 bpw, TTFT,
prefill, short/16k decode, load, reset, or fixed scratch use. Preserve a verified
fallback and do not silently shrink context to reach the speed gate.

The user explicitly directed the exact-order K4 GEMV default restoration while
normal-memory performance qualification remains open. This changes only the
eligible kernel selection; it does not force model loading, relax admission, or
promote experimental QKV fusion/transform reuse.

### R10 — Keep the reproduced exact K4 route as the CLI default

For aligned K4/MCG/column-major projections, select the exact-order W2 kernel
without an enabling environment variable. Preserve an explicit fallback switch
for controlled A/B. The route must retain raw and finalized bit identity on the
existing GPU fixtures and the fixed 31/200 CLI stream. Unsupported descriptors,
K3/K8 routes, memory admission and experimental QKV/transform-reuse flags keep
their existing behavior.

## Acceptance criteria

1. R1's benchmark, route/byte census, build identity, timing definition, and
   complete per-run evidence are independently reproducible.
2. R2/R3 report measured limiters and an honest bandwidth account, including
   whether the 250 GB/s diagnostic milestone was reached and at what scope.
3. Every promoted candidate satisfies exact R6 comparisons and has the restored
   mutation-failure evidence required by R7.
4. The normally admitted repacked candidate reaches a **median >=15.8 tok/s**
   over R8's final runs, with exact source token identity and valid memory data.
   A forced or isolated-kernel result cannot satisfy this criterion.
5. R9's default route, rollback, memory, and regression evidence pass; parent
   tasks retain their real open/completed states.
6. If the target is not reached, record what was measured and which mechanism
   remains unproven. The spec and parent performance task remain incomplete.
7. R10 is proven by default/fallback route identity, focused raw/final bitwise
   checks and matching fixed-prompt token IDs. This restores the approximately
   13.36 tok/s candidate route, not the15.8 tok/s target.

## Open questions

None about scope. The user confirmed the short-prompt ordinary-decode,
bit-identical scope with bandwidth measured separately, authorized feasibility
testing, and then authorized implementation through the 15.8 tok/s target.
Performance feasibility and candidate benefit remain engineering hypotheses to
test, not established guarantees.
