# Specification: hardware evidence for faster exact 4 bpw decode

Status: implementation authorized on 2026-10-21; complete-model diagnosis and
performance/quality acceptance remain open.
Confirmed 2026-10-21: documentation only, using existing evidence; at least a
5% measured decode gain is worthwhile; 15.8 tok/s remains the final target.

## Goal

Determine whether better knowledge of Metal submission, compiled EXL3 unpacking,
GPU resource scheduling, and memory access can produce a worthwhile improvement
to the current default Gxma 4 bpw decoder on the 24 GiB, 20-core M4 Pro. Require
a reproducible, bitwise identical, whole-model improvement of at least 5% before
recommending product integration. Keep 15.8 tok/s as the overall speed target.
Produce a measured implementation recommendation or an explicit insufficient-
evidence/rejection decision, with the remaining time budget and next experiment.

## Authorization and relationship to existing work

The user subsequently explicitly requested implementation and completion.
Rust/Metal prototypes, focused tests and qualified product changes are now
authorized. The original 5% worth gate, bitwise exactness and final 15.8 tok/s
target remain. Forced loading is explicitly authorized for diagnostic runs;
record pinning/admission overrides and exclude them from normal-memory acceptance.
Local causal probes may run before a complete normal-decode timeline when that
timeline is unavailable; such probes cannot independently justify integration.

This is the hardware-feasibility workstream for
[4bpw-decode-15_8](../4bpw-decode-15_8/spec.md). It preserves that spec's exactness,
memory, and final acceptance requirements. It does not supersede its pending
T11/T12/T14 qualification or claim to complete its 15.8 tok/s target.

The reference implementation is the default exact K4 route from `62e336cf`, with
ledger `c021b0f0`. Re-freeze the actual repository and release binary at execution
time. The ordinary default has QKV fusion and transform reuse disabled; keep
those experiments out of the primary comparison unless separately qualified.

## Restrictions

- Rust/Metal source changes are authorized. Each mechanism must pass exactness,
  mutation sensitivity and performance checks before retention or default use.
- Ordinary single-user, one-token autoregressive decode. No speculation,
  batching, reduced vocabulary, skipped computation, early stopping tricks,
  changed token counting, or substitution of the faster 3 bpw checkpoint.
- Preserve weights, KV precision, compiler math contract, MCG half addition,
  per-accumulator K order, FP32 grouping/reduction, and FP16 rounding boundaries.
  No tolerances, approximate math, requantization, or baseline math-mode change.
- Preserve admission, pinning, GPU locking, context capacity, reset, and swap
  safeguards. Forced loading can produce diagnostic evidence only.
- No extra expanded-weight/model copy, new checkpoint format, growing scratch,
  retained pool, or O(L²) attention. Any additional fixed scratch must be declared
  in bytes before testing and fit the existing admitted budget.
- Use Rust and raw Metal for future project code; no new Python or Swift harness.
  Existing historical Swift sources may be read or rebuilt unchanged outside the
  repository solely to reproduce existing evidence.
- Inspect Apple tooling first. Driver/firmware replacement, private command
  submission, ISA patching, OS/security changes, new runtime dependencies, or
  broad reverse-engineering work are outside this spec. External hardware work
  can inform a hypothesis only after its M4 applicability is established.
- Product changes keep a fallback and add no always-on tracing, synchronization,
  allocations, or pipeline compilation in timed decode.

## Evidence available now

The F3 captures use the exact K4 PSO with synthetic packed/input data, on Gate,
Down, and narrow KV shapes. Their records support a new diagnosis, not a speed
promise for the current complete decoder.

| Existing observation | What it supports | What it does not establish |
|---|---|---|
| Instruction limiter 77.42–89.01% | Examine instruction issue and stalls | A 77–89% ALU utilization claim |
| Integer/complex limiter 66.92–78.89% | Examine unpacking and integer dependencies | The removable time or gain of rewriting MCG |
| Occupancy 34.25–39.76%; zero reported spills | Examine resource lifetime and occupancy management | 60% freely available performance or absence of cache stalls |
| Native read counters 136.58–177.85 GiB/s | Compare captured projections in identical conditions | Whole-model DRAM bandwidth or a physical ceiling |
| Gate instruction utilization 25.60%, integer/complex utilization 57.11% | Separate limiter from utilization | A diagnosis from either percentage alone |

Sources: [F3 notes](../4bpw-decode-15_8/implementation_notes.md),
[Gate raw counters](../4bpw-decode-15_8/evidence/f3-counters-gate.log),
[Down raw counters](../4bpw-decode-15_8/evidence/f3-counters-down.log), and
[KV raw counters](../4bpw-decode-15_8/evidence/f3-counters-kv.log).

Historical 13.363 tok/s is a reference, not the new baseline. The preliminary
13.663 reading predates the dispatch-priority correction and has no accepted
exact-route trace. The user's later interactive confirmation establishes that
the application works, not a fixed-benchmark gain or bitwise model qualification.

At the historical rate, a step is 74.8335 ms. A 5% throughput gain means at least
14.0312 tok/s and a 3.5635 ms saving; 15.8 means 63.2911 ms and an 11.5424 ms
saving. Recompute from the fresh baseline rather than enforcing 14.0312 as a
fixed gate. Existing useful-weight traffic is 16,052,649,984 B per token under
the one-pass model. At 250 decimal GB/s it takes 64.2106 ms before other work;
cache/overlap/extra traffic must be measured before interpreting that model.

## Requirements

1. **R1 — Freeze a valid comparison.** Record checkpoint identity, source/binary
   hashes, OS/toolchain, context limit, complete relevant environment, actual
   dispatched PSOs, and baseline defaults. Use the exact 31-token prompt and
   200 generated tokens, greedy sampling, and the existing CLI decode metric.
   A 200-token result normally contains 199 timed decode steps; verify actual
   completed forwards. Route logs print distinct names, not invocation counts.
2. **R2 — Validate the instruments.** Establish nonempty native exports with
   timestamps, PSO/shape/binding identity, units, and capture scope. Mark missing
   counters/disassembly unavailable. Quantify recording perturbation. Profiled
   rates must never replace unprofiled generation rates.
3. **R3 — Explain a complete decode step.** Correlate CPU encoding/submission,
   GPU execution, waits, sampling, and memory events over steady-state decode.
   Attribute critical-path time to K4 FFN/QKV, the K8 head, attention/utilities,
   and gaps, without double-counting overlapping work. Report residual time.
4. **R4 — Identify an actionable mechanism.** For expensive regions, connect
   source operations with available compiled statistics, source-level execution
   costs, register/resource counters, cache/memory behavior, and dependencies.
   A high limiter or low occupancy alone is insufficient. Native assembly is
   optional; its absence must not be hidden or treated as a successful result.
5. **R5 — Prove the time budget before prototyping.** For each proposed change,
   state measured affected time, a causal mechanism, achievable local saving
   evidence, integration costs, correctness risks, and a conservative whole-step
   forecast. Even eliminating the entire affected region must permit the 5%
   target. Do not sum overlapping savings or use an unrelated copy benchmark.
6. **R6 — Preserve exactness and prove reachability.** Before timing a future
   candidate, compare raw FP32 and materialized FP16 boundaries against the
   unchanged default on real shapes/weights and adversarial fixtures. Require
   full generated IDs and every decode step's sampler-input/logit bits, with
   greedy and same-seed sampled runs. Deliberately corrupt the actual candidate
   path and route selection; require a clear failing comparison, then restore.
7. **R7 — Establish worthwhile performance.** Compare the strongest qualified
   candidate or explicitly measured combination against the current default in
   at least ten valid interleaved pairs in each of two independent sessions,
   with A/A controls. Each session must show at least 5% median paired throughput
   gain and a candidate/default median-rate ratio of at least 1.05. Report a 95%
   paired confidence interval; its lower gain bound must exceed zero and the
   median gain must exceed the A/A 95th-percentile absolute apparent gain.
   Invalid or noisy evidence leaves the decision open.
8. **R8 — Protect other metrics and memory.** Require normal admission, complete
   requested pinning, no swap growth during valid comparisons, and compatible
   footprint evidence from OS reporting plus allocation/locking records. Report
   load time, TTFT, prefill, reset, 16k behavior, and a 3 bpw control. No measured
   regression beyond its A/A noise qualifies without user waiver.
9. **R9 — Make a falsifiable decision.** Publish one of: insufficient evidence,
   rejected mechanism, worthwhile candidate (R1–R8 pass), or final-target pass
   (R1–R8 plus at least 15.8 tok/s and parent final acceptance). An honest negative
   finding completes this research decision without closing the parent target.
10. **R10 — Keep evidence reproducible.** Archive raw results, exact commands,
    exclusions with reasons, medians/ranges/MAD/confidence intervals, mutation
    failures, units, and source provenance. Observe `gpuq`, one-model discipline,
    separate worktree targets, and cleanup. Record unsupported metrics explicitly.

## Acceptance criteria

For this drafting request: all four documents exist, scope is confirmed, every
requirement maps to ordered future tasks, the worth threshold is quantified,
existing failures shape the plan, and any runtime work has explicit raw evidence.

For the future research: R1–R5 and R10 have reproducible evidence; R9 records a
decision. A recommendation to integrate requires R6–R8 as well. Evidence from
forced loading, one projection, historical timings, empty traces, or changed
floating-point outputs cannot pass the integration gate. A worthwhile gain below
15.8 is useful progress; the parent target remains open.

Current verdict: **existing evidence justifies a bounded diagnostic investigation;
no new hardware-driven optimization is yet proven worth product integration.**
Drafting cannot guarantee an unmeasured speedup.

The user authorized continued implementation experiments on 2026-10-21. T5c is
an isolated probe of aligned 32-bit activation-word loads in the exact K4 loop,
motivated by the high instruction limiter seen in fresh native counters. It
preserves the agreed bit-for-bit/no-quality-loss constraint and does not alter
the production kernel unless a later, separately qualified integration step
passes the >=5% whole-step gate. A source-level load reduction is not evidence of
a compiled instruction reduction or a speed gain.

## Verification verdict — 2026-10-21

The authorized existing-tool checks are complete. The unchanged archived probe
was rebuilt and captured the current exact K4 shader on synthetic Gate and Down
projections, without loading a model or modifying source. Successful text/JSON
exports reproduce the historical instruction/resource lead:

| Fresh diagnostic | Gate | Down |
|---|---:|---:|
| Instruction limiter / utilization |88.75% / 26.30%|85.04% / 26.36%|
| Integer/complex limiter / utilization |76.86% / 58.66%|77.82% / 59.55%|
| Occupancy |39.75%|33.91%|
| Compiler temporary registers / reported spills |48 / 0 bytes|48 / 0 bytes|
| Native GPU read counter |167.38 GiB/s|174.35 GiB/s|

Evidence: [Gate](evidence/gate-counters.log), [Down](evidence/down-counters.log),
[tool identities](evidence/tool-identities.log), and
[verification notes](implementation_notes.md).

These numbers demonstrate usable diagnostics. They establish neither a
specific removable cost nor a candidate speedup. No new arithmetic/scheduling
variant was created or benchmarked. Missing disassembler output is recorded,
not replaced with guessed instruction behavior.

The minimum saving at the historical baseline is 3.5635 ms/token. Prior transform
reuse's forced full-model arm medians imply only about 0.36%, with unresolved
noise and rejected normal admission. The promising historical 6.45% local QKV
gain would require that exact affected region to cover at least 78.59% of the
ordinary non-overlapping decode time to yield 5% overall. That fraction is
unmeasured; using it as an achieved gain would be invalid. This is a conditional
Amdahl calculation, not a measured ceiling for QKV or a new candidate.

Reported top-unused availability was 0.4–2.1 GiB during verification, below the
project's 14 GiB warning threshold; global swap was 1654 MiB. No full-model run
or admission attempt was made under those conditions. A fresh normal-admission
baseline, complete ordinary-decode timeline, and candidate/default comparison
remain unavailable. No old forced speed is accepted as their replacement.

**Implementation decision: insufficient evidence; do not recommend integration.**
The profiling route is feasible, and the next useful check is a nonempty complete
decode timeline under adequate memory conditions, followed by an evidence-backed
time budget. The >=5% gate and 15.8 tok/s target remain unsatisfied. Product
source, weights, and defaults are unchanged by this investigation.

## Open questions

None about agreed scope or threshold. Runtime unknowns—fresh baseline, actual
critical-path fractions, available compiler visibility, and achievable savings—
are investigation outputs with explicit tasks, not assumed facts.
