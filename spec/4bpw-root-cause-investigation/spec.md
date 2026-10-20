# Specification: explain 4 bpw incoherence, swap, and poor speed

Status: **investigation in progress; implementation is authorized only for proven causes**.

## Goal

Establish reproducible, evidence-backed explanations for incoherent Gxma 4 bpw
output, system swap growth, and poor performance. Compare the original
`Gxma-4-bit-split` with the verified repacked checkpoint, identify the first
incorrect computation or policy decision, and separate loading, prompt
processing, and token generation costs. Deliver a causal report and the
smallest justified follow-up changes, including an honest feasibility verdict
for the 24 GiB machine and the existing 16k memory target.

## Confirmed scope and relationship to existing work

- On 2026-10-20 the user stopped implementation, requested a new investigation
  spec for all three symptoms, and explicitly confirmed the proposed scope.
- The user subsequently requested research, asked to inspect the prior swap
  repair, and on 2026-10-20 authorized: investigate first, then implement fixes
  supported by evidence. This supersedes the earlier stop-coding instruction.
  Diagnostic and production changes may proceed only after a specific causal
  result and a corresponding task in `spec/4bpw-coherence-memory-pressure`; if
  that spec does not cover the fix, amend its scope before editing code.
- The user resumed the implementation goal in
  `spec/4bpw-coherence-memory-pressure`. This investigation changes its order
  and supplies evidence; it does not close or weaken any unfinished quality,
  residency, memory, or performance gate there.
- Source/repacked agreement establishes transform/runtime equivalence only.
  The source checkpoint is a comparison control until independently validated;
  shared implementation bugs can make both outputs wrong.
- Unresolved causes below are research subjects, not unresolved scope decisions.

## Non-goals and restrictions

1. No speculative production changes, merges, checkpoint replacement, or
   default changes. Implement fixes only after their causes are established,
   within the existing implementation specification or a scope amendment.
2. No additional weight quantization, requantization, KV quantization, changed
   precision, model truncation, approximate head, or quality sacrifice.
3. Preserve bit identity for memory-only changes against the same numerical
   path. Numerical tolerances from the older spec cannot excuse token changes
   or substitute for the requested quality guarantees.
4. Keep the 3 bpw control's behavior and settings unchanged. It is a runtime
   and semantic control, not a numerical oracle for differently quantized
   weights.
5. No Python, multi-user batching, context reduction presented as success,
   materialized quadratic attention, or context-dependent scratch growth.
6. No weakened manifest authentication, admission, lock enforcement, or GPU
   ownership rules to get a passing run. The old force-load permission applied
   to one completed diagnostic; it is not permission for another.
7. Every model load uses `scripts/gpuq status` then `scripts/gpuq try --`;
   respect the 14 GiB status threshold and exit 75. One model at a time and a
   separate build target per worktree. Do not terminate other applications,
   purge caches, or change host settings to manufacture a baseline.
8. Low-memory correctness work may use file-only inspection or a bounded,
   independent CPU reference. That reference is diagnostic, never a production
   fallback or performance acceptance result. GPU/model-loading diagnostics
   retain the existing access and admission rules.
9. No claim from a single token, a single timing, historical branch numbers,
   `ru_maxrss` alone, pre-existing swap alone, or a successful unit suite.
   Test coverage requires a recorded failing sabotage and its restoration.

## Requirements

### R1 — Identify exactly what was run

Record the worktree, branch, commit, working diff, build profile, executable
path and content digest, checkpoint path/content identity and validation
status, resolved per-module format, configuration, prompt token IDs, seed,
sampler policy, environment overrides, and host baseline for every experiment.
Distinguish the original repack from the verified 2026-10-20 repack. Inventory
the main-workspace versus isolated-branch attention/cache differences before
attributing results across them. Do not merge them as an investigation step.

### R2 — Reproduce and classify each symptom

For source and repacked paths, capture full prompts, emitted token IDs, text,
errors, phase timings, memory deltas, and effective context. Separate raw
forward, greedy generation, fixed-seed sampling, CLI chat, server, and web
request construction. Include `Hey`, factual, arithmetic, structured output,
Unicode, system role, and actual multi-turn cases. Use at least 200 output
tokens where context permits, or record the actual EOS/error termination.
Report which combinations fail and which cannot safely execute; a rejected
load has no coherence or decode-speed result.

### R3 — Find the first correctness failure independently of 16k admission

Start with short fixed token sequences and bounded tensor/projection/layer
replay. Check decoded packed values, embedding lookup, scaling, projections,
normalization, RoPE/positions, attention masks/SWA/KV, residual/MLP operations,
head, raw logits, softcapping, sampler candidates/RNG, and decoding in order.
Validate the reference's format and math against independent known values;
do not reuse the production tile indexing as its only oracle.

Trace the first differing operation, layer, query position, decode step, and
route with input/output digests, finite-value counts, exact bit differences,
error metrics, and top candidates. An error tolerance is a localization tool,
not a quality waiver. Compare every greedy token, including low-margin logits;
fixed-seed sampling must compare policy, RNG state/advancement, and token IDs.
Matching source/repacked errors still require an independently validated math
or template explanation. Inspect boundary query counts, prefill-to-decode,
cache growth/wrap/reset, and synchronization when the first failure points
there. Preserve evidence from failing runs before an assertion exits.

Full production and 16k runs follow safe admission when available. Their
unavailability must not prevent file-only or bounded CPU localization. A
bounded diagnostic cannot close full production acceptance.

### R4 — Explain physical memory and swap growth

Build a non-overlapping byte ledger for checkpoint files, selected text
payload, mapped virtual ranges, actually touched pages, layer/head locks,
embedding/vision, anonymous/copied arena, driver/Metal allocations, scratch,
KV steady capacity, old/new growth overlap, reset overlap, and host baseline.
Report bytes plus decimal GB and binary GiB; distinguish predictions from OS
measurements. Account for shared/rounded pages once and explicitly show any
measurement uncertainty.
Compare estimator bounds with each loaded layer's effective context bound;
the geometric growth ladder must be capped identically in both views.

Sample the same host/process phases: idle baseline, integrity verification,
mapping, locking, allocations, prefill, decode, reset, and teardown. Record
system swap usage and delta, swap-in/out activity, pressure, wired/compressed
memory, available supply, process physical footprint where reliable, and
model-file reads/page-ins where attributable. A process with zero swap-outs
can still displace other processes; pre-existing swap is not new model swap.
Neither file size nor Metal residency membership is physical footprint.

Identify the phase and allocation/residency decision that creates pressure.
Trace the prior `green-memory-residency`, `persistent-green-residency`, and
`llama-mlock-zero-swap` work through commit ancestry and current code. Check
the duplicate-copy, dirty-page, alignment, GPU-page invalidation and exact KV
sizing fixes; distinguish their verified scope from unfinished acceptance.
Derive a clean-host lower bound and a measured desktop budget without double
counting host use or the required reserve. Decide whether 16k, unquantized KV,
required hot weights, driver allowance, and >=20% headroom can coexist on
24 GiB. If they cannot, state the incompatible constraints and byte deficit;
do not promise a software saving or quietly reduce the target. Report 1k,
2k, 8k, and 16k only where executable safely, with admission predictions for
the others. Prompt plus generation must fit the resolved context limit.

### R5 — Attribute slow loading, prefill, and decode separately

Measure release binaries. Attribute integrity hashing, repeated inspections,
metadata parsing, mapping, locking, compilation/setup, first-token latency,
end-to-end prefill tok/s, and steady decode tok/s and token latency. Audit
whether inspection streams checkpoint payload before admission, including
excluded tensors, and whether it repeats across entrypoints. Separate
file-cache warming from inference residency.

Record actual production routes for rate/codebook/layout/alignment/query
shape and enabled scratch/KV optimizations. Use GPU attribution and host
timing to distinguish weight bandwidth, head work, unpack/math cost,
attention/KV traffic, dispatch/synchronization, and page churn. Do not
attribute low speed to 4 bpw arithmetic until paging and route errors are
isolated. Derive a bandwidth lower-bound estimate from bytes actually read
per token and label it theoretical.

Use at least three interleaved A/B pairs under comparable host conditions;
report median, min/max, MAD, profiler overhead, and pressure/page-in deltas.
Uncontrolled cache/thermal/host conditions and historical 3 bpw results are
limitations, not current speed evidence. No speedup target is invented by this
diagnostic spec; the report must identify the measured cost and justified
improvement opportunity.

### R6 — Establish causes and interactions

For every symptom, record competing hypotheses, the distinguishing experiment,
observation, counterevidence, confounders, and disposition. A proven cause
needs a failing baseline and a controlled change or independent reference
that explains and removes the specific failure. Controls must isolate one
factor, remain within safety rules, and distinguish diagnostic instrumentation
from a production fix. Record negative results too. Memory pressure is not
automatically an explanation for numerically wrong output.

Show whether the three symptoms share causes or have separate causes. If a
safe distinguishing experiment is unavailable, label that cause unresolved
with the exact missing condition; do not substitute more passing unit tests.

### R7 — Deliver a reviewable decision

Produce `report.md` and bounded machine-readable evidence with a verdict for
each symptom: proven cause, excluded cause under a stated scope, or unresolved.
Include exact reproduction commands, first failure, memory feasibility,
cost attribution, a causal dependency diagram, and ranked proposed fixes with
quality/speed/memory risks and future acceptance checks. Keep raw evidence
separate from inference and historical quotations. Report schema or observability
gaps explicitly. The report must not claim completion of the implementation
spec before that spec's acceptance criteria pass.

## Acceptance criteria

1. Artifact and runtime identity make every reported observation reproducible.
2. Incoherence is localized to the first demonstrated failing boundary, or
   explicitly remains unresolved with a concrete blocked experiment. Source
   agreement alone is insufficient.
3. Swap growth is attributed by phase and a reconciled physical-memory budget;
   the 16k/24 GiB feasibility verdict includes measured uncertainty.
4. Loading, prefill, and decode have independent evidence and attributable costs;
   performance claims meet the repeated interleaved protocol.
5. The final report links every causal claim to primary evidence and records
   alternatives, counterevidence, sabotage results, and instrumentation costs.
6. Investigation closure requires all three causes to be established. A partial
   or blocked report is useful delivery but is not full investigation completion.
7. Implemented fixes must preserve quality, KV precision, default settings,
   and checkpoint bytes unless the existing implementation spec explicitly
   permits a change. The implementation goal is complete only at its own gates.

## Open questions

None about scope. Technical unknowns are the explicit investigation subjects
in R2–R6; no root cause or feasibility conclusion is assumed in this spec.
