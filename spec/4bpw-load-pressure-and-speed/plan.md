# Technical plan — amended 2026-10-23

This is a design and future task plan. Product implementation is stopped;
the user's later instruction authorizes the bounded PF1–PF4 feasibility tests.
Historical
T1–T18 code/evidence remains available; failed acceptance is not waived. See
[spec](spec.md) for current requirements and [notes](implementation_notes.md)
for source references, calculations and evidence corrections.

## Architecture and data flow

Retain the current single-model path:

    CLI/server chat
      -> force requested load; engine acquires GPU lock
      -> verify checkpoint; warn about forecasts, attempt real locks
      -> shared hot mmap + small arena; cold embedding remains excluded
      -> initial KV + bounded scratch; warmup; ready
      -> chunked prefill -> ordinary autoregressive decode
      -> drain pending work -> reset/unload

The primary change candidates concern capacity/lifetimes and selection of
existing exact kernels. They do not alter checkpoint bytes or persistent KV
formats. Keep exact W2 K4 decode as the existing default; the redundant historical
KAPLUMBA_K4_COLMAJOR_W2_EXACT=1 flag must not be credited as a new optimization.

## 1. Establish a truthful memory baseline

Freeze source, dirty-tree patch identity, executable, checkpoint manifest,
quantization, effective flags, macOS/SDK and actual rendered token counts. Keep
other user edits outside each future task commit. Inspect actual caller routes:
CLI chat installs the 32x64/4SG prefill selection, while a server/one-shot caller
may use another fallback. Do not equate all three entry points.

Replay two configurations using the same source and ordinary desktop workload:

- P32: existing 32,768 context ceiling, workload stops at 20k total tokens.
- P20: explicit KAPLUMBA_CONTEXT_LIMIT=20000, same token IDs and math.

Record the effective ceiling at load and actual capacities after each phase.
The policy override is cached per process; use a fresh process for each ceiling
or an explicitly parameterized diagnostic load. Do not mutate cached environment
flags midway and assume the model changed its capacity policy.

The T9 subtotal at 20k decomposes exactly as follows:

| Item | Bytes |
|---|---:|
| Registered unique hot backing + copied arena | 16,077,854,436 |
| Full KV, 10 x 22,765 x 8,196 B | 1,865,819,400 |
| Bounded sliding KV, 50 x 1,024 x 16,388 B | 839,065,600 |
| Scratch, already including T6/T7 aliases | 364,990,232 |
| Subtotal | 19,147,729,668 |

With a 20k ceiling the full-cache capacity cannot grow past 20,000. Full KV then
uses 1,639,200,000 B and total KV 2,478,265,600 B: 226,619,400 B less than T9.
This difference is source-derived and must be confirmed on the real runtime.
It is not a newly implemented optimization and does not change startup weights.

Correct the instruments before using them for acceptance:

- Read actual pressure notifications or the installed system's verified pressure
  sysctl mapping. Its dispatch flags are 1 normal, 2 warning, 4 critical; do not
  confuse those with XNU's internal 0/1/2/3 enumeration. Unsupported collection
  is unknown, not normal. Capture Activity Monitor's graph separately.
- Keep top-unused and memory_pressure -Q free percentage as descriptive counters,
  never as a substitute for pressure state. No counter rejects forced chat.
- Save the vm_stat page-size header and raw cumulative swap counters. Convert
  pages to bytes with that page size, not a hardcoded 4096. Historical T9 byte
  totals are unqualified without this provenance; positive raw deltas still
  establish swap activity, not process ownership.
- Sample before/load/ready/prefill/growth/decode/reset/unload/after with small
  external OS/SDK tools. Separate driver/compiler/helper processes. Do not use
  a multi-GB xctrace capture as the desktop acceptance workload.
- Track allocation backing identities and lifetimes; mapped/locked/registered
  aliases are one backing. Neither RSS, charged footprint nor Metal allocation
  size independently measures the entire required physical set.

## 2. Reduce capacity waste without changing context semantics

First qualify P20 using the existing ceiling. This can solve the requested 20k
workload without a new allocator. The product default remains 32,768.

If P32's excess KV allocation remains relevant, test one bounded alternative to
1.25x growth: preserve small-cache growth through 8k, then grow full caches to
ceil(needed / 1024) * 1024, capped by the existing requested context ceiling.
At 20k under a 32k ceiling this would allocate 20,480 slots instead of 22,765,
saving 187,278,600 B. The maximum long-context slack is 1,023 slots per full
layer. Do not count this saving in addition to P20's exact-cap saving.

This changes only the full-cache allocation target. Preserve the live prefix,
FP16 payload, positions, queue ownership, rollback, and key_count=next_position.
Leave sliding physical and logical scan capacities untouched because they affect
logical key traversal and exact arithmetic. Evaluate extra copies, growth-stall
latency and old/new peak at each rung. Retain the old policy if net application
performance or transition peaks regress. Do not introduce segmented attention,
virtual-memory reservations, or page tables before a measured need exists.

Touchpoints: gpu_cache.rs growth_target/ensure_capacity, admission.rs capacity
simulation, and their boundary/migration tests. Model/API context wiring must
continue to use the same requested ceiling everywhere.

The current growth_target/planned_capacity helpers are shared by full and
sliding caches. Do not change that shared helper globally: introduce an
explicit full-cache helper/policy and matching admission call, while retaining
the original sliding helper verbatim. Otherwise a memory-policy change can
change sliding scan order and logits even though the full-cache math is exact.

## 3. Share scratch across disjoint layer phases

Current buffer lifetimes allow two specific hypotheses:

    Q/K/V projections -> attention -> O projection -> MLP gate/up -> GELU -> down
    Q:                 [---------read---------]
    gate/activated:                                           [------------]
    attended:                     [write/read----]
    up:                                                        [-----read--]

For Gxma, intermediate width 21,504 exceeds maximum Q/attended width 16,384.
Allocate gate/up as today; use gate.clone() for Q and up.clone() for attended.
Both names refer to the same tracked MTLBuffer objects, not separate no-copy
resources with ambiguous alias hazards. Retain the independent allocations if
the size/lifetime conditions are not met. No shader, launch, chunk length or
arithmetic changes are part of this experiment.

The predicted unique-allocation saving is exactly
2 x 1024 x 16384 x 2 = 67,108,864 B. Combined with P20 it is 293,728,264 B below
the T9 subtotal. Peak reductions require measurement; aliases cannot simply be
subtracted from every transient overlap or from startup's one-row scratch.

Important exception: stage taps copy Q/attended after the layer completes
(model.rs:6776). Aliases would have overwritten those diagnostic values. Keep
diagnostic scratch separate or copy threatened tap values before their first
overwrite, with no added copies in ordinary inference. Preserve T7's separate
activation tap behavior, all attribution paths and generic/3-bpw fallback.

Tests must exercise real projection dimensions, exact-size/tail views, repeated
layers/chunks, in-flight deferred work, taps and allocation failures. Mutating a
shared buffer's lifetime or tap capture must fail on actual corrupted output.

## 4. Diagnose startup independently

Before large prefill, the major mandatory allocation is the selected
16,059,351,040 B hot-page lock set, plus small copied state and initial buffers.
KV-cap and 1024-row scratch savings do not remove this locked-weight floor.
Do not promise they will fix a load-only yellow graph.

Place phase observations around verification completion, mmap/pinning, pipeline
construction, warmups and ready. Identify the exact failed lock range and errno,
requested/locked bytes, current user/global wire limits, and live temporary
owners. A repeated 57,819,136 B shortfall is a range-level symptom to diagnose,
not evidence that Direct-A caused it. Pinning happens before that variant runs.
Only release or reorder a temporary after proving it is dead; consider one
bounded reattempt only after a demonstrated transient cause has gone away.
Do not raise limits, remove locks or add a blind retry loop.

Existing evidence already excludes a model-sized arena copy and shows only
about 21 MB charged footprint for a model-free warm pipeline probe. Do not repeat
those as new discoveries or assume an unmeasured cold compiler peak is zero.
If startup still fails with the frozen desktop workload, publish the phase/
resource evidence and leave AC1 open. A speculative reserve is not a physical
infeasibility proof, and arbitrary desktop demand cannot be guaranteed to fit.

## 5. Qualify the existing prefill improvement

Reuse K4 64x64/8SG Direct-A, variant 12. T15 compared it with 32x64/4SG, variant
7, with final-logit equality and 8.50–11.04% model-forward gains at 1,024, 2,048,
8,192, 16,000 and 19,872 tokens. That is a useful measured lead, not proof of
chat, TTFT, every decode row, or a production selector.

Use one fully locked model to switch the existing forced-variant hook between
A and B. Drain/reset before each trial and prepare/touch capacities identically;
include reset/preparation in separate end-to-end results so an excluded warmup
cannot hide a cost. This avoids fresh-load lock failures contaminating only B.
Keep single-model GPU ownership throughout; snapshot memory between variants.

First repeat exactness on real shapes and adversarial tails, then compare the
ordinary ChatSession/CLI/server first-visible callback and sampled decoding.
Long cold prompts must have no prefix reuse. Preserve the current short route
unless query-count and rendered-turn tests prove Direct-A is better there too.
Choose a threshold from observed whole-application results, not a guessed tile
boundary. All forced/default/fallback routes need explicit selector sabotage.

After qualification, express eligible K4 selection in one common dispatch policy
rather than relying on new per-call environment mutations. Keep K3, K8 head,
row-major, non-MCG, misaligned and unsupported threadgroup shapes unchanged.

## 6. Qualify decode gains without an artificial cutoff

Measure three actual execution arms:

- D0: shipped exact W2 K4 default; transform reuse off, fusion off.
- D1: existing K4 transform reuse only.
- D2: D1 plus existing exact K4 fused-QKV grouping.

T14's +0.99% is D2 versus D1, not D2 versus D0. Existing F2 local evidence
supports correct reuse of distinct prepared transform rows, but does not supply
whole-chat throughput. Verify the PSOs and offsets that really execute. Full
layers without V keep their current exact fallback. Do not mix sign vectors or
extend fused eligibility by model name alone.

A diagnostic route control must select these arms explicitly; environment flags
are memoized, so changing the process environment between trials is invalid.
Prefer a scoped test-only selector with the default path untouched until the
final integration task, or fresh serialized processes with matched lock state.
Remove temporary hooks after qualification unless needed for existing tests.

Any reliable application gain counts. Require paired uncertainty excluding zero
and gains beyond A/A noise; do not reject a validated 1% solely because it is
below 5%. Repeat after memory changes and in the combined prefill candidate.
T16's profile puts about 49.1% of stamped own time in MLP projections and 17.0%
in attention. Those are attribution bounds, not unprofiled token-rate ceilings.

Do not rerun failed SIMD-row, changed-order flash decode, native32 MCG, LUT,
neighbor-exchange, or activation-word rewrites without a distinct diagnosed
mechanism. None is an established route to the requested exact output.

## 7. Optional lossless shared-projection cache — not yet authorized

The full-attention layers copy raw K to V before separate norms; only 128 of
512 key dimensions are rotated. A possible representation per KV head is:

    raw projection: 512 FP16 values                    1024 B
    already rotated key lanes: 128 FP16 values          256 B
    actual K inverse RMS and V inverse RMS: 2 FP32         8 B
    total                                               1288 B
    existing K + V: 2 x 512 FP16 values                  2048 B

Saving: 760 B x 4 heads x 10 layers x 20,000 = 608,000,000 B.
Positions remain unchanged. Store two actual producer inverses until equality
is independently proved; K and V can use different compiled norm paths.

Reconstruct V as the existing FP16-rounded raw-times-inverse expression and
nonrotated K with the existing weighted expression. Copy the rotated key lanes
from their original producer, including both halves (0..63 and 256..319).
Reconstruct into registers/fixed tiles; never materialize a context-sized
second K/V set. Preserve dot/softmax/PV order and every FP16 rounding boundary.

This is an inference from the model identity, not a technique validated here.
Reconstructing from already rounded V alone is invalid in general. Fast-math
reassociation can also break raw-plus-inverse equivalence; identical source
formulas are not a proof. Test all actual producer PSOs and values before any
cache integration. Additional loads/multiplications may slow attention, so the
storage saving is not a bandwidth or decode-speed claim. Reject the mechanism
if exactness or integrated performance fails. Do not enable it without the
pending user scope answer.

## 8. Measurement, lifecycle and integration

All model processes use scripts/gpuq status then scripts/gpuq try --; 75 means
busy. A low OS estimate never becomes a forced-chat refusal. No concurrent
model. Worktrees use separate targets; remove temporary harnesses and processes.

Quality and timing runs are separate. Route traces, per-kernel profiling and
large logit captures are not timed throughput. Freeze temperature/seed, stop
reason and emitted versus submitted-forward counts. Use teacher-forced same
inputs to locate the first changed tensor if an autoregressive comparison
fails. Compare every sampler-input row, not just the first argmax.

Use interleaved A/B and A/A controls within each session, alternating order.
For short TTFT and decode use at least ten pairs across three sessions. For
expensive long cold prompts use at least six pairs across two sessions plus
A/A controls; report all observations and paired confidence intervals, with
session clustering. These are minimums, not an automatic pass. Reject/extend a
noisy set rather than presenting a single percentage. Invalid lock/swap trials
remain in evidence but cannot establish a qualified speed gain.

Exercise exact 20k growth separately from a 19,872-token prompt plus 128 reply
budget; EOS and lookahead mean emitted-token totals alone do not prove 20k KV
capacity. Cover 1k/2k/8k/16k/20k, window and growth rungs ±1, query tails,
first/follow-up turns, reset, EOS, cancellation, output errors, lock/allocation
failure, deferred staging rollback and unload/reload. Keep the desktop apps
open and reactivate them consistently; do not manufacture a quiet primary run.

Integrate one qualified task at a time, with mutation-sensitive checks and
separate commits. Re-run the combined memory/quality/speed workload after
promotion. Keep AC1–AC5 open until their outcomes pass, irrespective of how many
experiment checkboxes are checked.

Execution order: T19a baseline instruments, then T21 startup diagnosis and T19b
capacity measurement, then T20a and any needed T20b, then T22a/T22b prefill and
T23a/T23b decode qualification, finally T24. If startup has an evidenced
avoidable owner, specify its small fix before proceeding; do not postpone a
load-only problem behind speculative long-context savings. Independent speed
research can continue after an honest memory verdict, but does not pass AC1.

## Requirement mapping

| Requirement | Future tasks |
|---|---|
| R1, R10 | T19a, T19b, T24 |
| R2, R5 | T19a, T21, T24 |
| R3 | T19b, T20b |
| R4 | T20a |
| R6 | T22a, T22b, T24 |
| R7, R8 | T23a, T23b, T24 |
| R9 | Every changed behavior; T20a–T24 |
| R11 | T20a, T20b, T21, T24 |
| R12 | T24; acceptance status always separate |

The optional shared-projection design has no active implementation task until
its scope question is answered. It cannot be used to mark a memory task done.

## 9. Bounded feasibility probes authorized after D1

PF1 uses real Metal buffers for one full-attention cache at the real 4x512
geometry, grows it through the 20k ladder under both ceilings, checks buffer
lengths and live-prefix/position preservation, and measures current versus
shared scratch ownership at the actual 1024-row dimensions. These probes load
no checkpoint. Verify that a changed production allocation or alias selection
causes a diagnostic failure; restore immediately.

PF2 uses a test-only unit fixture with private model access in an isolated
worktree. Load one frozen checkpoint with force, request/record all hot locks,
compare normal scratch with Q=gate/attended=up and a restored baseline. Short
prompts, a 1k prompt, repeated decode and seeded ordinary chat exercise actual
forward/deferred routes. Store exact logit digests and compare complete vectors
in process. A deliberately unsafe alias must fail. Diagnostic stage taps remain
on separate scratch; this prototype does not implement their final policy.

PF3 reuses the existing forced GEMM variant hook to screen current 32x64/4SG
versus 64x64 Direct-A with the same loaded model, fixed reset/preparation, A/A
controls, short/256/1024-row forward and actual chat TTFT. Confirm actual route
IDs and full output bits. Separate profiling/route-sabotage runs from timings.

PF4 uses actual product flags in fresh serialized processes for D0, D1 and D2,
with repeated ordinary chat decode, seeded output and per-step exact logit
records, plus a repeated D0 control for drift. Memoized flags are never flipped
mid-process. Stop short of declaring a small noisy gain qualified; report its
spread and default-relative effect. Pin failures make speed results diagnostic
only. Do not run a concurrent compiler/model or use profiled token rates.

Keep probe source and reproduction commands under this spec and new test files,
archive raw observations, remove temporary worktrees/binaries, and update the
recommendation from the results. PF work refines R1/R3/R4/R6–R10 evidence; it
does not complete the separate AC1–AC5 product qualification tasks.
