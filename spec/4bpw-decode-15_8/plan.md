# Plan: exact 4 bpw decode toward 15.8 tok/s

## Architecture and data flow

```text
verified source / repack metadata + existing measured evidence
    -> exact per-step byte / shape / dispatch census
    -> unprofiled A/A and source / fallback / exact-candidate baselines
    -> native K4/K8 capture + separate step / role attribution
    -> measured feasibility budget
         |
         +-> reuse existing per-projection transform buffers (F2 positive)
         +-> unchanged-PSO launch geometry (conditional, small/noisy benefit)
         +-> further K4 work selected from native counters and residual budget
    -> independent integer + production raw / FP16 mutation gates
    -> real checkpoint teacher-forced and token/sampler parity
    -> repeated unprofiled A/B with valid memory telemetry
    -> default route and final regression proof
```

Integer decode, each projection's reduction, output finalization, and transformed
inputs stay separate contracts. Fusion changes ownership and launch boundaries;
it must not silently change the arithmetic at those boundaries.

## 1. Establish a trustworthy budget before choosing work

### Byte inventory

Read the installed `quantization_config.json` and manifest without loading the
model. Confirm packed extents against checkpoint headers and engine-selected
routes, including the K8 head's row-major override and the ten tied K/V layers.

| Family | Matrices per step | Packed B / step |
|---|---:|---:|
| Gate | 60 | 3,468,165,120 |
| Up | 60 | 3,468,165,120 |
| Down | 60 | 3,468,165,120 |
| Q | 60 | 1,541,406,720 |
| O | 60 | 1,541,406,720 |
| K | 60 | 605,552,640 |
| V | 50 | 550,502,400 |
| K8 head | 1 | 1,409,286,144 |
| **Total** | **411** | **16,052,649,984** |

The FFN accounts for approximately 64.8% of useful trellis bytes, making it the
first throughput target. Count the tied full-attention K/V matrix once even if a
profile labels two uses. Stored shape metadata is not a license to reinterpret
physical tile order: use the descriptor's permutation mode and exact tensor
extent. A K4 tile is 128 B; the K3 96 B tile's historical burst theories do not
establish K4 DRAM traffic.

### Clock and profiler contracts

- The acceptance clock is the unprofiled CLI decode rate. Read its actual
  completed-forward count and duration; exclude load, warmup, prefill and the
  first generated token. Preserve this metric's semantics.
- `KAPLUMBA_DECODE_PROFILE=step` is a separate GPU-span diagnostic;
  `=kernel` and `KAPLUMBA_GPU_PROFILE=1` with `_DECODE=1` are attribution runs.
  They introduce commits/waits. Never mix their own/span columns or subtract
  an instrumented sum from an unprofiled wall duration to invent overhead.
- Count real encoder dispatches and buffers with the existing counters. The
  per-role profile's stamp count is not a dispatch count. Distinct-name GEMV
  tracing alone does not establish decode frequency or exclude load warmups.
- Native capture must identify the actual PSO, shape, offsets, grid, codebook,
  input stride, and binary. Collect memory read/write, cache, integer/complex,
  occupancy, register/spill, barrier and launch diagnostics where supported.
  Missing/empty counters stay unavailable; do not invent a substitute value.
- A native replay serializes or otherwise changes execution. Use it to
  diagnose a captured command; only unprofiled application runs establish benefit.

Existing `/usr/bin/gpucapture` and `gpudebug` tooling was verified in the
[T93 handover](../decode-boost-30pct/evidence/t93-tooling/README.md). Reuse that
route before repairing the Metal toolchain. Capture bounded projection resources
instead of copying the entire model into a trace. Release the original GPU/model
owner before replay; replay is GPU work and must be serialized too.

### Feasibility decision

For each candidate record its measured latency change, A/A uncertainty, exactness
result, memory behavior, and remaining target gap. Build a serial-path timeline
from actual dependencies; only measured overlap may reduce an additive budget.
Use matched K4/K8 cold streaming controls to bound memory and decode overhead.
An ablation with incorrect output is explicitly diagnostic and is an upper bound,
never a deliverable optimization.

The theoretical 273 GB/s leaves 4.49 ms after one weight pass; a fresh 250 GB/s
ordinary streaming ceiling leaves a negative budget. If controls establish that
the target cannot fit, preserve the target as unmet and document the assumption
and bound. Exact incremental improvements may still be qualified, without being
presented as a plan that has demonstrated 15.8 tok/s.

## 2. First candidate: native 32-bit K4 state extraction

**F0 outcome: rejected as written.** All tested integer states agree, but the
compiled GEMV changes raw FP32 and finalized FP16 outputs. Recover and preserve
the compiled FP arithmetic before revisiting this spelling; source-level
expression equality alone has failed. T5/T6 are blocked on a new mechanism.

The current exact kernel at `linear_repacked.metal:5396` uses K4 constants but
builds `ulong` windows. For lane L the existing arithmetic simplifies to:

```text
RING = 1024 bits; WORDS = 32; shift = 20
j0 = (L + 31) mod 32; j1 = L
a = tile[j0]; b = tile[j1]
s0 = ((a <<  4) | (b >> 28)) & 0xffff
s1 = ((a <<  8) | (b >> 24)) & 0xffff
s2 = ((a << 12) | (b >> 20)) & 0xffff
s3 = (b >> 16) & 0xffff
s4 = (b >> 12) & 0xffff
s5 = (b >>  8) & 0xffff
s6 = (b >>  4) & 0xffff
s7 =  b        & 0xffff
```

This is an integer identity to verify, not proof of a faster compiled shader.
Use an independent CPU ring walker to compare every ring basis bit across every
lane/state, including word31/word0 wrap, and randomized/dense words. Compare the
MCG decoder over all 65,536 input states against independent half-bit arithmetic.
Retain the full 16-bit state; a four-bit codebook lookup changes EXL3 values.

Initially retain the current two packed loads, four-way K loop, scalar FP
expressions, eight SIMD groups, and reduction. Avoid cooperative shuffle,
vector-dot reassociation, new split-K, or a simultaneous prefetch rewrite.
The compiler may already lower the original constants to the same instructions;
if count, register pressure, and timing do not improve, record a neutral result.

An optional packed-half decode spelling may follow as a separate candidate only
if native counters identify the corresponding limiter. Preserve the MCG
multiply/mask/XOR, two binary16 operands and their binary16 sum before conversion
to float. Do not assume CUDA's `lop3` or integer issue behavior exists on Apple.

## 3. K4 fusion with explicit rounding contracts

### Gate/Up launch grouping

Add a K4-only candidate entry point using the proven exact projection body.
Prefer a grid that assigns each threadgroup to Gate or Up first, preserving
per-projection state and summation. Test a paired-threadgroup design separately
only if register/occupancy measurements justify it. Share transformed activation
buffers only when the complete FP16 sign/scale vectors match; otherwise bind
the existing separate offsets. Keep output signs independent.

A combined launch still reads both weight matrices. Its benefit can come from
launch/occupancy behavior and input reuse; it does not halve trellis bytes.

### K4 finalizer and GELU/down-input transform

**F0 outcome: explicit casts are necessary but not sufficient.** The proposed
fused shader differs by one FP16 ULP on adversarial fixtures at widths1024,
5376 and21504. Preserve the full compiled arithmetic, not just the visible half
casts. T8 is blocked pending a corrected design.

Current K4 ordinary execution materializes these boundaries:

```text
raw Gate -> output transform/scales -> half Gate
raw Up   -> output transform/scales -> half Up
float(half Gate), float(half Up) -> GELU * Up -> half activation
float(half activation) * down input signs -> transform -> half down input
```

`linear_finalize_gated_gelu_simd` currently feeds FP32 transformed Gate/Up to
GELU; it is not a replacement for that K4 chain. A new K4 finalizer must explicitly
recreate both early half conversions, the activation half conversion, and the
original transform/reduction order, even if values stay in registers.
The `gelu_tanh_value` helper and compiler's contraction behavior must match the
current compiled product path. Removing intermediate global stores is allowed;
removing their rounding semantics is not.

Round-boundary fixtures must choose values near FP16 transitions and include
separate Gate/Up scale magnitudes. Mutation that removes one required half
conversion must fail. Raw and finalized identity must be demonstrated before
timing or model integration.

### QKV/QK and other utility fusion

Proceed only if a fresh residual budget identifies value. Use a K4-specific
projection grid with correct separate transformed inputs; full-attention layers
have tied K/V and no separate V trellis. Preserve all pre-norm/RoPE/cache FP16
boundaries. Keep current K3 helpers/guards untouched.

Any O/post-attention or cross-layer fusion is a separate experiment with its own
rounding/hazard proof. Earlier K4 O fusion caused divergence, so re-enabling a
guard is not a fix. Require GPU completion/ownership reasoning for reused scratch.
Evaluate submission settings only after measuring a real host/GPU gap; the old
3 bpw 50-versus-2500-dispatch comparison was neutral and gives no K4 saving.

## 4. Interfaces, formats and fallback

No checkpoint, tokenizer, chat-template, KV, public server, or wire-format changes.
Candidate kernels stay outside the generated rewrite region. Private K4 fused
requests carry each packed buffer/offset/exact extent, transformed-input offset,
output buffer/signs, K/N, rate, codebook, and layout. Validate compatibility before
selecting them. Do not teach a K3-only method to accept K4 by environment alone.

Route diagnostics report the selected PSO and actual decode frequency. The
candidate controls resolve once outside the per-token hot path; compile pipelines
at model load, with no new timed compilation or dispatch-name allocations.
Promotion changes only the proven K4 case; unsupported inputs retain the verified
fallback. Forced admission never enables a less exact kernel.

### New F1 research: preserve the eight partial sums across a partition

The exact baseline has eight SIMD groups. Each visits `tk = sg + n*8`, performs
the same four-lane XOR reduction and contributes one FP32 partial per output to
the final ordered `sum += partial[g]` for g0..7.

Partition those eight groups over2 or4 independent threadgroups, keeping each
global SIMD-group index, tile sequence and floating-point expression. Write all
eight partials, rather than combining a partition into one sum. A second kernel
must reproduce the baseline's eight additions in the same order. A 128-thread
partition launches twice the output-tile groups; a64-thread partition launches
four times as many. This tests whether narrower scheduling/barrier domains help
real K4 shapes without changing the reduction algebra.

First-stage removal of threadgroup barriers and output reduction may alter
compiler contraction; raw equality remains a hard gate. The reduction kernel's
device-memory loads may also change compiled association. Compare both raw and
finalized outputs on the complete K4 matrix, signed/half-edge fixtures and actual
checkpoint weights. Deliberately corrupt one partition or swap reduction slots
and require failure. Time both kernels together with rotating weights and A/A.

Partial storage is8*N*4 bytes (688,128 bytes at N21504), bounded independently of
context. This is isolated probe memory initially. Product integration may reuse
existing raw capacity only after a lifetime/extent audit; any fixed increase
needs an explicit measured memory ledger. Reject the idea if extra launch/partial
traffic erases the benefit. Do not confuse it with ordinary reassociating SK2.

F1 results: partition counts1/2/4/8 pass raw and finalized equality on twelve
synthetic shapes. Corrupting a partial changes64 raw values; swapping reduction
slots1/7 changes78 at K128/N128, so preserving order is material. Timings include
both kernels and are mostly1–6% slower; the occasional positive result is within
the A/A range. Reject as a performance mechanism. Real-weight/model expansion
was not justified after this failure.

### New F2 research: consume existing transform outputs

`model.rs:1660–1790` precomputes QKV transform vectors at separate offsets when
their SUH vectors differ. Ordinary K4 calls at `:1950–1995` nevertheless pass
`pretransformed = decode && qkv_share_input_signs`; false causes another transform
inside `encode_gemv`. Likewise `:2856–2871` computes both Gate/Up vectors, while
`:3180–3196` can cause both to be recomputed at offset0. These are a concrete
potential waste introduced by the safe K4 ordinary fallback, not a reason to
enable K3 fusion.

Verify the complete input-vector values and every consumer before changing
anything. First compare precomputed QKV vectors against transforms recomputed
from the exact stored half `normed` row. Gate/Up's precomputed vectors use the
same standalone transform PSO, so test their lifetime and correct offsets.
An isolated candidate binds each already computed half vector directly to the
unchanged exact K4 GEMV. Preserve the original finalizers, GELU and normalization
boundaries. Reuse existing scratch; do not share unequal SUH vectors or bind Up
to Gate's transformed row.

Also measure larger threadgroups for `linear_input_transform` and
`linear_finalize_simd` without changing their PSOs. Indexing uses global gid and
32-lane SIMD shuffles, with no cross-SIMD barrier. Validate partial final
threadgroups carefully: active SIMD groups must be complete, guards must preserve
all writes and padding, and actual device results take precedence over old source
comments. This is separate from the rejected arithmetic fusion.

### F2 observations and intended integration

The checkpoint's complete input vectors differ in all60 layers: ordinary K4
repeats170 Q/K/V and120 Gate/Up transforms per step. Actual compiled PSOs match
raw FP32/final FP16 on real layer0 sliding and layer5 full-attention tensors and
the real layer0 MLP, with random, half-edge and signed-zero synthetic inputs.
The ordinary finalizers, GELU and normalization boundaries remain separate.
Wrong QKV/Up offsets and incomplete transform/finalizer grids fail explicitly.

Long rotating-chain measurements qualify reuse for a future implementation
screen. They do not qualify15.8 tok/s or a new default. Narrow QKV chains show
the clearest local benefit. Keep unchanged32-thread utility geometry as the
first integration arm so reuse's benefit is isolated; geometry64 is a separate
conditional arm. Do not add percentages across chains or extrapolate a full
model rate from these fixtures.

T4a adds an explicit byte offset to a validated private decode interface (or an
equivalently validated buffer subview). Before any dispatch, check alignment,
checked offset+K*2 extent, actual prepared descriptor and supported K4 route.
Retain offset0 for all existing callers. T4b binds Q/K/V at0/K*2/2*K*2 bytes
and Gate/Up at0/K*2 bytes only after their exact preparations ran. Do not let an
earlier ordinary projection overwrite later prepared rows. Preserve missing-V,
shared-vector, disabled-preparation, prefill and unsupported-descriptor fallback
behavior; never set `pretransformed=true` using only vector inequality.

Implementation isolation: the exact K4 column-major W2 GEMV is default-on;
`KAPLUMBA_NO_K4_COLMAJOR_W2_EXACT=1` selects the previous fallback for A/B.
`KAPLUMBA_K4_TRANSFORM_REUSE=1` remains opt-in. Enable reuse only when
the corresponding producer ran, complete SUH vectors differ, all participating
projections are K4 MCG column-major with aligned packed offsets, and input
transform ablation is off. Otherwise retain the existing consumer path. This
keeps exact and fallback routes selectable in one built binary for the 31/200
A/B without enabling the independent transform-reuse experiment.

The user explicitly directed this default-route change even though normal-memory
performance qualification is still open. This changes only the eligible kernel
selection; it does not force model loading, relax memory admission, promote the
experimental QKV fusion/reuse, or close the15.8 tok/s acceptance task.

No extra scratch is required. Projection finalization cannot overwrite the
prepared input rows; Gate/Up rows expire after their last projection, before
the Down transform reuses scratch. Verify lifetimes through the actual engine
route and whole-model teacher-forced/greedy comparisons before end-to-end A/B.
The native-32/finalizer/partition failures remain rejected; T5–T9 are conditional
research gates, not an instruction to implement failed experiments.

### F3: obtain native K4 evidence for the larger remaining gap

After F2, capture the actual unchanged K4 PSO on representative FFN and narrow
shapes in a bounded standalone probe. Use programmatic Metal capture and the
previously validated `gpudebug` replay route. Serialize capture and replay under
the canonical engine GPU lock. Export compiler statistics, relevant native
limiters and tool-labelled physical bandwidth. Check shader/dispatch identity,
finite values and trace scope. Replay timing/cold-cache effects remain
diagnostic. Never copy the entire model into a trace. Use evidence to propose
the next mechanism; the captured K3 results from older specs cannot substitute
for K4 observations. A counter capture alone is not a candidate speed gain.

### F4: preserve ulong extraction and share only loaded words

Native K4 observations show instruction/integer pressure and21 reported device
loads. Test predecessor exchange without the native-32 arithmetic rewrite:
K4's j1=lane, j0=(lane+31)%32. Load own=`tile[j1]`; reconstruct the previous
word using a defined indexed SIMD shuffle, or uniform fixed `simd_shuffle_up`
with a separate lane0 direct wrap load. A third variant uses local indexed
quad exchange plus a direct preceding word at each quad boundary. Keep every
original ulong reconstruction, decode, activation, K order and reduction.
The current Apple MSL specification (2026-06-04, pp220–221) also defines
`simd_shuffle_rotate_up` with a uniform delta and built-in wrap. Test this
fourth spelling to avoid the explicit boundary load/branch. Indexed SIMD/quad
lane IDs may differ; uniform fixed delta is used for up/rotate operations.

Prior K3 evidence in `spec/decode-20tps-large-gain-research/second_audit.md`
finds indexed whole-SIMD slower but fixed/local exchange useful on a different
24-word mapping. That is motivation and a warning, not K4 proof. Use defined
indexed lane selection or a uniform delta; never nonuniform XOR. All32 lanes
must execute the exchange, including source lanes whose exchanged result is
later replaced by a direct load. First require actual compiled output identity;
the F0 integer proof did not preserve its FP contract. No physical-traffic
halving claim follows from reducing source-level duplicated loads.

### F5: test a direct 64-bit adjacent-word load

The exact K4 body currently issues two scalar 32-bit loads per lane for
`t[j0]`/`t[j1]`, then concatenates their halves into one 64-bit extraction
window. F4 reduced this to one 32-bit load plus a SIMD exchange, but every
exchange spelling was neutral or slower. A different candidate is one direct
64-bit load at the lane's `j0` address, rotate its 32-bit halves to preserve the
existing concatenation, then shift by the existing lane-uniform amount. Lane31
crosses the trellis ring boundary, so retain the original two-load expression
for that lane; no out-of-bounds speculative read is allowed. Do not change
`decode_state_mcg`, the FP multiply/add sequence, K traversal, or reduction.

First prove the little-endian pair assembly on every lane, including lane31,
with deterministic word-basis fixtures, actual compiled raw-FP and finalized
outputs on real K4 shapes/tails/offsets, and a deliberate wrong-half/rotation
mutation that fails. Inspect the compiled shader for actual load instruction
reduction and register/limiter changes. Only if exact and compiled as intended,
run cold rotating full-kernel ABBA/A/A screens. A 64-bit source load is not a
physical-traffic reduction claim: both adjacent words were already on the same
128B lines. Cancel if it emits the same loads, raises register pressure, or
cannot beat A/A. Full-model quality, normal-admission memory, and15.8 remain
separate gates.

### F6: estimate exact draft-and-verify feasibility

If single-token K4 kernel candidates cannot clear the remaining rate gap, test
whether the installed five-layer Qwen3 drafter can produce enough contiguous
target tokens to amortize K4 verification. This is research-only until the
user-visible decode contract and memory admission are preserved. A proposal
must never be emitted unless target verification accepts it under the
greedy-identical rule; the target stream remains the oracle. First run the
draft model alone on the fixed prompt, compare its200-token stream to the
already recorded target stream, and measure contiguous-match lengths,
acceptance ratios for proposal blocks, and draft throughput. Do not load both
models for this first screen. Read-only inspect whether `forward_chunk` can
verify multiple proposed tokens in one target pass and calculate combined
target+draft+KV peak from existing admission formulas. Reject before integration
if combined residency exceeds the24GiB budget or measured draft/verify costs
cannot reach15.8 even under an optimistic acceptance bound. Exact target output,
not draft quality, is the quality contract.

### F7: screen private GPU storage for the K4 weight stream

The checkpoint currently exposes pinned, zero-copy shared buffers. Test whether
identical trellis bytes in `MTLStorageModePrivate` reduce the exact K4 projection
read time enough to justify changing placement. Use a blit copy outside the
timed projection, compare raw output bits, and include both shared/private peak
allocation and copy cost. Screen actual Gate, Down, and K shapes with paired
timestamps, A/A, and a working set larger than the measured cache if the device
memory headroom permits. A private copy may double memory during conversion and
cannot be adopted unless the loader can stream/retire source pages without
exceeding the24GiB and model-admission limits. Cancel if the gain is below A/A,
the data path is not actually private, or the resident-byte cost makes full-model
deployment infeasible. This is a bounded placement test, not a bandwidth claim.
F7 outcome: all three shapes produced identical bits, but timings were
inconclusive/neutral (Gate) or slower (Down); K's sub-1% apparent gain was
below A/A variation. A full model would duplicate the packed weight set while
converting. Private placement is rejected.

### F8: batch exact MCG decode arithmetic while retaining the 64-bit window

The unchanged K4 GEMV extracts eight 16-bit states from each 64-bit window and
calls the scalar MCG decoder eight times. Screen the existing packed `uint4` /
`half2` form used by other K4 research kernels, but feed it the exact same two
32-bit words and shift as the current 64-bit window path. Return the same eight
float state values and retain the original scalar activation products and
accumulator additions in the same order. Do not change extraction, tile order,
reduction, or finalization. Require raw FP32 output bit equality and finalized
FP16 equality across synthetic tails/offsets and real Gate/Down/K tensors before
timing. A selected-decode mutation must fail the real kernel comparator. Time
the whole projection with paired/A/A controls; reject if improvement is not
repeatable outside A/A variation. This is isolated research until a full-model
route and normal-admission benchmark qualify it.
F8 outcome: the distinct four-bit-spaced K4 packed helper matched raw and
finalized bits on five synthetic shapes and real Gate/Down/K tensors, including
a256-byte input offset. Deliberately adding1.0 to one decoded state caused the
592x256 comparator to fail with128 raw/4 half differences. Restored timings
were slower across the real projections (Gate−1.11%, Down−1.51%, K−9.28%) and
the large synthetic Gate/K shapes (about−10.4%); reject packed decode.

### F9: screen a compact exact MCG decode table

The K4 loop spends substantial integer work decoding each 16-bit state. Build
all65,536 results once with the same Metal MCG decoder and store them as
binary16 (128 KiB). Clone the exact K4 GEMV, preserve the existing64-bit state
window and accumulation order, and replace only each state decode with a LUT
read followed by float conversion. The table is small enough to plausibly remain
cached, but it adds eight indexed reads per lane/window; do not assume those
reads are free. Require all table entries to be initialized, exact GEMV raw and
final output equality on synthetic tails/offsets and real Gate/Down/K tensors,
and a corrupted LUT entry to fail the actual output comparator. Use paired/A/A
timings. Reject if added lookup cost loses or cannot be resolved against noise.
No product integration or physical-bandwidth claim in this screen.
F9 outcome: all65,536 table entries were generated and checked finite; the LUT
path matched raw/final bits on five synthetic shapes and actual Gate/Down/K.
Corrupting the selected entry10570 caused1 raw and128 final-half differences.
Random LUT reads were decisively slower: real Gate−80.59%, Down−80.13%, K−81.30%.
Reject lookup decoding; the added per-state reads overwhelm any ALU savings.

### F10: fuse the three K4 QKV GEMV dispatches

K4 Q/K/V projections use the same input width but separate packed weights,
transformed activations and output widths. Test one flattened grid over their
output tiles. Each threadgroup selects Q, K or V uniformly from its global
group index, then executes the unchanged exact K4 body with the corresponding
weight/input/output buffers and local output-tile index. Keep per-projection
K order, reduction, and output buffer independent. Compare one fused dispatch
against three unchanged dispatches in the same command buffer on synthetic and
real layer0 Q/K/V weights. Require raw/final bits exactly and selected route
corruption to fail. Measure dispatch-sequence timing with paired/A/A controls;
reject if branch/index overhead erases launch savings. This targets dispatch
overhead only and cannot reduce packed-weight bytes or establish 15.8 tok/s.
F10 outcome: raw/final bits matched on synthetic Q256/K,V128 and layer0
Q8192/K,V4096. A V-to-K route mutation failed with128 raw and128 half
differences. Three initial paired medians were+2.18%,+4.00%,+4.19%; with
preallocated shape buffers and32 pairs, two paired medians were+5.59%,+6.45%
(serial0.3274ms/fused0.2955ms), with serial/fused A/A medians−0.36%/+0.03%.
The final pair range still includes timing outliers, so this justifies an
isolated product prototype/full-model coherence screen, not a production speed
claim or default route.

### F11: opt-in product prototype for exact K4 fused QKV dispatch

Port the screened one-dispatch Q/K/V kernel into the kernel library, keeping
three packed-weight buffers, three independently offset transformed-input
rows, three raw-output buffers, and shape metadata. Use the existing exact K4
arithmetic and preserve each projection's own input, output, and packed offsets.
Add a separate opt-in model route only for decode layers with V, K4 exact
eligibility for all three projections, and either shared input signs or the
already-proven multi-transform rows. Keep the current route as the default and
fallback. Compare raw FP32 and final FP16 per-projection outputs against three
serial exact dispatches, sabotage the projection routing, then verify full
source/repack tokens before any admission. This tests whether launch savings
survive in the engine; it is not by itself evidence for 15.8 tok/s.

F11a ports the kernel and `LinearKernels` API without model routing. F11b adds
the opt-in guard and keeps the old route for missing V, non-K4/non-MCG/non-
column-major inputs, mismatched input widths, precomputed cross-layer norms, or
unprepared transform rows. Shared signs bind offset zero three times; otherwise
the guard requires F2 transform reuse and binds rows zero, one and two. F11c
proves actual model reachability, source/repack identity and paired speed; no
isolated test can stand in for those criteria.

### F12a: combine the three exact QKV finalizers

The exact fused K4 GEMV currently emits three calls to the ordinary one-output
finalizer. Reuse the already compiled `linear_finalize_simd3` pipeline, which
selects among three raw/sign/output buffers per 128-value block while applying
the same `transform_simd`, output-sign multiply and FP16 cast. This changes
only dispatch grouping: compare all raw FP32 and final FP16 output bits against
the three serial exact projections, and mutate one projection's finalizer
mapping to prove the test catches a dropped/misrouted output. Expected sequence
is two dispatches (fused QKV GEMV + fused finalizer) instead of six (three GEMVs
+ three finalizers). Keep the candidate opt-in; remeasure full model only after
this isolated proof.

### F12b: isolate one versus three finalizer dispatches

Compare F11's three-finalizer fused-QKV build directly against F12a's
one-finalizer build with interleaved forced 31/200 runs and A/A controls. This
isolates finalizer grouping from the base GEMV and model. Retain the combined
finalizer only if paired timings beat the measured A/A spread and response
identity remains exact; otherwise restore F11's finalizer sequence in the
experiment path.

## 5. File/module touchpoints

| Path | Current behavior | Intended future work |
|---|---|---|
| `scripts/abbench` | Summarizes arm rates; deletes raw logs; checks IDs within each arm | Preserve per-run evidence, telemetry and cross-arm equality, counts/MAD/A/A; keep existing invocation compatible |
| `crates/engine/src/generate.rs` | Counts completed decode steps and pipelines generation | Expose missing evidence only if necessary; retain timing/EOS/RNG behavior |
| `crates/engine/src/decode_profile.rs` | Separate step and distorted role timing | Reuse existing modes; clarify evidence scope without new default overhead |
| `crates/kernels/src/encoder.rs` | Dispatch/buffer counters, rolling policy | Reuse counters; change scheduling only if measured and exact |
| `crates/kernels/src/linear_repacked.metal` | K4 exact-order opt-in still uses 64-bit windows | Separate native-32 and K4 launch-grouping candidates with preserved reductions |
| `crates/kernels/src/linear.metal` | Generic finalizers and K3 fused utility paths | New exact K4 finalizer only where early half roundings are preserved |
| `crates/kernels/src/linear.rs` | PSO tables, layout/rate routing, K3 fusion entry points | Explicit validated K4 candidate routes and fallback evidence |
| `crates/engine/src/model.rs` | Correctly excludes K4 from K3 fusion | K4-specific orchestration after numeric/route qualification |
| `crates/engine/tests/rate4_colmajor_bit_exact.rs` | Three focused row/column raw fixtures; larger-shape microbench | Complete real-shape, tail, offsets, candidate/fallback, mutation gates |
| `crates/engine/tests/real_4bpw_coherence.rs` | Serial source/repack stage and logit comparisons | Reuse/extend exact comparisons for candidate routes and corpus |
| `crates/engine/tests/` | Existing projection, sampler, memory and reset suites | Small K4 fusion fixtures, production dispatch sabotage, 3 bpw regressions |
| `spec/4bpw-decode-15_8/` | This documentation | Raw evidence ledger, candidate decisions, task hashes and final result |

## 6. Qualification and sequencing

0. F0 runs bounded isolated research probes under the user's later testing
   authorization. Preserve probe sources in this spec, compile executables in
   a temporary directory, acquire the canonical nonblocking GPU flock inside
   the probe process, and leave product sources untouched. Record arithmetic,
   actual compiled raw/final outputs, mutation failures and qualified timings
   before revising candidate priorities. These are feasibility observations;
   they do not complete T1–T14's production integration or full acceptance.
1. T1–T4 establish reproducibility, sensitive exactness tests, actual PSO capture
   and the remaining budget before kernel work.
2. T4a exposes bounded rows; T4b wires guarded reuse and proves the actual
   source/repack stage path. T4c separately qualifies memory and application
   performance before any default promotion.
3. T5–T9 are conditional research only after a revised hypothesis and evidence;
   F0's native-32/finalizer and F1/F4's partition/load variants are rejected as
   tested. Do not spend integration work on their failed forms.
4. T9/T10 are conditional on measured remaining value. Document a reasoned
   cancellation when the gate is not met; no claim that cancellation meets speed.
5. T11 runs combined full quality/regression gates; T12 qualifies performance
   and memory. T13 promotes only qualified routes; T14 proves the final default.

Use cold rotating buffers (initially >=384 MiB, verify larger-set stability),
real projection dimensions, GPU timestamps covering the full work/reductions,
and an observable output checksum. Never run a model beside a microbenchmark.
Use at least three paired screens and ten final pairs, with fixed shared compiler
options and archived raw data. After each implemented task, update the checklist
and notes and commit it; record its immutable hash in a subsequent ledger update.

## 7. Risks and fallbacks

| Risk | Gate / fallback |
|---|---|
| Required rate exceeds achievable ordinary-decode bandwidth | Preserve target as unmet; record fresh bound and assumptions |
| Compiler already removes 64-bit work, or FP association changes | Inspect actual PSO and raw bits; reject neutral/inexact rewrite |
| Fused K3 helper omits K4 FP16 rounding | New K4-specific numeric contract and rounding mutation; ordinary fallback |
| Paired projections increase registers or thrash cache | Compare grouped-grid and paired variants separately; retain measured winner |
| Microbenchmark sits in cache or misses dependent scheduling | Rotating-set controls plus unprofiled end-to-end A/B |
| Profile stamps are mistaken for real dispatches/removable time | Existing encoder counters and separate timing modes |
| Native counters cannot be collected | Explicit unavailable diagnostic; no fabricated physical-bandwidth claim |
| Force load or clean mapped pages distort memory interpretation | Normal admission for acceptance; report footprint, locked pages and system pressure separately |
| Low-significance gains accumulate on paper | Measure combined candidate; no adding independent speed percentages |

## Requirement to task mapping

| Requirement | Tasks |
|---|---|
| R1 reproducible benchmark | T1, T12, T14 |
| R2 honest bandwidth/attribution | T1, T4, T12, T14 |
| R3 measured bottleneck/budget | T1, T4, T6, T9, T10 |
| R4 K4 integer extraction | T2, T5, T6 |
| R5 exact K4 orchestration | F2, T3, T4a, T4b, F10, F11, F12a, F12b |
| R6 output/behavior identity | T2, T3, T4a, T4b, F10, F11, F12a, F12b, T5–T11, T14 |
| R7 sensitive actual-path coverage | F0–F2, F4, T2, T3, T4a, T4b, F10, F11, F12a, F12b, T5, T7, T8, T11 |
| R8 repeated valid performance | F2 screen, F10 isolated screen, T1, T4c, F11, F12a, F12b, T6, T7, T9, T10, T12, T14 |
| R10 default exact K4 selection | T13 |
| R9 safe default/integration | T3, F11, F12a, F12b, T11–T14 |
