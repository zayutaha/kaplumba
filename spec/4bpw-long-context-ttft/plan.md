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
| `crates/engine/src/chat.rs` | Retains prior turn KV; T2 measures through the first visible callback and offers phase diagnostics | Use the actual renderer and turn entry point for end-to-end qualification |
| `crates/cli/src/chat.rs` | Displays per-turn TTFT and decode rate | Make benchmark/output telemetry expose first-visible timing consistently |
| `crates/engine/src/model.rs` | Runs prefill and pipelined one-token decode; owns layer/KV routing | Attribute prefill/decode and inspect cache preparation/growth only after a measured defect |
| `crates/engine/src/gpu_cache.rs` | FP16 shared KV buffers grow geometrically and preserve sliding/full cache semantics | Measure capacity, transition overlap, and long-context KV traffic; change only if evidence shows avoidable work or allocation |
| `crates/engine/src/admission.rs` | Prices cache steady-state and transition peak | Keep estimates aligned with any measured cache behavior; reject unsafe runs rather than hiding paging |
| `crates/kernels/src/attention.rs` and Metal sources | Selects split decode attention and prefill kernels by shape | Change only the measured bottleneck; preserve exact arithmetic/output |
| `crates/kernels/src/linear.rs` | K4 small batches fall back to the generic 128-row GEMM | T5b/T5c add explicit experimental variant ids, production selection, query-tile grid metadata, and fallback reporting; all stay off by default |
| `crates/kernels/src/linear.metal` | Generic K4 rate/codebook extraction and 128-row MMA | Preserve baseline as exact control; T5b adds an opt-in two-word K4 decode mode to the existing MMA body |
| `crates/kernels/tests/tile_mma_variants.rs` | 128x64 and prior T4 variant checks | T5b compares the actual K4 route against baseline, checks production shapes, packed offsets, raw/final bits, fallback and deliberate failure mutations |
| `crates/kernels/src/linear_prefill_k4.metal` | K4/MCG-only 32x64/two- and four-SIMD-group candidates; fixed zero-filled activation tail stage | T5c/T5d geometry experiments; preserve the full K sum and exact FP16/FP32 arithmetic |
| `crates/engine/tests/k4_small_prefill_exact.rs` (proposed) | Absent | Future packer/CPU reference and production-entry/model exactness probes |
| `crates/engine/examples/k4_prefill_probe.rs` (temporary, proposed) | Absent | Future single-model interleaved projection/TTFT qualification; remove temporary hooks after collecting evidence |
| `crates/engine/tests/` | Existing focused and model-backed probes | Add regression probes that exercise the production dispatch and can fail when sabotaged |
| `spec/4bpw-coherence-memory-pressure/` | Owns 4 bpw correctness, memory and 15.8 short-rate acceptance | Cross-link results; do not weaken parent gates |

## Interfaces and formats

No checkpoint, KV, or external API format changes are planned. The benchmark
evidence records binary/checkpoint identity and phase timing. New telemetry must
be diagnostic and must not add synchronization or allocation to the hot decode
loop unless its measured cost is below the noise floor.

## Sequencing

The user authorized T5 implementation on 2026-10-21. Execute the steps below
one task at a time, with exactness, benchmark, and memory gates intact.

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
6. Interleave baseline/candidate measurements and close the <300 ms, flat-rate,
   15.8 short-rate, output-equivalence, and no-swap gates.

## T5 design: exact K4 small-query prefill

### Evidence and latency budget

Read `evidence/prefill-feasibility.md` before implementing. Ten diagnostic turns
have median first-visible TTFT 1428.5 ms. One 27-row GPU profile attributes
1396.736 ms to seven projection families, approximately 97.4% of TTFT. Host
tokenization/selection/output costs are below one millisecond in the phase
diagnostic. The prior K3 MRHS fix reached 313–592 ms and did not satisfy the
absolute goal. A K4 MRHS port also changes the FP32 reduction order.

Plan against a provisional projection budget of 260 ms plus 40 ms for other
work. This is a design budget, not a predicted result. A 4x projection speedup
alone predicts approximately 386 ms when the existing profile residual is
held fixed; approximately 5.3x is needed. All projection families matter:
even eliminating the three MLP projections entirely leaves approximately
492 ms of the profiled total. Profiled attribution must be rechecked without
instrumentation after selecting a candidate.

### Data flow and routing

```text
production ChatSession renderer -> complete new-turn IDs -> forward_buffer
  -> production encode_linear
     Q=1          -> existing decode GEMV
     Q=2..32      -> existing MRHS wrapper
                     K3 eligible: existing MRHS
                     K4: encode_gemm -> candidate gate or baseline
     Q=33..64     -> encode_gemm -> candidate gate or baseline
     Q>64         -> existing large-prefill route

candidate: existing input_rows -> K4 MMA -> existing finalize_rows
                              packed buffer + original byte offset
                              existing transformed/raw/output buffers
```

The provisional candidate range is 2..64 **rendered** rows. T5a must verify it
covers the frozen 15–30 content-token fixtures; do not assume template overhead
or change the benchmark to fit the range. Keep first-turn and subsequent-turn
rendering intact. The candidate gate requires Integer(4), MCG, colmajor mode 1,
legal buffer offsets and existing dimension/alignment validation. The K8 head
continues its current last-row decode GEMV. Unsupported rate, layout, device,
query count or explicit fallback selects the existing path.

Proposed selection metadata includes variant id, pipeline reference, output
tile width, query tile height, threadgroup threads and staging size. Encode
grid as ceil(N/output_tile) by ceil(Q/query_tile), not a shared hardcoded 128.
Validate execution width and maximum threadgroup threads on the **selected**
pipeline. A test override must traverse this same selection and report the
actual selected variant after fallback, using the established atomic probe
pattern. It must not let tests bypass eligibility.

Future experimentation uses one registered opt-in switch,
`KAPLUMBA_K4_SMALL_PREFILL=1`, and an explicit baseline fallback. Process-cached
flags cannot implement in-process A/B; use the test variant override for that.
Keep old variant IDs stable. An unrecognized experimental ID is an error in
the probe, not permission to silently compare the baseline twice. No external
API, checkpoint, KV or persisted cache format changes.

For T5h model-level diagnosis only, `KAPLUMBA_K4_32X64_4SG=1` may temporarily
select the already bit-exact 32x64/4SG route through the production eligibility
gate. It is lower precedence than the explicit baseline control, only applies
to K4/MCG/colmajor prefill, and must be removed with its test after collecting
the A/B evidence. It is not a shipping interface or default.

### Separate extraction from geometry

Use a bounded sequence, not an unmeasured bundle of changes:

1. **Control A:** current 128x64 generic K4 GEMM, forced through production.
2. **Control B:** 128x64 with literal K4/MCG extraction and two necessary ring
   words. Preserve geometry, KCHUNK, fragment order and finalizer. This isolates
   specialization; it may have a small or zero gain.
3. **Small tiles:** apply the same two-word decoder to the bounded geometries
   below. Compare each with A and B across every production projection shape.
4. **Word sharing:** only after exact small-tile measurements, replace each
   lane's previous-word load with a SIMD shuffle. Compare against the identical
   tile with two-word loads. Reject the shuffle if it loses to L1 caching.
5. **Tail pruning:** if 33–64 rows miss the budget, skip only wholly invalid
   8-row MMA fragments. Retain valid K work and all required group barriers.
6. **Single-pass 64-row tile:** T5f showed the 32-row grid repeats the packed
   K4 weight sweep at Q=33–51. Test a 64x64 tile over eight SIMD groups
   (4 row partitions × 2 output partitions), retaining the same full-K order,
   two-word decoder, and exact FP32 accumulation. Fuse T5g2's group-uniform
   invalid-row skips. This should turn those Q batches from two weight sweeps
   into one; measure whether the wider A staging and eight-group occupancy
   offset that saving. It is a forced-only candidate until exactness and
   weighted timing pass.
7. **Double-buffered K4 pipeline:** T5g3 shows that simply widening the tile
   does not remove enough cost. Test the 32x32/4SG geometry with ping-pong
   activation and weight stages. While one stage feeds the current MMA, decode
   the next K4 weight chunk and load its activation tile into the other stage;
   one end-of-chunk threadgroup barrier both releases the old stage and
   publishes the next. The fixed stages total 18,432 B (2×5,120 B B + 2×4,096 B
   A), above the documented 16 KiB occupancy cliff, so measure pipeline
   resources and complete-chain throughput first and retire immediately if
   occupancy or speed regresses. Preserve full-K order and exact K4/MCG
   conversion. No runtime fallback or default change.
8. **Half-size K chunk:** test the measured 32x64/4SG geometry with
   `KCHUNK=32`, four MMA steps, half-sized A/B staging, and two weight
   fragments per SIMD group instead of four. This doubles the number of
   stage/barrier cycles across K; the prior K3 128x64 result was −2%, so this
   is a short, isolated K4 check. Keep full K accumulation order, exact K4
   decoder and output mapping. Retire if weighted gain does not clear
   max(5%, A/A spread).
9. **Wider output tile for short batches:** test an off-by-default 32x128/8SG
   K4 tile at `KCHUNK=32`. A 64-wide K chunk would require 21,504 B of fixed
   threadgroup staging (17,408 B B-stage + 4,096 B A-stage), so it is excluded
   from the first probe. The 32-wide chunk requires 10,752 B (8,704 B B-stage
   + 2,048 B A-stage). The experiment asks whether halving the number of
   threadgroups across N and reusing transformed activations over a wider N
   tile offsets twice as many K-stage cycles and 256-thread groups. Preserve
   ascending K accumulation, exact K4 MCG conversion, and the existing
   input/finalize buffers. Probe Q=28/29 and 33/51, all eight manifest shapes,
   actual dispatch and fallbacks. Retire if exactness fails, resource limits
   are exceeded, or weighted speed does not clear `max(5%, A/A spread)`.
10. **Double KCHUNK on the winning tile:** test 32x64/4SG at KCHUNK=128. Its
    fixed B-stage is 18,432 B and A-stage 8,192 B, 26,624 B total. Compare the
    halved K-iteration/barrier count against the KCHUNK=64 winner. The device's
    maximum threadgroup memory and selected pipeline thread limit must be
    recorded before timing; compile/resource failure retires the candidate.
    Preserve the full ascending K/MMA order. Run exactness and weighted A/B/A
    at Q=28/29/33/51 over all eight projection shapes; retire below
    `max(5%, A/A spread)`.
11. **32-bit K4 state extraction:** clone the 32x64/4SG KCHUNK=64 candidate
    and replace `(ulong(w0) << 32 | w1) >> shift` state extraction with an
    equivalent 32-bit expression. For shifts 28/24/20, combine `w0 <<
    (32-shift)` with `w1 >> shift`; for shifts 16/12/8/4/0, use `w1 >> shift`;
    mask to 16 bits. First prove this identity against the generic EXL3
    extractor over seeded words and every state/lane, then compare actual GPU
    raw/final bits, offsets, tails and dispatch. Do not change MCG conversion or
    K accumulation order. Measure weighted A/B/A at Q=28/29/33/51 over all
    shapes; retire unless gain clears `max(5%, A/A spread)`.
12. **Paired K4 MCG conversion:** clone the 32x64/4SG KCHUNK=64 candidate and
    decode the two states `j` and `j+4` together. Apply the exact integer
    multiplier/mask to both, reinterpret as four half values, then add the low
    pair and high pair with one elementwise `half2` operation. Store the two
    results into the same K row at their existing output-column positions.
    First compare each output half bit with the scalar MCG conversion over all
    65,536 states and random state pairs; then compare raw/final GPU bits at all
    query boundaries, packed offsets and all model shapes. Measure weighted
    A/B/A at Q=28/29/33/51; retire unless gain clears `max(5%, A/A spread)`.

No change may split K across groups and sum partials. All groups own disjoint
output fragments and traverse the full K in baseline order. A full-size control
for specialization is a diagnostic variant, not another default to maintain.

### Bounded geometry experiment

Qtile/Ntile describe the output tile, not native matrix instruction dimensions;
all multiplies remain native 8x8x8 half-input, FP32-accumulator operations.
KCHUNK remains 64 to isolate the query work. Named accumulators avoid the
historical array-spill problem.

| Variant | Qtile x Ntile | SIMD groups; layout Q x N | Accumulators per group | Weight staging | Trellis lanes per thread/chunk |
|---|---|---|---:|---:|---:|
| A/B control | 128x64 | 8; 8x1 | 16 | 9216 B | 2 |
| C, preserve chain count | 32x64 | 2; 2x1 | 16 | 9216 B | 8 |
| D, redistribute work | 32x64 | 4; 2x2 | 8 | 9216 B | 4 |
| E, smaller N | 32x32 | 4; 2x2 | 4 | 5120 B | 2 |
| F, one weight sweep through Q64 | 64x64 | 8; 4x2 | 8 | 9216 B + 8192 B A | 2 |
| G, K-chunk overlap | 32x32 | 4; 2x2 | 4 | 2×(5120 B B + 4096 B A) | 2 |
| H, half K chunk | 32x64 | 4; 2x2 | 8 | 4608 B B + 2048 B A | 4 |

This compares independent-chain count, available groups and dequant work per
thread. Fewer accumulator registers do not prove faster execution: the repaired
native-MMA fixture was sensitive to chain count. More groups do not by
themselves prove useful occupancy. Inspect chosen-pipeline limits and measured
performance, especially on the N=2048/4096 projections. Do not launch all
research variants in production or add a per-turn tuning search.

For a further experiment at Q≤16, a 16x32/two-group tile is allowed only if
the first measurements show 32-row padding still matters. Do not add it merely
to complete a parameter sweep. For Q>32, first measure the 32-row two-tile
cost; then evaluate whole-8-row fragment pruning before adding more families.

### Exact decoding and tail safety

For K4, use the derivation in the evidence file: `j0=(lane+31)&31`, `j1=lane`,
`W=(word[j0]<<32)|word[j1]`, and state i from `(W>>(28-4*i))&0xffff`.
The generic third word and second window cannot contribute. Maintain the
existing MCG multiplier, bit interpretation, half addition, float conversion
and half staging exactly. Preserve all 16 bits of state; never mask to four
bits or treat EXL3 as affine int4. A shader test must independently compare
staged half bits and the actual kernel's results, not just a reimplementation
of the same decoder formula on the CPU.

Size B staging as `KCHUNK * (Ntile+8)` half elements. Do not repeat the prior
`Qtile*Ntile` underallocation. Full 8-row A fragments may read device memory
directly. A partial fragment must mask **each row's read**, using the verified
lane/fragment map or fixed zero-filled staging. Clamping only the fragment's
base row does not make its subsequent seven rows valid. Do not read old scratch
from an invalid row, write a padding row into raw output, or return some threads
before a barrier. Keep compiler math options and every valid output's sequence
of native K/8 MMA operations unchanged; geometry changes alone are expected,
but not assumed, to preserve raw FP32 bits.

### Validation before any default change

First freeze tokenizer-derived 15/20/25/30 content-token fixtures, exact rendered
IDs, multi-turn transcript and model/binary identities. Include a repeated
simple prompt and realistic mixed-text prompts; do not use text equality as a
substitute for generated-token and logit equality. A/A and A/B must begin with
the same resident KV contents, capacities, page residency and sampling seed.
Use only one loaded model; serialize variant arms and alternate order.

GPU exactness matrix for the future probe:

- Actual K4/MCG colmajor production entry point and all eight projection
  shapes from the manifest. Small correctly packed fixtures also compare
  against the independent EXL3 CPU reference.
- Q=2,3,7,8,9,15,16,17,23,24,25,27,30,31,32,33,39,40,41,47,48,63,64,
  plus Q=1,65,127,128,129 fallback controls and zero-query API behavior.
- Raw FP32 and finalized FP16 bit equality to A, not tolerance-only equality;
  distinct activation rows, random trellises, sparse/zero inputs, positive and
  negative zero, finite FP16 boundary values without deliberate overflow,
  positive/negative signs, row/column routing and packed-prefix/suffix guards.
  Classify nonfinite-input behavior explicitly; never loosen finite-input
  exactness after a mismatch.
- Valid nonzero packed offsets and buffer subregions; canaries in raw **and**
  final output, guard allocations and shader validation for reads. A write
  canary alone does not prove no out-of-range read.
  Give the legacy baseline explicitly initialized padding for its unconditional
  fragment reads, then test the new candidate separately against tight logical
  input bounds. Do not certify the new tail path by merely repeating the old
  baseline's invalid-row scratch reads.
- K3/MCG, K8 head, other codebooks, fractional rates, other layouts, disabled
  MMA, absent/limited pipelines and explicit fallback retain current selection.
  Invalid dimensions/offsets retain existing errors, with no partial encoding.
- Deliberate mutations: route both arms to A; corrupt lane-zero ring wrap;
  omit a live row beyond 16; address query tile 1 as tile 0; corrupt a weight
  after K≥32; overrun raw by one row. Each must produce a diagnosable failure
  at the actual entry point before claiming that part is covered. Revert
  mutations and rerun. Metal compilation errors must fail, never skip a test.

Measure after correctness passes: all eight shapes, complete transform/GEMM/
finalize chains, 10 interleaved pairs per shape/batch and A/A controls, rotating
packed buffers larger than cache under a bounded allocation. Test production
weights in one resident model before extrapolating synthetic data. Report
median/range/MAD, weights requested versus inferred physical DRAM bytes, and
the sum of `shape_count * chain_time`. Do not label bytes/time as measured DRAM
bandwidth without hardware counters. Warm pipelines outside the loop equally.

Only candidates beyond max(5%, A/A spread) advance. A weighted projection sum
above 260 ms is a clear budget warning, not grounds to change the absolute
target. An estimate below 260 ms permits a full-model A/B, not acceptance.
Measure unprofiled first-visible TTFT over at least ten turns **in each frozen
prompt-size/history bucket**; capture profile attribution in separate runs.
Check short resident history, 16k and near-32k resident history with room for
the new turn/generation. Record exact starting lengths instead of saying
32k while exceeding the configured limit. Existing pin/admission policies stay
in effect; forced-load data remains diagnostic.

Default eligibility requires R2/R5/R6/R8–R12 and K3/K8/decode/large-prefill
regression controls. It does not assert completion of the separate long-decode
R3/R4 gates. Preserve a baseline switch for reproducible diagnosis. Do not
declare 100% completion because one short fixture is below 300 ms.

### References, risks and fallbacks specific to T5

Read the citations and limits in `evidence/prefill-feasibility.md`. The durable
omlx 32x32 geometry is useful; its K-partitioned variant changes reduction
order and cannot be copied. Apple M5 tensor guidance is not an M4 accelerator.

The hard cases are Q>32 and long-history attention, not just the original
27-row profile. A 48-row turn needs 10.81 TFLOP/s for a 260 ms linear budget
even with no query padding. This exceeds the repaired historical fixture's
observed rate; that fixture is not an impossibility proof, and 300 ms is not
yet justified for this case. Measure before predicting. If attention becomes
the next bottleneck, identify its selected route and preserve online-softmax
order before proposing another exact change; do not bundle a new attention
kernel into this projection experiment.

If smaller tiles lose due to insufficient chains/groups, record their negative
results and retain A. If word sharing loses, retain the two-word decoder. If
all bounded candidates miss, keep T5 open and extend research with a new
measured hypothesis. A forced-only scalar-FMA feasibility candidate is allowed
under T5g12's exactness gate; lower precision, off-clock input prefill, private
driver knobs and relaxed acceptance criteria remain excluded.

### T5g10 — 32x128/8SG at KCHUNK64

The 32x128 output tile halves the x-grid versus 32x64, potentially reducing
threadgroup scheduling while reusing each activation tile across more output
columns. T5g6 used KCHUNK32 and was 3.76–6.17% slower; T5g7 used KCHUNK128,
consumed 26,624 B static threadgroup memory, and was 33.43–72.67% slower. The
intermediate KCHUNK64 setting has not been measured. Its expected stage sizes
are bounded by `64 * (128 + 8) * 2 + 32 * 64 * 2 = 21,504 B`, below the M4
32,768 B limit, but pipeline-reported memory and register behavior must decide
whether it is viable. Keep this off by default. Preserve ascending K and full
per-output accumulators; do not split K or reassociate reductions. Fail on
pipeline compilation or resource limits. Require exactness, failure injection,
and a warmed weighted A/B/A probe at Q=28,29,33,51. Retire below the existing
5%/A-A usefulness gate. It does not by itself prove <300 ms chat TTFT.

### T5g11 — Cancelled before implementation

The user redirected work away from further KCHUNK/tile-shape splitting before
implementation. No KCHUNK48 code, test, or measurement was performed. This
candidate is closed; use a different class of optimization for subsequent
work.

### T5g12 — Retired K4 MRHS after speed gate

The forced-only one-output/32-row scalar-FMA candidate passed exact raw and
finalized output bits on selected boundary and projection shapes, including
packed offsets. Its fail-first weight mutation failed as expected. A ten-pair
GPU-timestamped A/B/A probe at Q=28, K=5,376, N=4,096 measured -35.0% median
gain against 7.2% median A/A variation. Retire and remove it without a
shape-weighted or model run. The exactness/sabotage/speed evidence is in
`evidence/k4-mrhs-results.md`; this result does not close the <300 ms goal.

### T5g13 — Direct activation loads for 64x64/8SG K4

T5g3's 64x64/8SG kernel stages a fixed 8 KiB A tile in addition to its 9 KiB
weight stage, putting threadgroup use above the measured 16 KiB occupancy
cliff. Each SIMD group consumes only its own A fragments once. Add a
forced-only clone that loads those same 8x8 activation fragments directly
from the already transformed input buffer, removing A staging and its copy
barrier while retaining the original weight stage, K order, MMA sequence,
tail guards and output stores. The candidate uses no new buffer or
context-sized memory. First test exact raw/final equality at query boundaries
and all model shapes, including Q=33 and Q=51. Inject a wrong activation row
stride and prove the comparison fails, then restore. Measure ten interleaved
GPU-timestamped A/B/A samples against T5g3 at Q=33,34,39,43,51; retire unless
gain exceeds max(5%, A/A spread). No model load or default change in this task.

### T5g14 — Direct activation loads for 32x64/4SG K4

The short Q=28/29 baseline route is 32x64/4SG. Its kernel stages a fixed
32x64 half activation tile (4 KiB) even though every SIMD group consumes its
assigned A fragments once. Add a forced-only clone loading the same 8x8
fragments directly from the already transformed input buffer. Keep the staged
K4 weights and all arithmetic/order/output mapping unchanged. Validate raw
FP32/final FP16 bits, query tails, all eight projection shapes, offsets and
dispatch identity; sabotage row stride and require a diagnosable failure. Run
ten interleaved GPU-timestamped A/B/A samples at Q=28 and 29 on fixed fixtures.
Retire unless checkpoint-weighted gain is greater than max(5%, A/A spread).
The system must satisfy the normal synthetic GPU gate; do not load the model.

### T5g15 — Check the qualified 64-row Direct-A route at short Q

T5g13 qualified the exact 64x64/8SG Direct-A kernel only for Q=33–51. Test that
same already-built route at Q=28/29 against the current 32x64/4SG K4 tile. The
goal is to learn whether its one-pass weight handling helps even when only part
of its row capacity is occupied. Add a separate fixed-fixture weighted probe;
do not alter either kernel or production routing. Use ten interleaved
GPU-timestamped A/B/A samples for each shape and Q, with dispatch identity and
exact output bits. Keep the result only if gain exceeds max(5%, A/A spread).

### T5g17 — Revalidate weighted probes with cache-distinct weights

The existing synthetic weighted probes reuse one packed buffer for all ten
A/B/A pairs. The checkpoint instead has hundreds of distinct tensors and
14.6 GB of packed weights, so a repeatedly reused fixture can be cache-hot and
overstate model-level speed. Rework the Direct-A weighted probes so each timed
sample gets newly generated, shape-identical packed weights; keep the same
input, Q, multiplicity, output work, and GPU timestamps. Use distinct weights
for A, B and A in each pair so the candidate cannot inherit the baseline's
weight cache. Re-run Q=28/29 against 32x64/4SG and Q=33/34/39/43/51 against the
64x64 tail kernel. Report every Q and shape-level A/A spread. This remains a
synthetic cache-distinct result, not full-model bandwidth/TTFT acceptance.

### T5g18 — Recheck 32x64 Direct-A with cache-distinct weights

T5g14's original repeated-fixture result was inconclusive: one run narrowly
passed and its repeat fell inside A/A noise. Recreate the forced-only 32x64/4SG
Direct-A clone and rerun the short batch test using T5g17's unique packed
weights per timed arm. Require bitwise raw/final equality at Q=28/29 and all
eight shapes, actual variant identity, and a fail-first row-stride mutation.
Use ten GPU-timestamped A/B/A samples per shape/Q and checkpoint weighting.
Delete the code if gain does not exceed max(5%, weighted A/A spread). No model
load or default change.

### T5g19 — Cache-distinct comparison of 32x64/4SG against K4 baseline

T5f found a large 32x64/4SG gain against K4 128x64 using two rotating weight
regions. T5g17 showed that reusing one packed buffer can materially change
absolute timings. Revalidate the 32x64 route directly against K4 128x64 with
new packed weights for every A/B/A arm. Cover Q=28/29/33/34/39/43/51 and all
eight projection shapes with checkpoint multiplicity. Assert actual variant
identity. Add exact raw/final comparisons at Q=28/29 for every shape if not
already covered. Keep the route as a useful candidate only if each target batch
clears max(5%, weighted A/A spread). This remains synthetic and forced-only;
full-model acceptance remains T5h/T5i.

### T5g21 — Q36 one-tile 64x64 comparison

The R2 content-token fixtures can render above 32 rows. At Q36 the current
32x64/4SG candidate launches two query tiles; the already exact 64x64/8SG
Direct-A candidate can launch one. Its Q28/29 result was slower than 32x64,
so test only the Q36 case against the 32x64 route before adding it to the
temporary model selector. Use unique packed weights for every A/B/A arm,
checkpoint-weight all eight projection shapes, retain exact raw/final bits and
actual dispatch checks, and require gain greater than max(5%, weighted A/A
spread). No model load or default change belongs to this task.

### T5g22 — Q36 48x64/6SG Direct-A experiment

Add a forced-only K4/MCG column-major 48-query x 64-output tile using six
SIMD-groups. Three SIMD-groups cover the 48 query rows and two output halves
cover the 64 columns, so each group owns one 16-row x 32-column half while
activation fragments are loaded directly from the transformed input. Keep the
existing two-word K4 decode, fixed 64-wide K staging, FP16 operands, FP32
accumulators, K-chunk accumulation order, finalizer contract, and row guards.
The candidate must use fixed-size threadgroup storage only; it must not add a
context-sized buffer or decoded-weight cache.

Register the pipeline and forced variant in the existing variant funnel, but
do not add an environment selector or change automatic/default dispatch. At
rendered Q=36, compare the candidate only with the exact 64x64/8SG Direct-A
route using the existing eight checkpoint projection shapes and multiplicities.
Require actual dispatch identity, raw FP32 and finalized FP16 bit equality, and
a deliberate activation row-stride sabotage that fails before restoration. Time
at least ten cache-distinct, interleaved A/B/A pairs per shape, with new packed
weights for every arm. If repeated ten-pair measurements straddle the 5% gate,
expand to thirty pairs per shape before deciding. Retain the experiment only if
weighted gain exceeds max(5%, weighted A/A spread). If the gate fails, remove the candidate kernel,
pipeline, variant, tests, and evidence rather than leaving a disabled
experiment behind. No model load or TTFT claim is part of this task.

### T5g24 — Select the short K4 tile for interactive CLI chat

`KAPLUMBA_K4_32X64_4SG` is already registered in the production K4
eligibility gate. `env_flag` caches its first read, so the CLI must set it
after explicit/implicit chat mode is resolved and before model construction or
any kernel dispatch. Only set it for `arguments.chat`, and leave an existing
`KAPLUMBA_K4_SMALL_PREFILL` baseline override in place; that switch has higher
selection precedence. This avoids changing one-shot CLI and server traffic.

Keep the change in `crates/cli/src/main.rs`: add a startup helper plus a unit
test for chat-only activation and explicit-baseline precedence. Existing kernel
tests prove eligibility, actual variant identity, and exact raw/final bits at
Q14–64. Run the default `--chat` command through `scripts/gpuq try` and verify
the candidate answer remains coherent. The formal <300 ms and multi-history
acceptance remains T5h; this task does not close it.

### T5g25 — Reject the 16-row K4 first-turn tile

The forced-only 16x32/two-SIMD-group experiment preserved raw and final output
bits and dispatched the intended variant, but lost to 32x64/4SG at both Q14
and Q16. Remove the candidate kernel, pipeline, variant, and probe; retain raw
timings and fail-first evidence under `evidence/k4-16x32-*`. Do not route chat
through it. This negative kernel result does not close the separate 300 ms
end-to-end TTFT requirement.

### T5g26 — Evaluate a wider 16-row tile

The 16x32/two-group tile retained exactness but lost at Q14 and Q16. Test a
16x64/four-group geometry to retain Q14's smaller row padding while matching
the production route's 64-column output span. Reuse the K4 decoder, complete
K loop and MCG/FP32 accumulation sequence; only the work distribution and
fixed staging geometry may differ. Force it only through the production
selector. Compare with 32x64/4SG on Q14/Q16, all eight projection shapes, with
ten interleaved A/B/A samples, rotating identical packed-weight buffers,
dispatch assertions and raw/final bit comparisons. A candidate that misses
`max(5%, weighted A/A spread)` at either Q is removed with evidence preserved.
No model load or default change is part of this experiment; a synthetic win
would only justify a later full-chat A/B.

### T5g27 — Reject 16x128 output reuse

The corrected forced-only 16x128/eight-group tile matched 16x64/4SG bitwise
at Q14/Q16 on all eight projection shapes with packed offset and guard words.
The first exactness run caught a K-stage indexing error: the tile iterated
eight K fragments where a 64-wide K chunk has four. After correcting the loop,
the exactness matrix passed. Two weighted synthetic A/B/A runs then measured
the candidate 3.1–3.6% slower at both Q values, so remove its kernel, pipeline,
selector and test. Retain raw timing and failure evidence under
`evidence/k4-16x128-*`. No model was loaded and no default changed.

### T5g28 — Reject KCHUNK128 on the 16x64 tile

The forced-only 16x64/KCHUNK128 candidate was exact at Q14/Q16 across all eight
projection shapes with packed offset and guard words; Q17 fell back. The
dispatch-identity fail-first mutation failed with observed variant 14 versus
expected 15. Its 22,528 B static staging compiled, but the two weighted
synthetic A/B/A runs measured it 65–76% slower than KCHUNK64. Remove the
kernel, pipeline, selector and tests; preserve timing and failure evidence in
`evidence/k4-16x64-k128-*`. No model was loaded and no default changed.

### T5g29 — Measure 16x64 at ordinary rendered query sizes

The candidate kernel masks tail rows and grids query blocks in 16-row units,
but its host selector currently limits it to Q≤16. Widen only the forced
variant's eligibility to Q≤32, leaving automatic selection unchanged. Extend
the production-entry exactness and weighted hot-protocol A/B/A probe to Q24,
Q28 and Q32, using the same eight checkpoint shapes, rotating packed buffers,
raw/final bit checks and dispatch assertions as T5g26. Reject/keep the
forced-only candidate by the `max(5%, weighted A/A)` gate at every Q. This
does not authorize default routing or claim full-model TTFT.

### T5g30 — Test register-resident K4 weight fragments

Add a separate forced-only 32x64/4SG K4 candidate. For each matrix-fragment
lane, derive the K4 state lane from the fragment's K and N coordinates, obtain
the existing trellis words via SIMD shuffles, apply the existing MCG bit
conversion, and assign the resulting half values to `simdgroup_half8x8`'s
`thread_elements`. Remove only the candidate's decoded-weight threadgroup
tile; retain the current A activation stage, K loop, fragment count, multiply
order and output mapping. Compare Q24/Q28/Q32 with the existing 32x64/4SG route
using production `encode_gemm`, all eight checkpoint shapes, rotating weights,
exact raw/final bits and A/B/A timing. The reference
`reference/omlx/omlx/custom_kernels/glm_moe_dsa/csrc/kernels/mma_dsa_indexer_score.h`
demonstrates per-lane matrix-fragment construction via `thread_elements`; it
does not establish performance for EXL3 and is not copied as a kernel.
Reject and remove the candidate if exactness fails or measured gain does not
clear `max(5%, weighted A/A)` twice at every Q. No model run/default change.
Result: exactness passed, but the candidate lost 5.8–9.3% at all three queries
in both runs. The code and tests were removed; evidence is in
`evidence/k4-register-b-results.md`.

### T5g31 — Measure existing tail-skip route at Q24

The exact 32x64/4SG tail-skip kernel can avoid its second 8-row activation
fragment when Q=24, while Q28/Q32 have no wholly invalid 8-row fragment. Use
the existing production-entry route and test only Q24 against 32x64/4SG, across
the eight checkpoint shapes with rotating packed buffers, ten A/B/A samples per
shape and exact raw/final checks. Repeat the weighted run once. Keep it
forced-only unless both runs clear `max(5%, weighted A/A)`. No model or default
change. Result: the tail-skip route lost 3.2–3.3% in both runs, so the
temporary probe was removed; see `evidence/k4-tail-skip-q24.md`.

### T5g32 — Evaluate a 24-row K4 tile

At Q24, the current 32-row tile executes eight padded rows. Test a separate
24x64/6SG tile: map three 8-row query fragments across three SIMD-group rows
and divide the 64 output columns across two SIMD-group columns. Keep the full
K4 decode and FP32 accumulation sequence, plus existing activation/weight
staging and finalizer. Validate production dispatch and exact raw/final output
bits at Q24 across eight checkpoint shapes and offset/guard cases, then run
two weighted rotating-buffer A/B/A sweeps. Remove if it misses
`max(5%, weighted A/A)`; automatic selection remains unchanged.
Result: exactness passed across all eight shapes; two weighted runs gained
13.846% and 14.018% (A/A 4.791% and 3.771%). Keep the candidate forced-only;
no model-level TTFT is proven. Evidence: `evidence/k4-24x64-q24.md`.

### T5g33 — Measure 48x64 Direct-A on frozen rendered queries

The frozen 15/20/25/30 content-token fixtures render to Q28/33/38/43 without
system text and Q36/41/46/51 with system text; next-turn deltas are Q29/34/39/44.
The existing exact 48x64/6SG Direct-A tile may beat 64x64/8SG Direct-A by
avoiding padded rows while retaining one packed-weight sweep. Compare Q33/Q34/
Q36/Q38/Q39/Q41/Q43/Q44/Q46 on the checkpoint shapes, with rotating packed
buffers and two A/B/A runs at each Q. At Q51, assert the 48-row route falls
back. Preserve exact raw/final output checks and fail-first dispatch coverage.
No default change/model load; reject any Q that misses `max(5%, weighted A/A)`.

Outcome: no tested Q passed the threshold in both independent runs. Keep the
route unpromoted; see `implementation_notes.md` T5g33 and the raw evidence
files. Its synthetic projection chain remains far above the 300 ms target.

### T5g34 — Evaluate 16x64/8SG accumulation distribution

T5g26's exact 16x64/4SG route reduced the weighted Q14 projection chain to
389.890 ms. That remains above the <300 ms TTFT budget before non-GEMM work, so
evaluate a forced-only 16x64/8SG layout. Split each 64-column tile into eight
8-column SIMD-group outputs, each computing two 8-row query fragments. This
reduces per-group accumulators while doubling groups; keep output geometry,
KCHUNK64, K ordering, K4 extraction, FP16 operands, FP32 accumulation, and
finalization unchanged. First prove raw/final exactness across all eight shapes,
query tails, packed offsets and bounds; then measure Q14/Q16 with rotating
weights and two weighted A/B/A runs. Do not add automatic routing. Keep only if
both Q values exceed `max(5%, weighted A/A spread)` in both runs. Since the
existing 16x64/4SG synthetic chain remains above target, a successful candidate
still requires later end-to-end T5h proof.

### T5g35 — Evaluate KCHUNK32 on the 16x64/8SG route

T5g34's Q16 projection chain is 307–318 ms. Reuse the same eight-group
16x64 layout with KCHUNK32 to test lower fixed shared-memory staging against
the extra barriers and trellis-prefetch iterations. Preserve ascending K
accumulation order and every operand/conversion bit. Require exact raw/final
outputs at Q14/Q16 across all checkpoint shapes with packed offset/guards and
tail rows, then two rotating-buffer weighted A/B/A runs against 16x64/8SG
KCHUNK64. Keep forced-only only if both Q values pass `max(5%, weighted A/A
spread)` in both runs. No default routing or model load.

Outcome: KCHUNK32 lost 5.3% at Q14 in both runs and 2.7–7.3% at Q16. The
experimental kernel and dispatch were removed; retain KCHUNK64. See T5g35 in
`implementation_notes.md` and its evidence files.

### T5g36 — Evaluate a 24x64/8SG exact-row tile

The real first-turn rendered batch commonly reaches Q24–Q28. T5g32's exact
24x64/6SG tile cut the Q24 weighted projection chain to 510–522 ms. Rebalance
the same exact-row tile across eight SIMD groups, each owning one 8-column
fragment and three 8-row query fragments. Keep the K4 decode, KCHUNK64, ascending
K accumulation, FP16 operands, FP32 accumulators, output map, and fixed staging.
Compare against the existing 24x64/6SG route at Q24. Exactness includes packed
offset/guards and output bounds; performance requires two weighted rotating
buffer A/B/A runs and `max(5%, weighted A/A spread)`. Forced-only; no model load
or default change.

Outcome: the 8SG route did not beat the existing 6SG tile beyond A/A noise and
was removed. Keep the 6SG Q24 route; see T5g36 notes and evidence.

### T5g37 — Recheck the 64x64 tail route at Q24

The exact 64x64/8SG tail kernel uses one K4 weight sweep and skips SIMD-group
row fragments with no live queries. At Q24 it has three live 8-row fragments
per output half, matching the 24-row work of the 24x64/6SG route while avoiding
an extra A staging buffer. Compare the existing variant 10 against 24x64/6SG
at Q24 over all checkpoint shapes. Keep arithmetic/dispatch exactness, packed
offset/guards, output bounds, rotating weights and two weighted ten-sample
A/B/A runs. Require `max(5%, weighted A/A spread)`; no model load/default
change.

Outcome: variant 10 lost about 70% at Q24 and was not retained for this query
size. Its Q24 bit-exactness coverage remains; see T5g37 evidence.

### T5g38 — Evaluate Direct-A on the exact 24x64/6SG tile

The current exact Q24 tile stages 24x64 FP16 activations into threadgroup
memory. Add a forced-only clone that loads each 8-row fragment directly from
the existing transformed input, reusing the Direct-A pattern already present
in exact K4 kernels. Keep the six-group 3-row-by-2-column ownership, KCHUNK64,
K4 extraction, FP16 operands, FP32 accumulation order, B staging and output
map. Compare with 24x64/6SG at Q24. Prove raw/final exactness, offset/guards,
output bounds and fail-first dispatch; then use two weighted rotating-buffer
ten-sample A/B/A runs. Require `max(5%, weighted A/A spread)`. No new buffers,
default routing or model load.

Outcome: the Direct-A variant passed exactness and both noise-adjusted speed
runs (+8.6–9.0%). Keep it forced-only; its projection chain remains about
483 ms and does not prove sub-300 ms TTFT. See T5g38 evidence.

### T5g39 — Evaluate KCHUNK128 on Q24 Direct-A

Test a forced-only clone of T5g38 with KCHUNK128. Direct-A removes activation
staging, so the doubled B stage is about 18 KiB fixed; fewer K-loop
barriers could help this shape even though KCHUNK128 lost on 16x64/4SG in
T5g28. Preserve ascending K accumulation, K4 decode, FP16 operands, FP32
accumulators and output mapping. Prove Q24 exactness and output bounds over all
shapes with packed offset/guards, then two weighted rotating-buffer A/B/A runs
against T5g38. Keep only if gain exceeds `max(5%, weighted A/A spread)` in both
runs. No default routing/model load.

Outcome: exactness passed, but weighted speed regressed 6.165% and 3.406%
with A/A spreads of 4.030% and 7.036%. Remove the KCHUNK128 candidate; retain
T5g38's KCHUNK64 Direct-A path. Full tile suite after cleanup: 18 passed,
12 ignored. Evidence: `evidence/k4-24x64-direct-a-k128-{fail-first,run1,
run2,clean-suite}.log`.

### T5g23 — Hot-protocol short-query sweep

The existing T5f hot probe is the closest synthetic protocol to the model
profile; its two rotating packed-weight regions produce 0.28% weighted A/A
spread, and its 128x64 baseline is within 7.1% of the forced full-model
projection profile. The later cache-distinct probe is useful for cross-buffer
robustness but is about 4x slower than the hot probe at the same Q, so it must
not be combined arithmetically with T5f. A dense FP16 MMA control would use four
times the packed weight bytes and change the memory regime; do not use it as the
next decision test.

Restore the hot-protocol probe and measure exact existing K4 variants on all
eight projection shapes at Q=14,16,20,24,26,28,29,32,33,36,48,49,64. Q=14 is
the first-turn row count observed in the actual `--chat` smoke run. Retain two
rotating, fixed packed-weight buffers per shape and run interleaved A/B/A with
ten samples and A/A controls. Compare 32x64/4SG with 128x64 at Q≤32; at Q≥33,
compare 32x64/4SG and 64x64/8SG Direct-A, retaining 128x64 as a control at the
tile boundaries. Report per-shape medians, range, MAD, checkpoint-weighted
totals, actual computed rows, and the model-like versus cache-distinct timing
difference. Do not call the residual a measured fixed cost unless a fit across
multiple tile counts supports that interpretation. No model load, new kernel,
default dispatch change, or TTFT acceptance claim belongs to this task.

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
| R2 TTFT | T2, T5a–T5i |
| R3 flat long-context decode | T1, T1c, T1d, T3, T4, T6 |
| R4 short 15.8 rate | T1c, T4, T6 |
| R5 exactness | T3, T5b–T5e, T5g1–T5g10, T5g12–T5g13, T5h–T5i, T6 |
| R6 paging | T1, T4, T6 |
| R7 root-cause attribution | T1–T3 |
| R8 full rendered workload | T5a, T5h |
| R9 actual K4 dispatch/exactness | T5b–T5e, T5g1–T5g10, T5i |
| R10 bounded memory/overhead | T5c–T5f, T5g10, T5g13, T5h–T5i |
| R11 qualification before default | T5f, T5h–T5i |
| R12 feasibility without target waiver | T5r, T5f, T5h, T6 |
| R13 alternative algorithm feasibility | T5g12 |
| R14 direct-A K4 tile feasibility | T5g13 |
| R20 temporary model A/B control | T5g20, T5h |
| R21 Q36 one-tile comparison | T5g21 |
| R22 Q36 48-row tile feasibility | T5g22 |
| R23 hot-protocol short-query feasibility | T5g23 |
| R24 interactive chat short-K4 route | T5g24 |
| R25 16-row K4 first-turn tile | T5g25 |
| R26 16-row K4 ordinary-turn query sizes | T5g29 |

### T5g42 — Compare the qualified 16x64/8SG short tile with chat's current route

T5g34 qualified forced-only variant 17 (16x64/8SG) against 16x64/4SG at Q14
and Q16, but chat currently selects T5g24's 32x64/4SG variant 7. Compare
variant 17 directly with variant 7 under the existing hot weighted protocol,
with two packed weight buffers and ten interleaved A/B/A samples on all eight
projection shapes. Preserve K4/MCG, exact output, and explicit dispatch checks.
Require at least 5% gain beyond weighted A/A in both independent runs at both
Q values. If it passes, retain only as forced-only pending a safe end-to-end
model test; if it fails, remove the probe. No default routing change or model
load under unsafe memory conditions.

### T5g43 — Test KCHUNK128 on the qualified 16x64/8SG tile

T5g42's 16x64/8SG route is exact and materially faster than chat's current
route, but its projection chain is 310–417 ms. Test whether doubling KCHUNK from
64 to 128 reduces loop/barrier and prefetch overhead enough to push both Q14
and Q16 below 300 ms. The 8SG layout halves per-group accumulator count versus
the already-tested 16x64/4SG KCHUNK128 kernel, so its known spill regression
may not transfer. Add a forced-only clone; keep K accumulation order, K4/MCG
conversion, FP16 operands, FP32 accumulators and output mapping bit-exact. First
prove raw/final output equality and tails/offsets, then run two weighted
interleaved A/B/A trials against the qualified KCHUNK64 16x64/8SG route. Advance
only if both runs clear max(5%, A/A spread) and both Q projection totals are
below 300 ms. Otherwise remove the candidate. No model load/default change.

### T5g44 — Remove activation staging from the 16x64/8SG short tile

T5g42's 16x64/8SG route is the best measured short-query candidate. Test a
forced-only Direct-A clone that removes its fixed 16x64 activation threadgroup
stage and copy barrier, loading the same two 8x8 activation fragments directly
from transformed input for each K step. Keep the 9 KiB decoded B stage, exact
K4/MCG conversion, FP16 operands, FP32 accumulation order, row mapping and
output stores unchanged. First prove raw/final bits, offsets, row guards, and
fail-first dispatch for Q14/Q16 over all eight shapes; then two weighted
interleaved A/B/A trials versus variant 17. Advance only when every run clears
max(5%, A/A) and both weighted Q projection totals are below 300 ms. Otherwise
remove the candidate. No model load/default change.

### T5g45 — Test a compact 64-half B staging stride on the short tile

The qualified 16x64/8SG kernel uses BSTRIDE72 (9,216 bytes of decoded-weight
staging), although the logical width is 64 halves. Test a forced-only clone with
BSTRIDE64 (8,192 bytes) to see whether the smaller threadgroup footprint
improves occupancy enough to outweigh any bank-conflict cost. All element
values, K4 decode, MMA ordering and output mapping remain bit-identical; only
staging addresses/row stride change. Prove exact outputs and guards at Q14/Q16
across all eight shapes, fail-first dispatch, then two weighted A/B/A trials
against variant 17. Advance only if both runs clear max(5%, A/A) and both Q
projection totals are below 300 ms; otherwise remove it. No model load/default
change.

### T5g46 — Test 16x128/16SG short-query layout

T5g42's 16x64/8SG route is the best exact short-query tile but remains above
300 ms at Q14. Test a forced-only 16x128 tile using 16 SIMD groups, one 8x8
output fragment per group, and two accumulator fragments per group. Unlike
T5g27's 16x128/8SG kernel, this keeps per-group accumulator count at two while
doubling output columns per threadgroup. All model N dimensions are divisible
by 128. Preserve KCHUNK64, K4/MCG conversion, FP16 operands, FP32 accumulation
order and output bounds. Prove exact raw/final bits at Q14/Q16 across all eight
shapes with offset/guards and fail-first dispatch; then two weighted A/B/A runs
against variant 17. Advance only if every run clears max(5%, A/A) and both Q
projection totals are <300 ms. Otherwise remove it. No model load/default
change.

### T5g47 — Test 80-half padded B staging on the short tile

T5g45 showed that BSTRIDE64 only gives an inconsistent small win and worsens
bank layout. Test BSTRIDE80 to increase row-bank rotation while keeping the
same logical 64-half data. It costs 1 KiB more staging than current BSTRIDE72;
measure whether conflict reduction repays that footprint. Clone the qualified
16x64/8SG KCHUNK64 kernel, change only BSTRIDE, and preserve decode/MMA/output
order. Prove exactness and guards Q14/Q16 across all eight shapes, fail-first
dispatch, then two weighted A/B/A runs against variant17. Keep only if every
run clears max(5%, A/A) and both query totals are <300 ms. No model/default
change.

### T5g48 — Test packed ushort-pair trellis loads

The shared `trellis_word` helper forms each 32-bit word with two scalar ushort
loads. Test a forced-only 16x64/8SG clone that reads the same adjacent ushort
pair through Metal's packed two-ushort vector type, then reconstructs the same
uint bits. The packed type must be alignment-safe at 2-byte addresses: checkpoint
tensors can begin at offset 2 mod 4, so do not cast to `uint*`. Preserve K4
state extraction, conversion, staging and MMA order. Test nonzero offsets of
2 and 32 bytes with guard words, exact raw/final outputs at Q14/Q16 across all
eight shapes, and fail-first dispatch. Then run two weighted A/B/A trials
against variant17. Keep only if every run clears max(5%, A/A) and both Q totals
are <300 ms. No model load/default change.

### T5g53 — Interactive-terminal A/B of exact 16x64/8SG route

The current `--chat` route is exact 32x64/4SG. TTY phase traces show 786–839 ms
prefill at 15–16 rendered rows, while the kernel profile attributes ~486 ms to
linear projections and ~1.3 ms to attention. Existing T5g42 probes show the
exact 16x64/8SG route reduces weighted Q14/Q16 projection time by ~35% versus
the chat route. Add an explicit off-by-default `KAPLUMBA_K4_16X64_8SG=1`
selector, preserving `KAPLUMBA_K4_SMALL_PREFILL` as the baseline override and
all current K4 eligibility/fallback checks. It is eligible only for chat
prefills of at most 16 rows; other row counts use the current chat route. Keep
the normal default unchanged during the experiment.

T5g53 adds and tests only the explicit route selector; it does not load the
model or change default dispatch. T5g54 uses that selector for the full-model
TTY A/B. Record binary/model identity, rendered row counts, full phase traces,
and memory/swap state. The candidate advances only if at least 10 TTY samples
have median TTFT ≤400 ms, maximum ≤450 ms, and exact model logits/token IDs
match. If it misses, retain the
route only as an experiment while testing another measured optimization; do
not claim success or change the default.

### T5g54 — Full-model TTY qualification of the 16x64/8SG route

Build the release CLI and use the same interactive-terminal prompts for
baseline and `KAPLUMBA_K4_16X64_8SG=1` candidate runs. Keep the baseline route
as the chat default. Capture at least 10 samples per route, unprofiled TTFT and
decode values, plus separate opt-in phase profiles. Confirm model identity,
rendered row counts, output token identity, and normal system telemetry. Forced
load remains diagnostic and cannot qualify the target. Promote the candidate
only in a separate task if candidate median TTFT is ≤400 ms, maximum is
≤450 ms, and exact model outputs match; otherwise continue research with the
measured profile.

### T5g55 — SIMD-group row transforms for K4 prefill

The K4 `encode_gemm` path dispatches `linear_input_rows` and
`linear_finalize_rows` around every MMA projection. Both kernels execute a
128-value butterfly in one thread; `linear.metal` already contains SIMD-group
implementations (`linear_input_transform` and `linear_finalize_simd`) that
distribute the same four values per lane and use shuffle-based butterflies.
T5g55 first confirms exact operation order, then adds query-row-aware variants
behind an off-by-default K4 selector. For each gid, derive query and 128-value
block independently: activation signs remain indexed within the feature block;
output signs remain indexed within the output block. Use fixed one-row SIMD
groups and existing transformed/raw/output buffers. Do not alter the GEMM,
K4 extraction, accumulation, or arithmetic precision.

Verification is exact raw FP32 and finalized FP16 bits for Q=1/7/14/15/16/17/31/32,
all eight projection shapes, nonzero offsets and canaries; actual production
dispatch and fallback identity; mutations to query stride, sign base, and
shuffle lane must each fail. Then run cache-distinct weighted A/B/A projection
trials against the existing exact transform path. Retire the arm if it does not
clear max(5%, A/A spread). Only after that gate may TTY TTFT trials run. No
default change until the 10-sample median/max, exact-logit, and regression gates
pass.
