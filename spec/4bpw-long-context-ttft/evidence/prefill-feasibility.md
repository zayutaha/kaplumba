# Exact K4 short-turn prefill: research and feasibility

Date: 2026-10-21. Status: specification research; no new kernel or dispatch
implemented. Research uses existing logs, source, checkpoint metadata, primary
references, and read-only arithmetic. No model was loaded for this revision.

## Decision

The strongest candidate is a small-query native 8x8-MMA kernel specialized for
the existing K4/MCG column-major weights. Preserve the K sum; change which
independent output fragments each SIMD group owns. Qualify K4 extraction,
geometry, and optional word sharing independently.

This is worth an isolated prototype after implementation is authorized. It is
not yet justified as a production default or a demonstrated sub-300 ms fix.
The 33–64 rendered-row range is materially harder than the 24–27 row diagnostic.

## Evidence already measured

`forced-ttft-10turns.log` records ten turns with 24–26 complete prefill rows:

- TTFT values, integer CLI rounding: 1417, 1425, 1428, 1434, 1436, 1422,
  1426, 1451, 1429, 1461 ms. Median 1428.5 ms, maximum 1461 ms.
- Median prefill phase 1428.415 ms; setup 0.08–0.34 ms, first selection
  0.12–0.14 ms, detokenization approximately 0.01 ms, callback approximately
  0.01–0.02 ms. These are forced-load diagnostics, not acceptance runs.
- The 13.34–15.55 tok/s values are decode measurements on very short replies.
  They are neither prefill rates nor evidence for the 31/200 decode target.

`forced-prefill-profile.log`, actual 27-row prompt, reports:

| Projection | GPU ms across all layers |
|---|---:|
| down | 359.834 |
| up | 291.098 |
| gate | 290.991 |
| O | 163.786 |
| Q | 151.311 |
| K | 73.570 |
| V | 66.146 |
| **Projection sum** | **1396.736** |

GPU own time is 1412.858 ms, measured GPU span 1428.236 ms, and first-visible
TTFT 1433.47 ms. Attention is only 2.202 ms here. Projection sum is 97.44% of
this TTFT; the remaining 36.734 ms includes other kernels, submission/gaps,
and profiling effects. The two-row warmup has nearly the same projection cost.
The profile is attribution evidence only: instrumentation can alter scheduling.

## What the earlier 3 bpw fix actually achieved

Read `spec/small-batch-prefill-mrhs/spec.md:55` and
`implementation_notes.md:106`, not just its original goal. Its interleaved
historical results were:

| Rendered rows | 3 bpw MRHS TTFT |
|---:|---:|
| 14 | 313.2 ms |
| 20 | 405.9 ms |
| 22 | 453.4 ms |
| 31 | 591.6 ms |

Its original absolute target was amended to a relative 2.5x speedup. That
amendment does not apply here: 313 ms fails this user's requirement.

Useful lessons:

- MRHS is a scalar-FMA implementation. More rows increase arithmetic/register
  cost; the m32 register bucket was slower than several m8 passes.
- Splitting rows across SIMD groups while retaining disjoint K partitions was
  incorrect: each row received only part of its dot product. Repeating full K
  per group was correct but slow. See the dead ends at notes:170.
- Increasing the in-flight queue depth did not remove the bottleneck.
- Its own proposed next step was a small-M matrix tile, at spec:81–84.
- MRHS changed FP32 accumulation order and used tolerance-based projection
  comparisons. It is not a drop-in proof of this spec's bit-for-bit contract.

Current `crates/kernels/src/linear.rs:5261` admits only Integer(3)/MCG to
MRHS. K4 therefore falls through to `encode_gemm`. Increasing the shared MRHS
threshold would not fix this fallback, and changing that guard alone would run
hardcoded K3 extraction on K4 weights.

## Source diagnosis

- `crates/kernels/src/linear.metal:10993`: generic MMA uses QTILE=128,
  OUTS=64, eight SIMD groups, sixteen accumulator fragments per group,
  KCHUNK=64, and 9216 B of bank-padded weight staging. Invalid query rows still
  execute MMAs; only stores are guarded.
- `crates/kernels/src/linear.rs:5166`: y-grid is always ceil(queries/128).
  Adding a kernel without carrying its query tile into this grid is incorrect.
- `linear.metal:11092`: the literal-rate, folded-MCG fast arm is K3 only.
  K4 uses runtime rate/codebook extraction at :11149–11178.
- `crates/engine/src/model.rs:3601`: 2–32 rows prefer MRHS but can fall back;
  larger rendered batches directly reach GEMM. Both paths need the new GEMM
  selection; a new engine threshold is not the first change required.
- `crates/engine/src/chat.rs:201` and :856: each turn includes exact template
  markers and newlines. User-content count is not the dispatched row count.
- Several historical source comments say sub-128 tiles cannot use 8x8 MMA.
  This is false: a tile comprises multiple native 8x8 fragments. The durable
  32x32 reference below demonstrates the distinction. Correct these comments
  when implementing; do not use them as a hardware limitation.

## Quantitative feasibility, without an invented hardware ceiling

The installed repack manifest gives 410 K4 layer matrices, 14,643,363,840
packed bytes = 29,286,727,680 weights. Excluding the K8 head, the dense linear
work is **58,573,455,360 FLOPs per prompt row**. Matrix dimensions below are
input K then output N; counts sum to 410.

| K | N | Count |
|---:|---:|---:|
| 5376 | 2048 | 10 |
| 5376 | 4096 | 100 |
| 8192 | 5376 | 50 |
| 16384 | 5376 | 10 |
| 21504 | 5376 | 60 |
| 5376 | 8192 | 50 |
| 5376 | 16384 | 10 |
| 5376 | 21504 | 120 |

For the current 27-row diagnostic, the kernel performs 128 rows' worth of MMA
work. If all projection time scaled perfectly with a 128-to-32 reduction,
TTFT would be 1396.736/4 + 36.734 = **385.918 ms**. This simplified model is
not a forecast; it shows why padding removal alone is not sufficient evidence.
Reaching 300 ms with that residual needs projection time below 263.266 ms,
approximately **5.31x** faster. Use a provisional 260 ms projection budget and
40 ms for everything else, then replace both with unprofiled measurements.

| Actually computed rows | Linear TFLOPs | Required TFLOP/s for 260 ms |
|---:|---:|---:|
| 16 | 0.9372 | 3.60 |
| 24 | 1.4058 | 5.41 |
| 32 | 1.8744 | 7.21 |
| 40 | 2.3429 | 9.01 |
| 48 | 2.8115 | 10.81 |
| 64 | 3.7487 | 14.42 |

These counts exclude attention, transforms, head, and dispatch. A 32-row tile
with no pruning computes 64 rows for Q=33–64; pruning wholly invalid 8-row
fragments could reduce this to round_up(Q,8), but does not remove valid work.

The corrected historical native-MMA fixture observed 7.68 TFLOP/s and another
fixture 7.0–7.46; see
`spec/prefill-12k-20k-exact-research/implementation_notes.md:45–55`.
Earlier 8.30/14.79/15.49 TFLOP/s ceiling claims were withdrawn after instrument
bugs. Even the corrected 7.68 is not a universal limit. At that observed rate,
32 rows cost about 244 ms for projections, before other work; 40/48 rows cost
305/366 ms. Thus ≤32 rows have a plausible path; 33–64 require evidence of
better throughput/less padding, not extrapolation from the easy case.

The layer payload's one-read bandwidth floor at rated 273 GB/s is 53.64 ms,
or 107.28 ms for two query tiles. These are optimistic byte-only floors; they
do not make the computation run at that latency. Small-M work is not justified
by the decode bandwidth number alone.

Read-only reproduction of the model census:

```sh
jq -r '.tensors | map(select(.name|endswith(".trellis")) |
  select(.class=="layer")) | group_by(.destination_shape)[] |
  [length, .[0].destination_shape[1]*16,
   .[0].destination_shape[0]*16, (map(.byte_len)|add)] | @tsv' \
  ~/.kaplumba/models/Gxma-4-bit-split-repacked-verified-20261020/kaplumba-repack-manifest.json
```

## K4 trellis reduction: algebra, not a shader result

For a K4 trellis lane l, the existing generic window equations simplify to:

```text
word_count = 32
lo = (8*l + 1)*4 + 256*4 - 16 = 32*l + 1012
shift = 20
j0 = (l + 31) mod 32; j1 = l
i = j + 4*dc, i in 0..7
r = 16 + 4*i, r in 16..44
W = (uint64(word[j0]) << 32) | word[j1]
state[i] = (W >> (28 - 4*i)) & 0xffff
```

The generic third word contributes only the bottom 20 bits after its shift;
every extracted state starts at bit 20 or above. The second overlapping
64-bit window is also unreachable because r≤44<64. Neither is needed for K4.
Eight 16-bit windows at stride four span **44 bits**, not 96.

Within one SIMD group, all 32 lanes own the same trellis tile and lane l can
load word[l]. A shuffle from lane (l+31)&31 supplies j0, including the ring
wrap at lane zero. This can replace the two-word source-load version with one
word request per lane. It does not reduce the packed model size or prove a
proportional DRAM reduction: cache lines, duplicate requests, and shuffle
latency matter. Measure it against the simpler two-word version.

Read-only JavaScript arithmetic compared the original 64-bit shift/mask with
the reduced equation on zero/ones, all 64 single-bit word-pair positions, and
65,536 seeded word triples: **524,816 state comparisons agreed**. No source
or probe file was created. This checks integer extraction only, not shader
execution, MCG rounding, GPU dispatch, or performance. Future compiled tests
must independently verify the extracted states and every MCG state value,
then preserve the existing half-add/half-conversion sequence exactly.

## Reference guidance and limits

- `reference/omlx/omlx/custom_kernels/bonsai/csrc/quantized.h:1588–1645`:
  32x32 threadgroup output, four SIMD groups in a 2x2 layout, named FP32
  fragments, and the verified lane-fragment layout. It uses a different weight
  format; borrow geometry, not t5 decoding or output casts.
- `reference/omlx/omlx/patches/qwen35_verify_qmm.py:384–400`: small-query MMA
  and per-group staging are useful ideas, but its SIMD groups split K and
  reduce partial sums. That changes the K-sum order and is excluded here.
  The Python implementation is a read-only reference, not product code.
- [Apple shader performance guidance](https://developer.apple.com/videos/play/tech-talks/111373/)
  supports specialization and measuring register/memory limits on occupancy.
  It does not establish the gain on these EXL3 shapes.
- [Apple MPP guide](https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf),
  sections 2.3.1–2.3.3, describes partial-tile waste and work distribution.
  Its new neural accelerators/tile starting points target M5; do not attribute
  them or a new matrix throughput multiplier to this M4 Pro.
- [Apple Shader Validation](https://developer.apple.com/documentation/xcode/validating-your-apps-metal-shader-usage)
  supports device and threadgroup bounds diagnostics. Use it for correctness
  runs, separately from uninstrumented timing.

No reference was modified or ported in this research. No AGPL material used.

## Go/no-go interpretation

Proceed with a bounded, off-by-default experiment only after the user's next
implementation instruction. First prove exactness and actual dispatch, then
measure all eight shapes and the real rendered batches. An improvement beyond
5% and A/A spread merits further experiments. It does not meet R2 by itself.
Only first-visible median <300 ms with the complete workload closes T5.
If 33–64 rows or long-history attention miss, record the miss and retain the
absolute requirement. No new performance result is claimed by this document.
