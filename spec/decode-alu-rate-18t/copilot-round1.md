# Design consultation: raise the code rate of an EXL3 3-bit decode GEMV (pure decode only)

You are advising on a Metal (Apple M4 Pro, 20 GPU cores, 273 GB/s, 24 GiB unified)
GEMV kernel for a 31B dense LLM. We need ideas, not code. **Do not edit files, do
not run commands, do not read the repo — reason from this brief alone and answer.**

## The measured state (all numbers measured on this box, this week)

Decode today: **15.674 tok/s** = 63.079 ms/step, of which matvec kernels are
58.73 ms and everything else (attention, norms, RoPE/KV, gelu, transforms) 4.48 ms.
Weights read per token: **12.0552 GB** → aggregate matvec rate **205 GB/s**.
The model is 3.0 bpw EXL3-style (plus a 6 bpw lm_head); **3 bits = 0.375 B per code**.

Rate sweep (measured): 3 bpw → 199.4-205 GB/s ≈ **530-547 G codes/s**;
4 bpw → 249 GB/s; 6 bpw → 251 GB/s. So 4 and 6 bpw sit at the ~250 GB/s stream
ceiling, while 3 bpw sits *below* it: the 3 bpw kernel is limited by something
per-code, not per-byte.

ALU ceilings measured on this GPU by a model-free probe (chain-count sweep):
**integer pipe 91 G warp-instructions/s** (= 2.9 T lane-ops/s at 32 lanes),
**fp pipe 117 G warp-instructions/s** (= 3.74 T lane-ops/s). These are genuine
issue ceilings (linear in chain count, 4→32 chains).

## The kernel (this is all pure-decode territory)

`linear_gemv_ishizuki_k3_colmajor_2col_sk2`, one threadgroup = 2 output columns,
8 simdgroups, 256 threads. Weights are column-major: for each 16x16 tile, 256
3-bit codes are bit-packed as a 768-bit ring = **24 u32 words = 96 B**.

Each lane, per tile:

1. builds a 64-bit window from **two u32 loads** (its own word + the neighbour
   word, fetched with one indexed quad shuffle):
   `A_hi = (wa << sh0) | (wb >> (32 - sh0)); A_lo = wb << sh0;`
   where `sh0` is **fixed per lane** and takes one of four values: {3, 11, 19, 27}.
2. extracts **8 overlapping 16-bit fields** at 3-bit stride:
   `(A_hi >> 16) & 0xffff, (A_hi >> 13) & 0xffff, (A_hi >> 10) & 0xffff,
    (A_hi >> 7) & 0xffff, (A_hi >> 4) & 0xffff, (A_hi >> 1) & 0xffff,
    ((A_hi << 2) | (A_lo >> 30)) & 0xffff, ((A_hi << 5) | (A_lo >> 27)) & 0xffff`
3. decodes each field (this is the dequantiser; there is no table):
   `v = f * 0xCBAC1FEDu; w = 0x3b603b60u ^ (v & 0x8fff8fffu);`
   `half2 h = as_type<half2>(w); s = h.x + h.y;`      // the add is mandated
4. multiplies the 8 decoded values by the activation vector and accumulates in
   f32. The activation x is shared by the two columns (that is why the kernel is
   `2col`).

Per lane per iteration the loop covers **4 tiles** (two trips of two tiles) with
eight f32 accumulators and eight `accumulate_mcg_32` calls.

## The decomposition I measured (probe arms, medians of 3 interleaved runs, 256 MiB footprint)

| arm (model-free, same 24-word ring indexing) | GB/s |
|---|---:|
| coalesced 1 word/lane, 8-way load ILP (ceiling) | 214.1 |
| ring pattern, 1 load/lane/tile, no decode | 194.5 |
| **shipping window form + all 8 field extractions, NO decode** | **190.9** |
| same, with `extract_bits()` instead of `>>k & 0xffff` | 190.8 |
| **shipping window form + the real per-field decode above** | **170.2** |

So: **the extraction is already free (1.9 % off a load-only arm)** and **the
decode step costs 10.8-12.5 %**. Production at the real layer shape measures
199.7 GB/s (`down_proj` @ 3 bpw colmajor, 532 G codes/s), i.e. it is already at
or above the ring arms' own rate in the probe's larger footprint.

## Hard constraints (violating any of these is not an answer)

* **Bit-exact, absolutely**: the kernel must produce a byte-identical fp32 digest
  to the current one. No reassociation, no reordering of the f32 accumulation,
  the half2 add, or the per-field arithmetic. Same values, bit for bit.
* **Pure decode only.** No changes to the load pattern, no prefetch, no
  software pipelining, no layout change, no on-disk reformat, no threading/grid
  change. Whatever you propose must be *inside* the per-field/per-code decode
  arithmetic or its register/scheduling structure around those operations.
* No lookup tables, no codebooks, no generated-text caching, no speculative
  decoding / draft / MTP / lookahead, no n-gram or retrieval tricks.
* No KV-cache quantization, no change to weights or bit-rate (3.0 bpw stays).
* The x activations and the tile layout are given and fixed.

## Already measured dead (do not propose these)

4-deep unroll beyond 4 tiles/iteration: +0.7 %. `extract_bits()`/bitfield-extract
instead of shift+and: neutral. `simd_shuffle` cooperative load: 180.5 → 146.5.
Threadgroup-staged uint4: 180.5 → 173.7. Accumulating the decode in half2 instead
of f32: 0.89x **and** changes rounding (forbidden anyway). Tile repartitioning /
split-K: reassociates (forbidden). Removing the dequant entirely: −26.7 %
(confounded, not a real ceiling).

## The question

Given the above, what **pure-decode** mechanisms remain that could raise the code
rate above ~530 G codes/s? Rank them by expected value, and for each give:
the exact arithmetic or scheduling change, why it is bit-exact under the
constraints, and the model-free probe arm that would falsify it in ~10 minutes.

Two hypotheses of my own to react to (accept, reject with reasons, or improve):

**H1 — lane-class specialisation.** `sh0 ∈ {3,11,19,27}` is fixed per lane and
depends only on `lane % 4`. Unroll the decode body four ways behind
`switch (lane & 3u)` so every shift/rotate in the window construction and the
eight extractions uses an *immediate* instead of a register operand. Values are
identical by construction. Cost: 4x hot-loop code size (icache), 4 branches at
loop entry. Does anything else become cheaper when the shift amount is a
compile-time constant (e.g. can the two-word window collapse to a single
`funnel shift`/`shf` instruction per field, or can the whole 64-bit window be
built more cheaply)?

**H2 — multiply count.** The 8 fields require 8 `* 0xCBAC1FED` (each a 32-bit
integer multiply). If an Apple GPU integer multiply is quarter-rate, this may be
the real cost of the 10.8-12.5 %. Is there any algebraic restructuring of
`w = 0x3b603b60 ^ ((f * 0xCBAC1FED) & 0x8fff8fff)` that produces *identical*
`w` for all 65536 possible `f` while using fewer multiplies (e.g. one multiply
serving two fields, or a cheap pre-fold of pairs of fields before one multiply)?
If such an identity exists, state it exactly and I will verify it exhaustively
over all 2^16 inputs before touching a kernel.
