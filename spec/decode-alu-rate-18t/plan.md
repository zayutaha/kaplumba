# Plan: decode-rate (ALU) closure to 18 tok/s

Requirement → task mapping is in §8. Everything numeric here is either measured
this session (logs in `evidence/`, `spec.md` §7) or cited with its source path.

## 1. The arithmetic, stated once

Weights streamed per token, exact, from
`~/.kaplumba/models/Gxma-repacked/quantization_config.json`
(`stored_tensors[*].n_bytes` summed per family):

```
gate 2604.3 + up 2604.3   (fused dispatch)      5208.6 MB
down_proj                                       2604.3
q/k/v sliding, 50 layers                        1754.0
q/k full, 10 layers                              273.0
o_proj                                          1157.8
lm_head  (1057.5 MB @ 6.0 bpw)                  1057.5
                                               --------
per token                                       12055.2 MB
```

Measured budget, step mode, 19-token prompt, 64 greedy tokens
(`evidence/dp-step-now.log`): `span = 63.079 ms/step`, `wall = 63.234`,
`decode_tok_s = 15.674`. Kernel mode (`dp-kernel-now.log`) attributes
`58.73 ms` to the six matvec phases and `4.48 ms` to everything else
(attention 2.050, post_ffn_out 1.031, post_attn_pre_ffn_dual_transform 1.019,
kv_norm_rope_cache 0.320, head/final_norm + softcap + argmax + embedding
+ copy_last_row 0.056) — and `58.73 + 4.48 = 63.21`, i.e. **the phase sum
accounts for the whole step span; there is no dispatch-gap slice to reclaim.**
That is the single most important negative in this plan: any work that targets
"overhead between kernels" is already known to be worth ~0.

```
                       today        at 18.0 tok/s      at the DRAM wall
step budget            63.08 ms     55.6 ms            52.1 ms
matvec slice           58.73 ms     51.2 ms            47.6 ms
matvec rate            205 GB/s     235 GB/s (+14.6%)  253 GB/s (+23%)
codes/s @ 3 bpw        532-548 G    630 G              675 G
```

Context dependence (KV adds to the stream; ~133 KB/token/layer-set from the
2.1810 GB @ 16k figure in `spec/decode-alu-fuse-18t/spec.md` §1, first-order):

| context | bytes/token | bytes-only ceiling | with 4.4 ms non-matvec |
|---|---:|---:|---:|
| ≤64 | 12.06 GB | 21.0 | **19.2** |
| 2k | ~12.33 | ~20.5 | **18.8** |
| 4k | ~12.60 | ~20.1 | **18.4** |
| 16k | ~14.24 | ~17.8 | **16.5** |

So 18.0 tok/s is a short/2k target, marginal at 4k, and **excluded at 16k even at
the wall**. The spec states targets per context for that reason.

## 2. The mechanism this plan attacks (measured, not assumed)

`crates/engine/tests/perf_probe_head_vs_layers.rs` drives the **production entry
points** (`LinearKernels::encode_gemv`) on the checkpoint's own bytes. Its
tight-spread arms this session:

| arm | layout | B/code | ms | GB/s | G codes/s |
|---|---|---:|---:|---:|---:|
| down_proj shape @ 3 bpw | colmajor | 0.375 | 0.217 | 199.7 | **532** |
| lm_head shape @ 3 bpw (control) | row-major | 0.375 | 5.831 | 181.3 | **483** |
| lm_head @ 6 bpw, grid 512 (control) | row-major | 0.750 | 4.167 | 253.7 | **338** |
| lm_head @ 6 bpw, grid 336 (control) | row-major | 0.750 | 4.237 | 249.5 | **333** |

Read together with the measured fp32 issue ceiling
(**119 G warp-instr/s ≈ 3.8 T lane-ops/s**, `spec/alu-boost/findings.md`
Result 4):

* the 3-bpw arms sit at **483-532 G codes/s** and the 6-bpw arms at **333-338**,
  i.e. the *decode* is rate-limited at ~530 G codes/s and the *bytes* at
  ~253 GB/s;
* the crossover is `253 / 530 = 0.477 B/code = 3.8 bpw`;
* the head is fast for one reason only — at 6 bpw, 338 G codes/s buys 253 GB/s.
  Shape (a), layout (b) and K (c) are **refuted as the cause**: at 3 bpw the
  head's own shape/layout is *slower* (181.3) than a layer shape (199.7), and
  Control S (layer shape @ 6 bpw) reached only 103.1 GB/s in the mismatched
  pairing. The two assertions that "fail" in that test are failing on a stale
  premise baked into the test, not on a real regression (see spec.md §7.3).

**Therefore the lever is instructions per decoded code.** At 3 bpw each code
buys 0.375 B, so nothing but a cheaper decoder (or better issue efficiency at
equal ops) can move the kernels; DRAM layout, load width, threadgroup staging and
concurrency are all measured dead (§5).

Consistency check on the op inventory (below): `530 G codes/s × ~8 ops/code =
4.2 T lane-ops/s` against a 3.8 T ceiling says the kernel is at **88-110 % of the
measured ALU wall**. Two readings are possible and R2/T3 must decide which is
true: the inventory over-counts (some ops are folded by the compiler, so there is
slack to be found by *reshaping*) or the wall is not pure ALU-issue (in which case
R1's add-ops arm will show sub-proportional cost). Both are cheap to distinguish.

## 3. Where the per-code instructions go

`crates/kernels/src/linear_repacked.metal:59` (`extract_v_mcg_32`) and `:79`
(`accumulate_mcg_32`), per call = 8 codes:

```
A_hi = (wa << sh0) | (wb >> rsh0); A_lo = wb << sh0        4 int ops
c0 arm:  4 × ((A_hi >> k) & 0xffff)                        8 int ops
         c0 = K ^ ((c0 * M) & mask)                       12 int ops
         as_type<half4> (free) · h01.xz + h01.yw (×2)       2 half2 adds
         float4(float2(s01), float2(s23))                   4 converts
         dot(x, v)                                          4 FMA
c1 arm:  same as c0 arm                                    20 + 2 + 4 + 4
                                                    ----------------------
                                                    ≈ 64 lane-ops / 8 codes
```

Reduction candidates, ordered by (expected value ÷ risk), each of which must be
either **bit-exact by construction** or rejected:

* **R3-i — 4-deep tile-loop unroll.** Already measured on real data: same tile
  assignment, same per-thread accumulation order, `0 differ / 2560 words`,
  `1.095x` and `1.052x` (`spec/alu-boost/findings.md` Result 2). The instrument
  is **not in HEAD** (`crates/engine/examples/alu_boost.rs` was added in
  `33e8ead` on `agent/tensor-ops` and never merged): restore it, reproduce both
  the identity and the ratio, then port. This is the lowest-risk win in the
  plan and it is the plan's first port for a reason.
* **R3-ii — hoist the per-lane extraction terms** (`sh0`, `rsh0`, `A_lo`
  shaping) out of the k-loop. Pure integer index math, output-invariant; worth
  measuring because the loop body is long enough that the compiler may not have
  done it.
* **R3-iii — fewer ops between the magic multiply and the dot.** The two
  `half2` adds + 4 converts per arm exist only to feed `dot(float4, float4)`.
  A `dot(half4, half4)`-shaped formulation (or an `fma` chain over the packed
  half pairs) may remove converts — but note the recorded negative: accumulating
  *in* half was `0.936x` and is not bit-exact; the bar here is that the values
  reaching the fp32 accumulator are the same fp16 values in the same order.
* **T6-B — vector-width lowering of the MCG multiply.** Compare the shipping
  `uint4` multiply/mask/XOR with two independent `uint2` expressions on the same
  lane values. This is an experiment in compiler lowering only: identical
  uint32 component operations, identical half conversion/add and fp32 order.
  Measure on the model-free shipping-window arm first, with lane-word equality
  and ≥9 interleaved rounds. Keep no production edit unless this arm wins by
  ≥2% and the full live oracles remain bit-exact.
* **R3-iv — share the cross-boundary field funnel (T6-E screen).** In
  `accumulate_mcg_32`, the final states are
  `f_-2 = ((A_hi << 2) | (A_lo >> 30)) & 0xffff` and
  `f_-5 = ((A_hi << 5) | (A_lo >> 27)) & 0xffff`. Let
  `B5 = (A_hi << 5) | (A_lo >> 27)`; then `f_-2 = (B5 >> 3) & 0xffff` and
  `f_-5 = B5 & 0xffff`. This shares one funnel construction without changing
  either extracted state, MCG decode, binary16 add, dot order, or fp32
  accumulation. The compiler may already fold it; require word-for-word
  identity and a ≥2% matched-shape win before any production edit. T6-F found
  exact raw-state, post-MCG, and half2-sum equality on the GPU; the complete
  shipping-shaped arm nevertheless differed in 81,821/81,920 final float
  words. Since bit-exactness is absolute, reject without timing or production
  edit. The first divergence is after the half2 sums in the repeated fp32
  accumulation path; exact compiler-level cause was not isolated. See
  `evidence/t6e-cross-funnel.txt`.
* **R3-v — two independent k-tiles in flight per lane** at unchanged load count
  (ILP, not bandwidth). T16-reverted territory: the guard test
  `perf_probe_kloop_loads_in_flight.rs` asserts today's no-cross-iteration
  behaviour, so this arm exists to *measure* the trade, not to assume it.
* **R3-vi — predecode c1 integer work before c0 half arithmetic (T6-G).**
  Start the independent c1 field extraction and exact uint4 MCG multiply/mask/XOR
  once c0 integer products are ready, while completing c0's unchanged binary16
  adds and `acc_lo` update. Keep c1 bitcasts/half2 adds and the `acc_hi` update
  after `acc_lo`, in the same order as the shipping helper. This is only
  instruction scheduling: no value, memory schedule, accumulator order, or
  format changes. Copilot round 7 says the compiler may already schedule this
  and extra live ranges may spill; require lane-word identity, sabotage proof,
  and ≥2% matched-shape gain before any production edit. T6-G passed identity
  and sabotage gates but its paired median was 1.046x baseline time (4.6%
  slower); reject without a product edit. See
  `evidence/t6g-predecode-c1.txt`.

Anything requiring a state→weight **table** is out of scope pending Q1; anything
requiring an on-disk **reformat** is out of scope pending Q2.

## 4. Interfaces, formats, touchpoints

No on-disk format changes. No new checkpoint. No Python in product code.

| path | current behaviour | intended change |
|---|---|---|
| `crates/kernels/src/linear_repacked.metal:59,79` | `extract_v_mcg_32` / `accumulate_mcg_32` (shared by 11+ kernels) | the op reductions of §3, applied once so all consumers inherit them |
| `…:4127` `linear_gemv_ishizuki_k3_colmajor_2col_sk2` | down/O production kernel | port the winning reduction; 14 call sites as of `1c027eae` |
| `…:1902` `linear_gemv_ishizuki_k3_fused3_2col` | sliding QKV production kernel | same |
| `…:545/771` `fused2_2col`, `fused2_2col_sk2` | MLP (gate/up) production kernel | same |
| `crates/kernels/src/linear.rs:1845,2313` | `ishizuki_gemv_pipeline` / `encode_gemv` select kernel by rate, `perm_mode`, `KAPLUMBA_USE_SK` | unchanged unless an arm needs a switch; any new switch is env-gated and off by default |
| `scripts/gen_exl3_gemv.py:151` | derives `TWO_WORD_SAFE_RATES`, asserts each `_w2` edit | extend asserts if a new emitted variant is added; never bypass |
| `crates/engine/examples/alu_boost.rs` | **absent from HEAD** | restore from `33e8ead` (T1) |
| `crates/engine/examples/gemv_shape.rs` | shape sweep + `--selftest`, `--only`, `--rate-interleaved` | use as the interleaved shape harness; its CLOCK check failed on today's box state — report it, do not hide it |
| `crates/engine/tests/decode_matvec_golden.rs` | committed digest, the real reference | must not change |
| `crates/engine/tests/live_kernel_bit_exact.rs` | only working oracle for `colmajor_2col_sk2`, 4 shapes incl. the `(1536,256)` probe added in `47bee71d` | extend per arm; each extension proven by sabotage |
| `crates/engine/tests/o_proj_bandwidth_bit_exact.rs` | **misleading name**: dispatches sk4 and `1col_sk2_interleaved`, never `colmajor_2col_sk2` | do not cite it as coverage for the O kernel |

## 5. Dead ends — not to be retried (each with its number)

| lever | result | source |
|---|---|---|
| `simd_shuffle` cooperative load | 180.5 → **146.5 GB/s** | `linear_repacked.metal` header |
| threadgroup-staged `uint4` (`_u4`) | 180.5 → **173.7 GB/s** | same header, `probe_vecld_window_widening.rs:18` |
| remove-dequant (`_nod`) | **−26.7 %** (confounded: it changed the schedule, not just the ops) | `spec/decode-bandwidth-240gb/spec.md` §4 |
| load width 4 → 16 B | **+2.5 %** | `spec/alu-boost/findings.md` Result 3 |
| half-precision accumulation | **0.936x, slower**, not bit-exact | same |
| tile repartitioning (`tpi` 2/4/8) | 1.04-1.11x **but reassociates** | same |
| `fused2_4col` | −0.7 % (6/6) | `spec/decode-alu-fuse-18t/spec.md` §3 dead-end list |
| concurrency (32x loads in flight) | 1.06x | `spec/decode-bandwidth-240gb/spec.md` §"closed" |
| layout / address streams / working set | no effect | same |
| wave-tail, dispatch overhead | 2 %, 0.08 % | same; confirmed here: phase sum = step span |
| MTLEvent overlap, spin | wash, 18.6 s/2M | `spec/decode-alu-fuse-18t/spec.md` §3 |

## 6. Instruments and falsifiers (fail-first, per AGENTS.md §3.4)

1. **T1's identity+ratio reproduction** is a gate, not a formality: if
   `alu_boost` does not reproduce `0 differ / 2560` and a ratio above the noise
   floor, R3-i is dead and is recorded as dead.
2. **T2's production-shaped mirror arm** is the bound re-measurement. Compile
   the checked-in `linear_gemv_ishizuki_k3_colmajor_2col_sk2` source verbatim,
   then make a renamed sibling whose only change is a dequant-free accumulation
   helper. Use `K=21504`, `N=5376`, 3 bpw, grid 336 × 256, and the same packed
   bytes, input, ring/quad indexing, split-K mapping, and output layout in both
   arms. Interleave ≥5 pairs and report medians/spread. Do not reuse the old
   row-major `_nod` kernel: it does not have the shipping down-projection shape
   or index schedule. The source-extracted instrument belongs in a Rust example;
   it must not modify the shipping MSL or use Python tooling.
3. **R1's add-ops arm** (T2) is the thesis falsifier: extra independent integer
   work, values and output bit-identical. Prediction at the ALU wall: throughput
   falls roughly with the added ops. If it does not, the thesis is wrong and the
   plan stops before porting anything.
4. The dequant-free helper must be fail-first: perturb one retained extracted
   field in the probe and confirm its source/replacement guard fails before
   restoring it. Its output is intentionally not a numeric oracle for production.
5. Every oracle extension proven by sabotage → observed failure → revert
   (AGENTS.md §3.4), recorded with the exact failure text in
   `implementation_notes.md`.
6. A comparison between two *variants* is never a correctness proof here — the
   digest in `decode_matvec_golden.rs` is the reference (`spec/decode-bandwidth-240gb`
   requirement 7: a change applied to every kernel moves them all together).

## 7. Sequencing and dependencies

```
T1 restore ALU instrument ──► T2 thesis probe ──gate──► T3 op inventory
                                                          │
                              T4 4-deep unroll ◄───────────┘
                                     │
                              T5 micro-reductions (one at a time, interleaved)
                                     │
                              T6 ILP / two-tile arm
                                     │
                              T7 end-to-end interleaved A/B + step/kernel profile
                                     │
                              T8 acceptance matrix + memory/swap
                                     │
                              T9 records (this spec + decode-18tps-sustained/tasks.md)
```

T1/T2/T3 need no model load except T2's real-shape runs; T4-T8 each need the
model and therefore `gpuq`. One agent owns `linear_repacked.metal` (§6 of
AGENTS.md); a second may own docs/records only.

## 8. Requirement → task

| requirement | tasks |
|---|---|
| R1 thesis proved or killed | T2 (gate) |
| R2 measured op budget | T1, T3 |
| R3 ≥15 % fewer ops/code or equal issue gain | T4, T5, T6 |
| R4 bit-exact | T4, T5, T6 oracles + T1 gate |
| R5 interleaved end-to-end | T7 |
| R6 no regression (prefill/memory/other phases) | T8 |
| R7 every number names its instrument | T1, T3, T7 (recorded in `implementation_notes.md`) |
