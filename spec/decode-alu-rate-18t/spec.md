# Spec: decode-rate (ALU) closure — from 15.67 to ≥18.0 tok/s

## 1. Goal

Raise sustained autoregressive single-token decode throughput from the **measured
15.674 tok/s** (`dp_span_ms_per_step_median = 63.079 ms`, step mode, 19-token
prompt, 64 greedy tokens, `Gxma-repacked`, this box, this session) to
**≥ 18.0 tok/s median at short/2k context and ≥ 17.2 tok/s at 4k**, with

* no speculative decoding, no MTP/draft/lookahead, no n-gram or retrieval tricks,
* no KV-cache quantization,
* no bit-rate or quality change (the checkpoint stays 3.0 bpw + 6.0 bpw head),
* every shipped kernel **bit-exact against the committed golden digest**.

> **AMENDMENT 2026-10-18 (user directive, then measurement).** (a) Bit-exactness
> is **absolute**: no reassociation, no ULP waiver, ever (Q3 closed). (b) T1/T3
> measured the thesis: the extraction is already free, `extract_bits()` is
> neutral, and the entire remaining ALU is the **decode step at 10.8-12.5 %**.
> (c) Consequence: with a *zero-cost* decode the short-context ceiling is
> 12.0552 GB / 230.8 GB/s + 4.4 ms = **17.4-17.7 tok/s**, so **18.0 tok/s is not
> reachable on this axis** and is restated as a stretch that requires the
> ALU-free bound itself to move. (d) The unroll axis (T4/T5) is falsified before
> implementation: the shipping kernel is already a 4-tile/lane/iteration loop, so
> the honest arm is `arm_decode4`→`arm_decode8` = **+0.7 %**, below its own gate.
> The remaining load-side lever in this analysis was **T10
> (software-pipelined prefetch)**, bounded by the pattern gap 194.5 → 214.1 GB/s
> = **+10 %**; T10 is explicitly rejected by the user and is not authorized.

> **T2 amendment (2026-10-18):** the source-extracted production-shape ablation
> was remeasured with actual checkpoint `down_proj` bytes. It measured production
> at 140.6/144.1 GB/s and a no-dequant sibling at 154.8/162.4 GB/s across two
> warmed runs, with paired median time ratios 0.906x/0.913x. The prior 230.8 GB/s
> ablation bound did **not** reproduce. This is one matrix shape under a
> memory-constrained system state, not model-wide throughput; it neither proves
> an 18 tok/s ceiling nor verifies 18 tok/s reachability. Treat the 17.7 tok/s
> figure below as a historical arithmetic estimate only until T7/T8 establish
> end-to-end behavior.

> **T6-G amendment (2026-10-18):** the remaining tested pure-decode scheduling
> candidate passed bit identity but had a 1.046x paired median time ratio
> (slower), with 10.1% control drift. It was rejected; no T6 candidate cleared
> the 2% gate. T10 remains explicitly rejected by the user.

The lever is a **measured**, not assumed, property of this machine: the 3-bpw
matvecs are **decode-rate bound at ~530 G codes/s**, not byte bound. This spec
exists to cut the instruction cost *per decoded code* (or raise issue efficiency
at equal ops/code) until those kernels are byte bound at the DRAM wall (~253 GB/s
measured on this box, same run).

**Where the instruction cost actually is (T3, measured — this is the governing
finding; `tasks.md` T3, `evidence/alu_boost-t3c-run*.txt`).** Instrumented in the
shipping `A_hi/A_lo` window form, three interleaved runs (medians of 7-9 rounds):
the eight field extractions cost **1.9 %** against a load-only arm (190.9 vs
194.5 GB/s), `extract_bits()` is neutral (190.8), and the **decode step alone
costs 10.8-12.5 %** (170.2 vs 190.9). The per-code instructions are therefore
*not* in the extraction — they are the format's mandated decode sequence
(`v*M`, `0x3b603b60 ^ (v & 0x8fff8fff)`, the half2 add, the f32 conversion and
accumulate), where bit-exactness fixes both the half-precision add and the
accumulation order. The op-reduction axis is worth at most the 11-12 % that the
whole ALU is worth, and realistically ~1 of ~6 ops per field *inside* the decode
(2-4 % of the matvec slice). See the amendment above.

### 1.1 The two-wall model (all numbers measured on this box; see §7)

| arm (production entry point, real weights) | B/code | GB/s | **G codes/s** |
|---|---:|---:|---:|
| `down_proj` shape @ 3 bpw, colmajor | 0.375 | 199.7 | **532** |
| `lm_head` shape @ 3 bpw, row-major (control) | 0.375 | 181.3 | **483** |
| `lm_head` @ 6 bpw, thin grid (control) | 0.750 | 253.7 | **338** |

Two independent walls:

* **decode (ALU) wall ≈ 530 G codes/s** — reached by 3 bpw and nowhere else;
* **DRAM wall ≈ 253 GB/s** — reached by 6 bpw and nowhere else.

They cross at `253 GB/s ÷ 530 G codes/s = 0.477 B/code ≈ **3.8 bpw**`. Below the
crossover the *decoder* sets the speed and every extra bit per code is free; above
it the DRAM does. This single model reproduces three previously unexplained
observations: (a) the head is 1.25x the layers in production at the *same*
number of codes/s (338 G × 0.75 B = 253 GB/s); (b) the prior interleaved sweep
found 4/6/8 bpw all saturated at 215-218 GB/s while only 3 bpw was 1.306x slow
(4 bpw sits on the crossover); (c) T6's 33 % cut in lane-loads bought only ~10 %
(loads were never the binding constraint — the ALU was).

**This is not a new thesis, and the prior record already has the hard numbers.**
`spec/decode14-prefill100/FINDINGS.md` §15.2, from an independent rate sweep:
*"at 3 bpw the kernel is **integer-issue bound: 9.375 instructions per code, at
~92 % of a 1-instruction-per-lane-per-cycle machine** … Only 3 bpw is below the
[DRAM ceiling]"*. That is the same two-wall model, measured earlier and with the
per-code instruction count spelled out.

**Consequence for the goal — and the honest cap.** 18.0 tok/s at short context =
55.6 ms/step. With attention/norm/gelu/cache/transform work at ~4.4-4.5 ms
(measured, §7.2), the matvec slice has 51.2 ms for 12.055 GB = **235 GB/s =
630 G codes/s**, i.e. ~15 % off the per-code instruction count (9.375 → ~8.0).

But the same record carries a **measured ALU-free GEMV ablation bound of
230.8 GB/s** (`spec/decode14-prefill100/FINDINGS.md` §0.2, §11.3) — the kernel
with the dequant removed, memory traffic identical. At that bound the short-context
token is 52.2 + 4.4 = 56.6 ms = **17.7 tok/s**:

| path | matvec GB/s | short-context tok/s |
|---|---:|---:|
| today (measured) | 205 | 15.67 |
| dequant cost reduced to the ALU-free bound | 230.8 | **17.7** |
| 18.0 tok/s needs | 235 | 18.0 |
| 6-bpw head's rate, row-major (measured today) | 253.7 | 19.2 |

So: **the dequant-cost axis is worth +12.7 % (15.67 → 17.7) and 18.0 needs the
ALU-free bound itself to move.** That is the honest shape of the prize, and it is
why this spec has two requirements, not one: R3 (fewer instructions per code) and
R8 (re-measure the ALU-free bound on today's kernel — the 230.8 figure predates
T6/T14, and if the bound has moved up, 18.0 becomes reachable).

## 2. Non-goals and restrictions

1. **No speculative decoding / MTP / draft / lookahead / n-gram / text caching.**
   Every token executes the full 60-layer forward.
2. **No lookup-table decode** without an explicit new user decision. The shipping
   path is table-free (magic-multiply state extraction). *This spec treats
   "lookup" as a decision the user must make explicitly; Q1 asks it.*
3. **No KV-cache quantization**, no context-window games, no quality waiver.
4. **No bit-rate change.** 3.000 bpw on 410 tensors + the 6.000 bpw head
   (`quantization_config.json`: `bits 3.0`, `head_bits 6`).
5. **No new checkpoint repack** without user approval (AGENTS.md standing note:
   one repacked copy at most). Any lossless in-memory reformat is in scope;
   writing a *second* checkpoint to `~/.kaplumba/models` is not, pending Q2.
6. **No Python in engine/product code.** `scripts/gen_exl3_gemv.py` stays a build
   tool; `linear_repacked.metal` stays outside its rewrite window.
7. **Bit-exactness is absolute — no waiver, no exception** (user directive,
   2026-10-18). A kernel whose float accumulation order changes (split-K
   reassociation, tile repartitioning, reordered FMAs) is **not shippable at
   all**; there is no ULP-waiver path in this spec. The reference is the
   committed digest in `crates/engine/tests/decode_matvec_golden.rs`, plus the
   live oracles listed in R4.
8. **Dead ends are not retried** (measured negatives, `plan.md` §5):
   `simd_shuffle` cooperative load (180.5 → 146.5 GB/s), threadgroup-staged
   `uint4` (180.5 → 173.7), remove-dequant probe (−26.7 %, confounded),
   `fused2_4col` (−0.7 %), load-width widening (+2.5 %), half2 accumulation
   (0.936x, slower), tile repartitioning (not bit-exact), MTLEvent/overlap spin
   (wash).
9. Single-user, batch-1 only. GPU discipline per AGENTS.md §10 (`gpuq status`,
   `gpuq try`, exit 75 ≠ failure, interleaved A/B, medians with spread).

## 3. Requirements

* **R1 — The ALU thesis is proved or killed with a fail-first probe.**
  A variant of the production 3-bpw kernel with *additional* independent
  integer work (values unchanged, output bit-identical) must run proportionally
  slower; and a variant with *less* decode work at the *same load schedule and
  occupancy* must run faster. Both arms interleaved, ≥9 pairs, medians with
  spread. If adding ~15 % ALU does not cost ~15 % throughput, the thesis is
  wrong, this spec stops, and the result is recorded (the prior `_nod` probe's
  anomaly must be explained, not ignored).

* **R2 — An honest instruction budget per decoded code, measured, not read off
  the source.** For `extract_v_mcg_32` / `accumulate_mcg_32` in the three
  production kernels (`colmajor_2col_sk2`, `fused3_2col`, `fused2_2col`), the
  lane-ops per code are established with the restored `alu_boost` instrument
  (issue ceiling ≈ 119 G warp-instr/s ≈ 3.8 T lane-ops/s, `alu-boost` Result 4)
  and cross-checked against the measured 530 G codes/s.

* **R3 — Lane-ops per code fall by ≥ 15 % in the shipped kernel, or issue
  efficiency rises equivalently.** Candidate reductions, each individually
  A/B'd and each bit-exact by construction or rejected:
  (i) 4-deep tile-loop unroll (already measured **+5.2–9.5 %, 0 differ / 2560
  words on real data**, `spec/alu-boost/findings.md` Result 2 — instrument must
  be restored from `33e8ead` first, per R2);
  (ii) loop-invariant hoisting of the per-lane `sh0`/`rsh0` extraction terms;
  (iii) fewer converts/adds between the magic multiply and the dot;
  (iv) folded mask/shift pairs where consecutive 3-bit fields overlap;
  (v) two independent k-tiles in flight per lane at unchanged loads.

* **R4 — The shipped change is bit-exact.** `decode_matvec_golden.rs` digest
  unchanged, plus the live oracles: `live_kernel_bit_exact.rs`,
  `fused_bit_exact`, `qkv_bandwidth_bit_exact`, `o_proj_bandwidth_bit_exact`,
  `fused_down_quad_words`. Each new oracle shape is proven to have teeth by
  sabotage → observed failure → revert (AGENTS.md §3.4).

* **R5 — End-to-end effect is measured interleaved, A/B A B, ≥5 pairs**, on
  `Gxma-repacked`, at the acceptance contexts, reporting medians and spreads,
  with `scripts/gpuq status` recorded before and the box's swap noted.

* **R6 — No regression elsewhere.** Full prefill/memory acceptance matrix still
  passes (peak `phys_footprint` unchanged within noise at 1k/2k/8k prefill,
  zero swap growth), and no kernel's own_ms in the step profile moves the wrong
  way by more than the noise floor.

* **R7 — Every claimed number in this spec's records names its instrument.**
  Step mode (`KAPLUMBA_DECODE_PROFILE=step`) for the clock; kernel mode
  (`=kernel`) for attribution; `KAPLUMBA_TRACE_GEMV=1` for *which kernel*
  (`head_vs_layers` §8 requirement). The kernel-profile phase labels
  (`gate_up_gelu`, `down_proj`, …) are *phases*, not kernel names — the resolved
  names today are `fused3_2col` (sliding QKV), `colmajor_2col_sk2` (down/O),
  `fused2_2col` (MLP).

* **R8 — The ALU-free bound is re-measured on today's kernel.** The 230.8 GB/s
  figure in `spec/decode14-prefill100/FINDINGS.md` §0.2 predates T6 and T14.
  T2 now provides a source-extracted production-shape, actual-weight ablation:
  it passes output identity and measures a ~9% median improvement in one
  matrix shape, but the prior absolute bound did not reproduce under current
  system conditions. R8's measurement is complete; it does not establish a
  model-wide tok/s ceiling or prove the 18 tok/s target. T7/T8 end-to-end
  acceptance remains required.

## 4. Acceptance criteria

Targets are stated per context because the KV stream makes them different — that
is arithmetic, not preference (bytes/token, `plan.md` §1):

| context | bytes/token | ceiling @230.8 (ALU-free bound) | ceiling @253 (DRAM wall) | **target** |
|---|---:|---:|---:|---:|
| short (≤64 tok) | 12.06 GB | **17.7** | 19.2 | **≥ 17.2**, stretch 18.0 |
| 2k | ~12.33 | ~17.4 | ~18.8 | **≥ 17.0**, stretch 17.7 |
| 4k | ~12.60 | ~17.1 | ~18.4 | **≥ 16.8** |
| 16k | ~14.24 | 16.5 | ~17.8 | no target claimed; 18.0 excluded |

The ceiling columns below are the historical calculation from the 230.8 GB/s
ablation bound; T2 did not reproduce that absolute bound, so these are not
current measured ceilings. Acceptance is determined only by the end-to-end
criteria below.

The **commitment** in this spec is the dequant-cost path: ≥ 17.2 tok/s short
context, ≥ 16.8 at 4k, i.e. closing ~2/3 of the gap to the measured ALU-free
bound. The **stretch** (18.0) requires R8 to show the bound has moved, and is
claimed only if it is measured.

A criterion is met when: median of ≥5 interleaved pairs at 256 generated tokens,
greedy (`--temperature 0`) **and** shipped-default sampling
(`--temperature 1 --top-k 64 --top-p 0.95`), output byte-identical greedy, swap
growth zero, and the same run's `decode_tok_s` reported alongside
`dp_span_ms_per_step_median` so the clock and the wall agree.

**Explicitly out of scope:** ≥ 20 tok/s at 3.0 bpw. It requires 263 GB/s of
weights alone (`spec/decode-bandwidth-240gb/spec.md` §5) and is excluded by the
DRAM wall measured here.

## 5. Open questions

* **Q1 — CLOSED by default (no answer given): no codebook/state→weight table.**
  Every reduction in `tasks.md` is table-free. If a table becomes the only route
  to the target, work stops and the question is put to the user rather than
  assumed.
* **Q2 — CLOSED by default (no answer given): no on-disk reformat, no second
  checkpoint.** `~/.kaplumba/models/Gxma-repacked` stays the only repacked copy.
* **Q3 — CLOSED by user directive, 2026-10-18: bit-exact is absolute.** No
  reassociation, no ULP waiver, ever. `crates/engine/tests/decode_matvec_golden.rs`
  is the reference; a variant that changes the digest is rejected, not accepted.
* **Q4 — Which context is the T9 "18 tok/s" target measured at?** §4 shows it is
  a short/2k target and that 18.0 needs the ALU-free bound to move. Working
  assumption until told otherwise: the commitment table in §4 governs.
* **Q5 — This folder is the home for the work.** `spec/decode-alu-fuse-18t`
  remains the record for R1 (tile-loop unroll claim), R2 (input-transform
  fusion) and R3 (device sampler); its live items are absorbed here as
  `tasks.md` T4/T5, and both specs' records are updated as work lands. Only one
  agent touches `linear_repacked.metal` at a time (§6 of AGENTS.md).

## 6. Risks

* **The thesis is wrong** (the 530 G codes/s wall is a request/latency artefact,
  not ALU issue). R1 is designed to fail cheaply. Fallback: the T6-style load
  path work, which is already known to be worth ~10 %, and accepting ~16.5-17.
* **Compiler re-association** silently changes float order → oracles catch it
  (R4); any variant that only matches itself is rejected (`spec/decode-bandwidth-240gb`
  requirement 7 lists the three ways a coverage claim is vacuous here).
* **Box noise.** Today's runs show 1.9x within-run spreads on some arms while the
  box has ~3 GB swap; only tight-spread arms are used above. All end-to-end
  comparisons are interleaved.

## 7. Evidence in this session (raw logs under `evidence/`)

1. `evidence/dp-step-now.log` — `KAPLUMBA_DECODE_PROFILE=step`: span
   63.079 ms/step, wall 63.234, **decode_tok_s 15.674**, `span/wall = 0.9976`
   (no host gap to reclaim), prefill 19 tok @ 46.84 tok/s.
2. `evidence/dp-kernel-now.log` — `KAPLUMBA_DECODE_PROFILE=kernel`: own 63.206
   ms/token; phases: gate_up_gelu 25.147, down_proj 12.810, qkv_proj 8.533,
   o_proj 6.189, head/gemv 4.127, attention 2.050, qk_proj 1.920,
   post_ffn_out 1.031, post_attn 1.019, kv_norm_rope_cache 0.320, rest 0.04.
   Kernel mode distorts (span 72.5 vs step 63.1) — ratios only.
3. `evidence/head-vs-layers.log` — `perf_probe_head_vs_layers` (production entry
   points, real weights): the three tight-spread arms of §1.1. Two assertions in
   that test fail on today's build *because the thesis it encodes is stale*
   ("3 bpw does not lose exactly its bit rate") — the test is right and its
   premise is wrong: at 3 bpw this shape does *not* halve, it loses only 1.346x,
   which is exactly the decode wall showing itself.
4. `evidence/gemv-shape-now.txt` — synthetic shape sweep: production shapes
   160-167 GB/s vs `lm_head` 235 GB/s; self-test's CLOCK check **fails** on this
   box state (early arms 1.46x slow), so that harness is usable only interleaved.
5. `~/.kaplumba/models/Gxma-repacked/quantization_config.json` — exact bytes:
   gate 2604.3 + up 2604.3, down 2604.3, q/k/v sliding 1754.0, q/k full 273.0,
   o_proj 1157.8, **head 1057.5 MB @ 6 bpw**; total **12,055.2 MB/token**;
   implied today: 205 GB/s aggregate (58.73 ms of matvec own_ms).
