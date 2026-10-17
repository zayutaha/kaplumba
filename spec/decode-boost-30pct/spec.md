# Pure autoregressive decode performance specification

**Status:** Active research amendment (2026-10-17); both throughput targets remain unmet. The current direction is [research.md](research.md), implemented through T92–T96.
**Target:** Gemma 4 31B `Gxma-repacked`, EXL3 approximately 3.0 bpw with a 6-bit language-model head, on Apple M4 Pro (20 GPU cores, 273 GB/s stated peak unified-memory bandwidth, 24 GiB RAM).

## Goal

Deliver pure single-token autoregressive decode at a median of at least 18.00 tokens/s after prefill at exactly 512 KV positions and at least 15.50 tokens/s after prefill at exactly 16,384 KV positions, measured using the existing `decode_tok_s` metric over a stable multi-token generation. `decode_tok_s` excludes the first sampled token and averages subsequent forwards; KV length grows during a run, so the named context is the exact prefill length at decode start. Use the inherited baseline's 256-token generation length for comparable samples. The primary acceptance run uses temperature 1.0, top-k 64, and top-p 0.95, exercising the existing on-device sampler. Preserve the checkpoint, complete vocabulary projection, exact greedy output, and the existing sampled distribution and RNG behavior. At 16,384 positions, full-attention layers read 16,384 keys and sliding layers read their 1,024-key window at prefill completion. These are required end-to-end targets. The 15.50 tok/s long-context target is a practical engineering target, not the physical bus roofline: the 14.239 GB traffic ledger at the previously measured 250.5 GB/s copy rate gives a traffic-only bound of about 17.59 tok/s before attention arithmetic, dispatch, and other work. Continue optimization through the evidence gates below until both targets are met; an empirical-ceiling report is not an alternate completion criterion. The latest user instruction authorizes focused tests of feasibility and implementation value; unsupported shader edits and repeated blind sweeps remain excluded.

## Non-goals and restrictions

- Decode remains single-model, one-token-at-a-time autoregressive decode. Exactly one ordinary model forward produces each next token. No speculative decoding, draft model, MTP, DFlash, Medusa/EAGLE, n-gram lookup, prompt-cache prediction, token reuse, skipped evaluation, or other shortcut/cheat.
- No n-gram lookup, prompt-cache prediction, approximate token reuse, or skipped model evaluation.
- No quality loss. At temperature 0, token IDs must match the baseline exactly. At temperature 1, `top_k=64`, `top_p=0.95`, preserve exact logits/probabilities, candidate ordering and tie behavior, sampler RNG state transitions, and fixed-seed outputs.
- Keep the complete 262,144-token vocabulary projection. Do not prune, approximate, or sparsify the LM head.
- No KV-cache quantization or reduced-precision KV representation.
- No Python in the engine, CLI, or deliverable benchmark tooling. Existing repository policy also forbids adding Python-based project tools.
- Single-user chat only. No multi-user scheduling, request batching, or serving work is in scope.
- Stay within 24 GiB physical memory and require zero swap growth during acceptance runs. Measure macOS physical footprint; `ru_maxrss` is not a substitute.
- Do not claim a performance or test-coverage result unless the exact production path was exercised and its test passed a fail-first sabotage check.

## Physical ledger

All decimal GB values below use 1 GB = 1,000,000,000 bytes. Traffic values are model-derived byte counts for one decode step and are lower-bound accounting, not measured DRAM transactions. They do not include cache-line amplification, allocator metadata, or incidental reads/writes.

| Traffic | Bytes per step | Decimal size |
|---|---:|---:|
| Trellis-heavy packed matrix/head tensors | 12,039,487,488 | 12.039487488 GB |
| Complete streamed decode weights, including auxiliary tensors | 12,058,001,636 | 12.058001636 GB |
| Sliding-window KV at 16,384 keys (50 layers × 1,024 keys) | 838,860,800 | 0.838860800 GB |
| Full-attention KV at 16,384 keys (10 layers × 16,384 keys) | 1,342,177,280 | 1.342177280 GB |
| Total KV at 16,384 keys | 2,181,038,080 | 2.181038080 GB |
| Complete weight + KV traffic at 16,384 keys | 14,239,039,716 | 14.239039716 GB |
| KV at 512 keys (50 sliding + 10 full layers) | 461,373,440 | 0.461373440 GB |
| Complete weight + KV traffic at 512 keys | 12,519,375,076 | 12.519375076 GB |

At 18.00 tok/s, the 512-key step budget is 55.556 ms. Moving the accounted 12.5194 GB in that interval requires 225.35 GB/s average effective bandwidth; at a 245 GB/s stream rate it takes 51.10 ms and leaves a 4.46 ms difference from that traffic floor. At 273 GB/s it takes 45.86 ms and leaves a 9.70 ms difference. Memory and arithmetic can overlap; these differences are not separate additive arithmetic budgets. Relative to T79's 66.90 ms candidate step, the short target requires saving about 11.35 ms/token.

At 15.50 tok/s, the 16,384-key step budget is 64.516 ms. Moving the accounted 14.2390 GB requires 220.69 GB/s average effective bandwidth; at 245 GB/s the traffic floor is 58.12 ms, leaving a 6.40 ms difference from that traffic floor. At 250.5 GB/s the traffic floor is 56.84 ms, leaving a 7.68 ms difference; at the stated 273 GB/s wire peak it is 52.16 ms, leaving a 12.36 ms difference. These are conditional lower-bound comparisons, not a model that sums arithmetic and memory time. The copy-only bound at 250.5 GB/s is about 17.59 tok/s, not 15.50 tok/s. A copy benchmark or burst peak does not establish that a mixed GEMV+attention decode step can sustain the same rate.

The established baseline is reused from `spec/native-mtp-decode-30pct/evidence/baseline.csv`: sampled decode was 12.990 tok/s at 16,384 prompt tokens; the closest short sampled runs were 14.199–14.39 tok/s, but did not use an exact 512-key measured context. Do not repeat baseline benchmarks. Previously reported 245 GB/s streaming, 250.5 GB/s copy, and 253.6 GB/s burst observations are context only, not acceptance evidence.

## Requirements

- **R1 — Decode policy:** Execute exactly one model forward for each emitted token, with no draft/verification path, n-gram reuse, or prediction shortcut.
- **R2 — Quality identity:** Preserve exact greedy token IDs and, for sampled mode, exact production logits/probabilities, candidate ordering, RNG transition, and fixed-seed token IDs at `temperature=1.0`, `top_k=64`, `top_p=0.95`.
- **R3 — Model scope:** Use the specified checkpoint and project all 262,144 vocabulary entries. Preserve unquantized KV cache representation.
- **R4 — Performance target:** In uninstrumented runs, achieve a median of at least 18.00 tok/s (at most 55.56 ms/token) after prefill at exactly 512 KV positions and at least 15.50 tok/s (at most 64.52 ms/token) after prefill at exactly 16,384 positions. Use `decode_tok_s`; prefill is outside its timed interval. The metric excludes the first sampled token and times subsequent forwards. Use a 256-token generation, matching inherited baseline fixtures, and report that KV length grows after the prefill. Report actual per-layer KV lengths, median step latency, and tok/s for greedy and sampled modes; sampled mode at temperature 1.0, top-k 64, top-p 0.95 is primary acceptance.
- **R5 — Live projection focus:** Prioritize the live Gate/Up, down and other projection families using the current evidence inventory. Record the exact dispatched pipeline, shape, flags and source revision. Do not reopen rejected load/unroll/grid sweeps or optimize a shadowed entry point. A new candidate must satisfy R13/R18/R19. Preserve production FP accumulation sequence and contraction behavior; reject any raw output bit mismatch.
- **R6 — Placement evidence:** T3 closed the old placement hypothesis as inapplicable to the live path. Do not change weight placement or repeat that investigation without new applicable evidence establishing a specific defect and repeatable model-wide benefit.
- **R7 — Existing launch fusion audit:** Verify which norm/RoPE/QKV/cache-append path is selected in production. Since fused cache append is already the default path on this checkout, do not count it as a new optimization or remove the fallback absent evidence.
- **R8 — Attention candidate isolation:** Test grouped-query V reuse only if it preserves the production split selector and its exact selected count for each case, exact per-head/per-key accumulation order, and bitwise output. Reject if barriers, shared-memory use, occupancy, or timing erase the benefit.
- **R9 — Reproducibility:** Record source revision, checkpoint identity, build/compiler settings (including Metal fast-math), runtime flags, exact key count, output mode, physical footprint, swap before/after, and complete paired A/B samples. Check `scripts/gpuq status` before each model run and launch through `scripts/gpuq try --`; verify no other model process is active and preserve the engine's single-owner lock discipline.
- **R10 — Memory and scope:** Keep measured physical footprint within 24 GiB and swap growth at zero; keep the work single-user and within Rust + raw Metal.
- **R11 — Fail-first evidence:** For every test used to claim shader-path correctness, deliberately corrupt the path under test, observe a diagnosable failure, revert the corruption, and observe a clean pass. Record the mutation and failure mode. A CPU-reference test that calls a different entry point does not satisfy this requirement.
- **R12 — Honest continued optimization:** Preserve both R4 targets. Report remaining latency and traffic without presenting a theoretical floor as achieved performance or a missed target as completion. Continue through T93–T96; when no evidence-backed candidate exists, document the missing prerequisite rather than inventing another shader edit. Use focused feasibility tests requested by the user; do not restart blind benchmark campaigns.
- **R13 — Machine-level bottleneck gate:** Before proposing another live MCG shader edit, reconcile T86 controls with the exact current path and obtain applicable emitted-code/cost diagnostics or hardware limiter evidence identifying the removable work or stall. Timestamp-only controls and source operator counts do not complete this gate. Preserve production MCG mapping, math flags, FP updates and raw outputs. Distinguish static instructions from measured time and inferred cycles; claim cycles only with validated GPU counters and contemporaneous frequency. If tooling is unavailable, record the prerequisite as unmet; do not bypass it.

- **R18 — Evidence applicability:** Maintain the source/revision/shape/routing/math/mode provenance of each claim in `research.md`. Label historical, calibration, intrusive-profile, isolated-control and uninstrumented end-to-end evidence separately. A profiler that disables the normal pipeline cannot establish acceptance throughput. T79 remains stored reference evidence with recorded system swap growth, not resource acceptance.
- **R19 — Saving budget:** Every proposed candidate names its mechanism, affected family, supported latency contribution, numerical invariant, prior related rejection, discriminator and rejection condition before implementation. Relate it to the remaining 11.352 ms short / 10.418 ms long reference gap. Small contributions are permitted when described honestly; no gain follows from fewer source expressions alone.
- **R20 — Memory accounting:** Preserve literal physical-footprint measurements and zero-swap acceptance. Supplement footprint with resident-page and pinned/backing/alias information and system memory/swap; never fabricate digits or sum aliased buffers. Clean file-backed residency can differ from charged footprint, so reconcile this before claiming the full physical working set fits. Do not change standing memory policy, mapped-weight ownership or pinning from this research alone.
- **R21 — Vectorized half2/half4 dequantization unpack in `extract_v_mcg_32`:** Target the 85.16% Integer+Complex ALU limiter and 48 scalar FP16 operations identified in T93/T94 by vectorizing the 16-bit half unpack and addition operations. Cast evaluated 32-bit hash vector pairs `c0.xy`, `c0.zw`, `c1.xy`, `c1.zw` to `half4` via `as_type<half4>`, executing the constituent half-additions through packed `half2` vector additions (`h.xz + h.yw`). Preserve exact IEEE 754 half bit representations, identical scalar addition terms, MCG hash constant, fast-math flags, raw FP32 projection bits, and zero register spill. Require fail-first sabotage verification before retaining changes.

## Acceptance criteria

- **AC1 — Reused baseline and pinned production path:** T0 cites the existing native-MTP baseline evidence and records the live dispatch/sampler paths. Do not repeat baseline benchmarks. Label the inherited 16k sampled baseline as 12.990 tok/s and the short measurements as approximate because they were not at exactly 512 prompt keys. Candidate acceptance uses the same 256-token generation length, with exactly 512 or 16,384 prefilled KV positions before decode starts; at 16,384 demonstrate 16,384 keys on full-attention layers and 1,024 on sliding layers. Note that subsequent decode positions increase during the measured interval.
- **AC2 — Path-valid tests:** Every correctness assertion for a changed kernel passes a fail-first sabotage test against the exact production dispatch path, then passes cleanly after revert. The test fails with a useful diagnostic, not a crash or unrelated timeout.
- **AC3 — Bitwise correctness:** Candidate GEMV raw FP32 outputs and attention outputs match baseline bit-for-bit over the specified production shapes and boundary cases under production Metal compilation. Greedy token sequences match exactly. Sampled mode uses the same logits and sampler transition; fixed seed produces identical token IDs.
- **AC4 — Candidate benefit:** Each optimization is benchmarked alone against the inherited baseline evidence, using interleaved A/B/A/B kernel samples on identical real tensor shapes and rotating buffers where appropriate. Do not repeat the already-established model baseline. Keep a candidate only when the isolated result exceeds observed noise, has no spill/occupancy regression that explains away its result, and improves end-to-end chat candidate measurements. No predetermined gain is assumed.
- **AC5 — End-to-end target:** With prefill KV lengths of exactly 512 and 16,384, the median of at least five valid uninstrumented candidate samples meets R4; report spread and every sample. Reuse the established baseline evidence without rerunning its model measurements. Greedy correctness is separately verified. A missed target remains incomplete; measured ceilings inform continued optimization and are not target acceptance.
- **AC6 — Resource limit:** During acceptance runs, macOS physical footprint stays below 24 GiB and swap usage does not increase. Check with repository-approved measurement methods and preserve before/after values.
- **AC7 — Scope audit:** Source and runtime-path audit confirms R1, R3, R7, and R10. No sampler, vocabulary, or KV representation shortcut is introduced.

## Open questions

No unresolved user decisions. Technical unknowns remain explicit: cross-family live limiters and actual removable work (T94; T93 now provides one-dispatch diagnostics), native lowering and MCG conversion/contraction behavior (T94), and pinned mapped-page accounting (R20/T94). None weakens the targets; the latest user instruction authorizes focused feasibility tests. No demonstrated candidate yet closes the gap.

## 2026-10-17 implementation steering

The user explicitly directed: "Stop measuring and implement." Suspend T85 and
further throughput/profiling runs. Continue source implementation with correctness
checks only; do not claim the unmeasured changes satisfy R4 or weaken quality,
KV, vocabulary, or single-forward requirements. Existing performance evidence
remains the basis for prioritization. Full-spec performance acceptance stays
pending until the user authorizes measurements again.

### Dispatch implementation requirements

- **R14 — Switch lookup:** Remove shared mutex/hash-map work from linear
  dispatch switch reads. Preserve presence-based semantics (including empty,
  `0`, and non-Unicode values) and one cached result per switch, shared by all
  call sites and fixed at that switch's first lookup.
- **R15 — Kernel-name lookup:** Avoid allocating SK2 kernel-name strings for
  supported integer rates 1–8. Preserve variant precedence, exact selected
  names, fallback behavior for unsupported rates, dispatch geometry, buffers,
  and all shader arithmetic. Verify correctness without new timing runs.

### Historical T89/T90 implementation requirements — withdrawn by T91

- **R16 — Contiguous state extraction:** Implement unsigned `extract_bits`
  for the six contiguous 16-bit trellis-state windows in the live MCG helpers.
  Preserve cross-word windows, hash mask/multiplier, half-add context, all
  accumulators, reduction order, weights, and compilation options. Require
  exact raw FP32 equality with the committed pre-change shader and fail-first
  validation before retaining the source change. This was an instruction-lowering
  hypothesis; emitted instruction reduction was never established. No throughput gain is
  assumed; the 18.00/15.50 targets remain pending and are not redefined.

- **R17 — Exact packed-word alignment:** Express the high aligned word as
  `insert_bits(wb >> rsh0, wa, sh0, rsh0)` where `rsh0=32-sh0`, preserving
  the old `(wa<<sh0)|(wb>>rsh0)` bits for all production lane shifts. Keep
  the low aligned word and all extraction/hash/FP operations unchanged. Gate
  retention on the same independent frozen-shader/raw-output and fail-first
  checks as R16; do not infer performance from the source expression count.

### Single-check outcome and production fallback

The user authorized one final short-context verification. The combined T89/T90
binary measured 14.473 tok/s, below the 18.00 target. One sample cannot assign
causality to either change, but neither has demonstrated the benefit required
by AC4. Restore the previously validated production shader; retain the exact
correctness oracles and failed-check evidence. Do not run additional benchmarks
under the one-check authorization. R4 and full-spec completion remain unmet.

## Research amendment — current implementation direction

The user's latest instruction is to research and amend the spec. [Research
findings and primary sources](research.md) govern new work, superseding earlier
unroll/geometry and source-operator proposals. T89/T90 are historical rejected
implementations, not pending requirements to reapply. T87/T88 retain their
correctness-supported dispatch cleanup; no throughput benefit is claimed.

T92 records the research; T93 establishes usable compiler/profiler diagnostics;
T94 inventories the live work and numerical/accounting invariants; T95 selects
one budgeted candidate only if the evidence gate passes; T96 implements and
checks it. T6 remains open. The latest user instruction authorizes focused testing of
feasibility and whether the work is worth implementing; begin with T93/T94,
without resuming the T85 campaign or guessing another shader edit. No spec,
quality, checkpoint, vocabulary or decode-policy restriction is relaxed.

### Tested feasibility — T93

[Focused validation](evidence/t93-tooling/README.md) demonstrated capture/replay
compiler statistics and hardware limiter counters for the actual shipped
Gate/Up dispatch, using macOS 27 `gpucapture`/`gpudebug` and existing tests.
Standalone Metal compiler remains unavailable, but is not required for this
working diagnostic route. Direct comparison passed, generated-kernel hash
corruption failed diagnostically, then the unmutated comparison passed.

This validates the diagnostic stage, not a throughput optimization. One
synthetic-data replay does not prove production streaming behavior or the
11.352 ms saving. T94 distinguished Integer+Complex pressure (85.16% limiter)
from memory units (MMU 12.37%), completed the projection inventory, and verified
zero swap growth across 11.7 GiB physical footprint.

### Candidate selection — T95

T95 evaluated the T94 inventory against R13/R18/R19 and selected Candidate R21:
vectorized `half4` unpack and packed `half2` addition in `extract_v_mcg_32`.
The candidate targets the 48 scalar FP16 additions per thread identified in T93's
compiler profile, without altering the MCG hash constant, fast-math contraction
semantics, or K-partition summation order. T96 implements and validates R21 with
fail-first sabotage testing before measuring throughput impact.

### User authorization update — 2026-10-17

The user has now explicitly authorized implementation beyond T96: rebalance and
two-trip unroll the live Gate/Up K3 fused2 kernel (T104), benchmark 64-token
sustained decode, and continue with profiling/FFN intermediate fusion feasibility
(T105) until the 18.00 tok/s mission target is met. All standing restrictions
remain active. A benchmark with swap growth is observation only and cannot
support a throughput claim.

T105's authorized evaluation may close without retaining a kernel when exact
fusion or Split-K2 has no measured benefit. T106 may prototype either paired
Gate/Up K3 projection with in-kernel finalization or independent low-accumulator
one-column Gate/Up projections with the existing exact finalizer. Both routes
are gated by independent transformed-fp16 parity, fail-first sabotage, and
isolated timing; an opt-in route that loses must not become the production
default.

T107 evaluates a paired one-column Gate/Up GEMV dispatch, which keeps the low
per-projection accumulator count while avoiding the two serial projection
launches measured in T106. It remains opt-in unless exact parity and model
throughput improve.

T108 evaluates one combined launch with one output tile per group across the
concatenated Gate and Up grids. It keeps the one-column accumulator footprint
while making all 2,688 output groups available to the GPU at once.

### Candidate amendment — T114 multi-sign QKV input preparation

The current differing-sign decode route performs input RMSNorm followed by
separate Q/K transforms, plus V where present. T114 tests one 1,024-thread
dispatch that writes the normed input and the distinct Q/K/V transformed
segments. Preserve the existing 256-thread RMSNorm reduction order by assigning
the norm accumulation to the first 256 threads and retaining the 256-way tree;
the wider group is for the independent output transforms. V is optional and
must remain unwritten when the layer has no V input-sign buffer. Exact output
parity and a real-model A/B improvement are required before default routing.
The candidate was initially selected with `KAPLUMBA_QKV_MULTI_TRANSFORM=1`.
T115 measured a repeatable positive gain and promoted it to the default route;
`KAPLUMBA_NO_QKV_MULTI_TRANSFORM` selects the sequential baseline for comparison.

### Candidate amendment — T116 Gate/Up second-trip activation prefetch

The current decode profile attributes about 25.2 ms/token to
`linear_gemv_ishizuki_k3_fused2_2col` (Gate/Up), the largest GEMV family. The
live loop already processes four K tiles per simdgroup iteration across two
`SG*2` trips. Wider manual unrolling is excluded: T2j measured a small loss,
and T81's four-tile candidate failed production raw-f32 parity. T116 instead
tests whether issuing the second trip's aligned activation `half2` reads before
first-trip MCG decode/accumulation exposes useful memory latency overlap. The
packed addresses, MCG operations, four accumulator update sequences, output
mapping, tails, barriers, and math flags must remain unchanged.

The candidate must first match raw FP32 outputs bit-for-bit against the shipped
kernel at boundary and production Gate/Up shapes, write every output from
NaN-prefilled buffers, and fail a targeted fail-first mutation. A rotating,
alternating GPU-timestamped benchmark against the exact same-source baseline
must show improvement beyond same-kernel A/A noise before any production edit.
No end-to-end speed gain is inferred from source scheduling alone; the model
candidate remains subject to the `gpuq try` and memory gates. Evaluate Down/O's
one-column kernel as an independent T116b candidate with its own raw parity and
A/A timing gate; do not combine it with the Gate/Up schedule candidate.

### Candidate amendment — T112 dual-sign post-attention/FFN fusion

The current decode profiler attributes approximately 3.65 ms/token across
60 layers to `post_attn_norm_res`, `pre_ffn_norm_transform`, and
`norm_transform` work. For the measured `Gxma-repacked` checkpoint, Gate and Up
input sign vectors differ, so the existing shared-sign fused path is not
selected. T112 evaluates one exact Metal dispatch that performs post-attention
RMSNorm plus residual add, pre-FFN RMSNorm, and both Gate and Up input
Hadamard/sign transforms. It preserves the intermediate FP16 rounding and
per-transform butterfly order of the current path. The candidate is retained
only if exact parity and an uncontaminated sustained benchmark show improvement;
this local optimization does not replace the 18 tok/s acceptance gate.

### Candidate amendment — T117 O-projection finalization and dual Gate/Up transform fusion

For `Gxma-repacked` with differing Gate and Up input signs, single-token decode
currently executes O-projection GEMV into `scratch.raw`, dispatches
`linear_finalize_simd_sk2` (or `linear_finalize_simd`) to reduce partials and
write `scratch.proj` to DRAM, and then dispatches `post_attn_pre_ffn_dual_transform`
to read `scratch.proj` from DRAM, compute post-attention RMSNorm, add residual,
compute pre-FFN RMSNorm, and perform dual Hadamard/sign transforms. This incurs
an unnecessary DRAM roundtrip (10.75 KB per layer, 645 KB per token) and two
separate GPU dispatches per layer (120 dispatches per token across attention
finalization and dual transform).

T117 fuses O-projection finalization with `post_attn_pre_ffn_dual_transform` into
a single kernel dispatch (`linear_finalize_o_proj_and_dual_transform_sk2` and
non-split `linear_finalize_o_proj_and_dual_transform`). It reduces `raw` directly
into threadgroup `shared_buf[5376]`, preserving 256-thread float accumulation order
for post-attention and pre-FFN RMSNorms, writes `hidden_b` and `transformed` (dual
Gate and Up segments), and completely bypasses the intermediate `scratch.proj`
DRAM write and read.

### Candidate amendment — T118 Overlap host text streaming and detokenization with GPU forward execution

In both interactive chat (`crates/engine/src/chat.rs`) and streaming generation (`crates/engine/src/generate.rs`), the pipelined decode loop previously encoded step N+1, waited for step N's GPU execution to complete via `wait()`, read the predicted token, and then immediately invoked host text processing (`detokenizer.push`, string accumulation, and `on_text(&chunk)` which calls `io::stdout().flush()`). Only after host text streaming completed did the loop stage the sparse embedding row and submit step N+1's command buffer to the Metal command queue (`commit_terminal()`).

Because terminal rendering and `stdout().flush()` make synchronous kernel write syscalls and PTY updates taking 1.0–2.5 ms per token, the GPU sat 100% idle between step N finishing and step N+1 submitting. This introduced an artificial serial latency gap, pulling interactive chat throughput down to 15.4–15.6 tok/s even when the underlying GPU forward path achieved 16.14+ tok/s.

T118 decouples host text streaming from GPU submission: as soon as step N completes and passes the EOS check, step N+1 stages its deferred sparse embedding row and commits its command buffer to Metal immediately (`commit_terminal()`). Host UTF-8 detokenization, text buffering, and streaming callback / stdout flushing then execute concurrently on the CPU while the GPU is executing step N+1. Token identity, greedy and sampled distributions, RNG state, and KV-cache cursor updates are completely unchanged.

