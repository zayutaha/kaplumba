# Decode research reset — 2026-10-17

## Decision

Keep the 18.00/15.50 tok/s targets and exactness restrictions. Stop selecting
shader edits by source operator count or repeating rejected tuning sweeps.
The next engineering work is to establish an applicable machine-level cause
and a credible per-token saving across the live projection families. There is
no demonstrated implementation that closes the target gap yet. This research
uses external primary sources and existing local evidence; no new performance
run or model load was performed.

## What went wrong

1. **Correctness was mistaken for progress toward throughput.** T89/T90 proved
   equivalent bit extraction, but neither identified cheaper emitted code.
   `extract_bits` and `insert_bits` specify results, not native instruction
   counts. Their combined single check was 14.473 tok/s; it proves neither
   benefit nor which change caused a difference. T91 restored the pre-change
   production shader, retaining regression oracles. Language reference:
   [MSL specification, §6.4/Table 6.2](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf).
2. **The proposed work did not explain the required saving.** Dispatch lookup
   cleanup and bitfield spelling changes had no supported route to removing
   11.35 ms/token. They must not be described as delivery of 18 tok/s.
3. **Historical diagnoses were reused after their premises changed.**
   `spec/decode-ceiling/findings/WHERE-THIS-STANDS.md` contains an old CPU
   sampler diagnosis, 64-bit extraction claims, categorical bottleneck claims,
   and later corrections. Current sampled decode has a device sampler and
   pipelining; the hot 3-bit helpers use 32-bit aligned words. Those historical
   numbers are hypotheses about their original revisions, not current counters.
4. **Different execution modes were compared too freely.** `KAPLUMBA_DECODE_PROFILE` disables
   the pipelined branch (`generate.rs:1019`). The legacy GPU-profile pair
   instead forces synchronous sparse embedding and drains GPU stamps inside
   `forward_step_pipelined` (`model.rs:4557–4571,4653`). T77 includes prefill, tiny
   compiler/profile calibration cases, and the actual sampled forward. An
   argmax calibration row or a profile with two output tokens is not the
   acceptance workload. In particular, the initial pipelined timer starts after
   the forward encoder returns (`generate.rs:1059`); a profiling drain can
   complete that work before the clock starts. This explains why a tiny
   profiled run can print absurd throughput without proving fast inference.
   Instrumented family times guide priorities; they do
   not sum into an uninstrumented performance prediction.
5. **The diagnostic gate was not enforced.** T86 explicitly left emitted
   instructions and limiters unavailable. Implementing T89/T90 anyway bypassed
   the reason for that gate. A missing compiler component does not turn a
   source-level guess into hardware evidence.

## The size of the problem

The stored T79 results are useful reference observations, **not accepted
resource-compliant results**: system swap grew during that series. They also
used QKV SG4 and interleaved one-column SK2 opt-ins, rather than default routing.
See [T79 summary](evidence/candidate/t79-combined-sg4/summary.txt).

| Context at decode start | Stored T79 median | Derived step time | Target step time | Required reduction |
|---|---:|---:|---:|---:|
| 512 | 14.946 tok/s | 66.908 ms | 55.556 ms | 11.352 ms |
| 16,384 | 13.345 tok/s | 74.934 ms | 64.516 ms | 10.418 ms |

Reciprocals of reported median rates are shown; these are not a fresh trace.
Short-context throughput must rise about 20.4% relative to T79. A 1% local
kernel win is a much smaller full-step improvement.

The actual sampled-forward block in [T77](evidence/t77-current-step-profile.txt)
reports Gate/Up 24.784 ms, down 12.861, QKV 8.903, QK 2.084, O 7.124,
head 4.002, attention 3.155, and sampler 0.365. GPU own total is 67.431 ms;
profiled wall span is 75.692 ms. Include both QKV and QK families. Gate/Up alone
would need roughly **45.8% lower latency**, or Gate/Up plus down roughly
**30.2% lower latency**, to supply the entire 11.352 ms reduction, if these
intrusive diagnostic proportions carried over. These are prioritization
calculations, not an additive production latency model. Removing the entire
0.365 ms sampled-head phase would not close the gap. T82's actual long-context
forward reports 14.688 ms attention: attention matters more at 16k, but an
attention-only fix does not solve the short target.

T86 paired full-minus-load medians are 0.0709585 ms Gate/Up and 0.03941875 ms
down. Multiplying each by 60 gives an illustrative total 6.623 ms, **not a
recoverable saving, an MCG cost, or an upper bound**. The controls change
extraction, accumulation, dependencies and register demand. They establish a
live-path difference and motivate diagnosis; they do not establish integer
issue saturation. See [T86 summary](evidence/t86-mcg/summary.txt) and its notes.

The byte ledger is a lower-bound model, not DRAM transactions. Copy bandwidth
is a conditional traffic floor, not a compute roofline for compressed GEMV.
Memory and arithmetic overlap, so a time remaining after a traffic floor is
not an independently additive allowance for all arithmetic. Conversely,
reaching the copy rate is not evidence that integer work will fit under it.
18 tok/s is below a traffic-only bound; that alone proves neither feasibility
nor impossibility under the existing exactness contract.

## What external research actually supports

### Apple family 9: diagnose utilization, stalls and cache pressure separately

Apple describes separate limiter and utilization counters, an occupancy
manager, and L1-backed registers/threadgroup/stack storage. Low occupancy can
coexist with a saturated execution unit; increasing it then need not help.
The GPU debugger also offers shader instruction/cost analysis. Therefore an
isolated timestamp and a source instruction tally cannot establish whether
our live kernel is limited by integer issue, dependency latency, or cache
pressure. T86's public API exposing only timestamps does not establish that
Xcode's profiling tools have no additional diagnostics. Actual availability
on this machine still needs verification. [Apple profiling talk](https://developer.apple.com/videos/play/tech-talks/111374/).
Apple explicitly includes M4 in [Apple GPU family 9](https://developer.apple.com/documentation/metal/mtlgpufamily/apple9).

Apple also explains that manually caching device data in threadgroup memory
can duplicate storage using the same cache hierarchy on family 9. Moving more
loads earlier or staging more data is not automatically beneficial. Any such
change needs evidence about its resource tradeoff. Smaller types can reduce
resource demand, but our exactness contract controls whether a substitution
is legal. [Apple shader guidance](https://developer.apple.com/videos/play/tech-talks/111373/).

The newer [Metal Performance Primitives guide](https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf),
pp.4–8, introduces M5 neural-accelerator GEMM and discusses direct accesses,
occupancy and synchronization. Its M5 tensor examples and tile suggestions
are not an M4 EXL3 GEMV recipe. Do not transplant CUDA staging machinery or M5
accelerator performance claims into this plan.

### ExLlamaV3: the fast path has a different arithmetic contract

At upstream commit `058b8630fd081f3ff46fce6246955b157c3a2e3b`,
[exl3_gemv_kernel.cuh](https://github.com/turboderp-org/exllamav3/blob/058b8630fd081f3ff46fce6246955b157c3a2e3b/exllamav3/exllamav3_ext/quant/exl3_gemv_kernel.cuh#L3-L22)
describes direct packed-word streaming, lane exchange or shared staging, and
FP16 MMA accumulation periodically folded into FP32. Lines 339–402 implement
the two extraction variants; lines 405–418 perform MMA and folding.
**Inference for this project:** the extraction ownership is an idea to audit,
but the accumulator path is not a drop-in replacement for ordered raw-FP32
identity. Porting it would first have to demonstrate that identity; similarity
of final text or perplexity cannot waive R2/AC3. Current Metal already shares
packed words through quad shuffles, so lane exchange itself is not new here.
No port or benefit is claimed.

[codebook.cuh](https://github.com/turboderp-org/exllamav3/blob/058b8630fd081f3ff46fce6246955b157c3a2e3b/exllamav3/exllamav3_ext/quant/codebook.cuh#L5-L15)
uses CUDA-specific boolean lowering and documents compiler-dependent choices
for multiplication. Its MCG pair decoder, lines 55–63, returns a half add.
Our T86 oracle work already found a CPU/GPU intermediate-rounding distinction.
Before borrowing arithmetic identities, inventory actual production conversion
and contraction behavior; do not silently force upstream rounding or change
Metal math flags. No assertion of a production precision bug follows.

### MLX/OMLX: distinguish affine quantization from MCG

The durable checkout `reference/omlx` exists at HEAD
`3f2d07e8dff257119329e0a2e9821df81182f05d`.
`omlx/custom_kernels/bonsai/csrc/quantized.h:878–980` uses affine scales/biases,
FP32 accumulation and SIMD reduction; `:1149` begins its wide QMV variant.
[Current upstream quantized.h](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/kernels/quantized.h)
was also inspected (retrieved 2026-10-17; SHA-256
`040ee89ae58555104ff0edfbb1546f15bca4e372fab4350ed613f66ab3c2d393`).
**Inference:** packing/load ownership and dispatch shape are relevant design
references. Affine QMV arithmetic does not remove our trellis/MCG decoder,
and its reduction order is not proof of raw parity with our path. Multi-row
weight reuse does not transfer to one-token autoregressive execution without
changing the workload. Do not propose batching or another blind tile sweep.

## Memory evidence correction

T77 raw `/usr/bin/time -l` reports **1,171,859,992** peak-footprint bytes, not
**11,718,599,992** previously transcribed into the task and notes. T91 reports
1,498,491,992 footprint bytes, 13,140,459,520 maximum resident-set bytes, and
12,046,221,312 locked file-page bytes. Preserve all literal fields.

Apple explains that clean read-only mapped pages can be resident without being
charged to process footprint; resident size and footprint answer different
questions. [Apple memory accounting](https://developer.apple.com/videos/play/wwdc2022/10106/).
Our weight views are shared no-copy buffers over file mappings
(`weights.rs:405`); the pinned pages remain read-only/file-backed (`:931–970`).
**Inference:** low footprint relative to locked mapped bytes is not, by itself,
a broken measurement. It also does not prove that the physical model working
set is only 1.5 GB. The exact accounting of pinned GPU-accessed mappings still
needs reconciliation. The old T82 note calling its low footprint inherently
inconsistent is superseded by this finding.

Keep AGENTS.md's required physical-footprint report and zero-swap rule. Add
resident pages, successful pinned-page ranges and backing/alias information,
and system memory/swap before and after; do not sum overlapping aliases or
assume maxima occurred simultaneously. A footprint-only pass is insufficient
to establish the model's complete physical working set. No memory-policy or
weight-residency change is authorized by this research.

## Revised sequence and stop rules

1. **T92 (this research):** reconcile evidence applicability and external sources,
   preserve the targets, and withdraw unsupported native-instruction claims.
2. **T93 (complete):** establish a usable compiler/profiler route. The attempted Metal
   Toolchain download failed before downloading because Xcode's simulator
   plugin cannot load CoreSimulator. Check installed tooling and a minimal
   synthetic compute capture first, without a model. Do not reinstall Xcode,
   change system frameworks, or infer instruction counts from LLVM IR alone.
   Native compiler statistics and limiter time series are now available via
   macOS 27 capture/replay; see the completed validation below. Standalone
   disassembly remains unavailable. A failed route is not a reason to guess.
3. **T94:** make a live projection work inventory from current source and
   available compiler diagnostics: words loaded/exchanged, integer operations,
   dependencies, FP conversions/updates, partial stores and registers/spills.
   Cover Gate/Up, down, QKV/QK/O and head separately. Separate static findings
   from runtime hypotheses. Reconcile exact MCG rounding with the frozen
   baseline; preserve production math flags and FP update sequence.
4. **T95:** choose at most one candidate with a source-backed mechanism, an
   applicable observed limiter, latency budget, exactness proof, and a stated
   falsifier. If issue-limited, remove actual emitted work; if latency/cache
   limited, address that specific dependency/footprint without changing the
   ordered FP updates. A small local win may contribute, but must be sized as
   such. Do not reopen T52–T84 sweeps, full-half expansion, random codebook LUTs,
   or old 128-byte-padding theories without new evidence overturning the
   recorded rejection. Do not invent an algorithm just to keep editing.
5. **T96:** implement only the selected, documented candidate, retain an
   independently frozen production oracle, and perform fail-first checks.
   The subsequent user instruction explicitly requests testing whether this
   plan works and is worth implementing. Focused feasibility checks are now
   authorized, starting with tooling and isolated tests. Use existing controls
   and candidate-only model acceptance only after a concrete candidate clears
   the gates, with five samples/context and resource checks. Do not
   repeat established model baselines or label intrusive profiles acceptance.

If the available evidence supports no candidate, record the missing cause and
keep performance acceptance open. Do not promise 18 tok/s from a copy roofline,
lower the targets, relax quality, or substitute another speculative source edit.

## Focused validation after the research amendment — T93 complete

The user requested actual testing before implementation. [T93 evidence and
exact commands](evidence/t93-tooling/README.md) now establish a usable diagnostic
route. The Metal compiler component is absent. Instruments completed an
existing control workload but exported no compute limiter/shader sample rows;
that route did not satisfy the diagnostic gate.

Further primary-source research and installed man pages identified macOS 27's
`gpucapture` and `gpudebug`. Using an existing production-path test, without
editing product code, captured the actual shipped Gate/Up PSO at K=5376/N=21504,
1008 groups × 256 threads. GPU replay profiling succeeded. The compiler reports
502 instructions, 52 temp registers, 32 uniform registers and zero spilled
bytes. Timeline averages: Integer and Complex limiter/utilization 85.16/65.30%,
Integer and Conditional 62.50/48.04%, instruction-throughput 87.78/28.64%,
occupancy 31.35%, occupancy-manager target 35.02%. Compiler statistics are not
dynamic operations/code, and limiters are not additive. This is a single
synthetic-data dispatch under replay, not whole-model streaming evidence.

The direct raw comparator passed, its generated-kernel multiplier corruption
failed at the production Gate/Up shape/index 0, and the unmutated comparator
passed again. This validates that comparison, not exhaustive arithmetic
coverage. The capture process also passed its comparisons and exited; the
replay session was explicitly terminated. No model was loaded.

**Decision:** the diagnostic stage is tested and useful; spending further time
repairing Xcode before investigating is unnecessary. Focus T94 on Integer and
Complex work/dependencies and managed occupancy, then contrast other live
projection families with the same capture mechanism. Do not assume every
integer operator competes for the same resource or that more occupancy helps.
No removable work or target-closing candidate is established yet, so a product
rewrite is **not implementation-ready** and 18 tok/s is **not ensured**. The
next candidate must earn its T95 gate using actual diagnostics and a bounded
validation experiment, rather than another source-only performance promise.
