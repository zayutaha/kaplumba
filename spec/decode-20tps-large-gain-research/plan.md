# Technical plan

## Architecture and data flow

Retain input transforms → EXL3 projection → output transforms/normalization → attention/FFN → residual → logits → unchanged sampling. Follow the actual dispatcher rather than assuming a named standalone GEMV owns the workload. The FFN fixture uses `linear_gemv_ishizuki_k3_fused2_2col` with separate gate/up input vectors; all 60 checkpoint gate/up SUH pairs differ in magnitudes even though their sign bits match. Sharing their transforms would change outputs.

Current `linear_repacked.metal:53` already builds 32-bit H/L windows and decodes eight states using two uint4 MCG batches. Current contig4 at line 2019 hoists lane offsets and ring indexes before the K loop. Its four-way unroll covers four K tiles. Actual lane shifts are 3,11,19,27. Eight overlapping states span 37 bits. Preserve multiply `0xCBAC1FED`, mask `0x8fff8fff`, xor `0x3b603b60`, half2 reinterpretation, half sum and conversion, plus original accumulation/reduction order.

The pasted 25-bit quad is a valid four-state local extractor. It does not describe the full current lane schedule. A two-quad adaptation passed an independent CPU ring proof, but failed raw FP32 GEMV identity on the GPU. Root cause remains unresolved; source expression equivalence does not establish compiled rounding equivalence.

## Module touchpoints for future work

| Path | Current behavior | Future authorized implementation would require |
|---|---|---|
| `crates/kernels/src/linear_repacked.metal` | Integer ring extraction and multiple GEMV families | Change only after an exact, measured macro candidate qualifies |
| `crates/kernels/src/linear.rs:2322` | Trace prints each distinct kernel name once | Separate attribution with frequencies/dimensions/timing; instrumentation outside acceptance timing |
| `crates/engine/src/model.rs` | Ordered transforms/projections and sampling flow | Measure true critical path; preserve dependencies and distinct SUH transforms |
| `crates/engine/tests/linear_metal.rs` | Existing correctness entry points | Verify actual selected candidate and mutation sensitivity; cannot assume a reference test covers dispatcher |
| `spec/decode-20tps-large-gain-research` | This handover | Append measured gates and amend design before implementation |

## Interfaces and layout

This research changes no interfaces or on-disk formats. Future repacking must first specify exact reconstruction, startup cost, memory footprint, format/version and rollback. No extra decoded 16-bit full-model copy fits the standing memory budget. A physical-memory expansion must be measured rather than inferred from ru_maxrss.

## Candidate selection and sequencing

1. Obtain healthy residency and rebuild one pinned binary. Establish fresh chat baseline and dispatch critical path. Existing historical gate/up+down attribution dominates, but is not a current Amdahl fraction.
2. Keep already-tested negative candidates closed unless materially different evidence emerges: direct codebook LUT, 16-bit limb arithmetic, deep unrolling, tensor-base alignment, and pasted contig4 replacement.
3. Investigate larger exact transformations: coordinated tiling/register reuse across the actual fused FFN family; exact dual-input transform fusion; or a proven alternative decoder representation. Each starts with a bounded independent prototype and measured cost budget. These are research avenues, not proven implementation recommendations. Transform fusion alone has no evidence of a 21 ms saving.
4. Require a candidate-local improvement sufficient for measured Amdahl fraction, raw identity and mutation gates before drafting concrete engine tasks. For accelerated fraction 0.8 a 1.6× local speedup is required; 0.55 requires 2.2×.
5. Amend this plan with qualified algorithm, exact source changes and pipeline lifecycle. Then implement one small task at a time in another authorized phase.
6. Validate full-model short-chat acceptance and longer contexts; retain only a reproducible win with unchanged outputs and memory.

## Risks and fallbacks

GPU compiler context may alter floating-point contraction despite untouched accumulator text. Synthetic buffers are smaller than the model and do not establish DRAM saturation. Existing swap invalidates resident-model estimates. Register staging/unrolling may reduce occupancy. No disassembly was available: the installed Metal driver compilation worked, but the command-line MetalToolchain was missing. Hardware issue/dual-issue claims remain unverified. Fall back to unchanged production kernels for every rejected candidate.

## Requirement → task mapping

R1/R2 → T1; R3 → D0/T2; R4 → D0/T2; R5 → T3; R6 → T4; R7 → T5; R8 → D0 and every subsequent task. T2 must produce a qualified concrete design before T3; do not turn an open research avenue into a promised speedup.

## D1: second source audit and larger prototypes

The user's follow-up asks for another project-wide investigation. Extend this existing research scope with byte-aligned exact repacking, packed half arithmetic, pipeline descriptors, original-shader grid sweeps, next-iteration prefetch, masked SIMDgroup matrix arithmetic, contiguous field extraction and local quad word sharing. Preserve the same numerical and performance requirements. Indexed quad sharing produced an exact incremental local improvement; no candidate passed the large-gain qualification gate.

The current FFN fused dispatcher launches `(tiles_a + tiles_b)/2 = 1344` groups for K5376,N21504 with gate/up inputs separated by stride5376. D0 used 672 groups; its raw-output tests still exercised the loop and both projections, but its performance measurements were not the default grid. D1 uses 1344 and records the discrepancy explicitly.

Masked matrix arithmetic is a different design from ordinary multi-token GEMM: rows encode four existing lane partial sums for one activation vector. A small four-term dot primitive was exact, and the complete prototype matched a strict-math reference exactly. It differs from the current fast-math kernel and includes rounded FP16 differences on the large fixture. Reject it under the agreed contract; do not route production into it based on primitive tests.

The prefetch control uses identical source with fastMathEnabled true/false. Mismatches disappear relative to the strict reference, but the strict reference itself differs from the current reference. Therefore changing compiler flags globally is not an exactness fix for this task. Recovering the current operation sequence requires further compiler or per-site numerical evidence before a matrix or prefetch implementation can qualify.

R9/R10 → D1/T2/T3. The next useful application measurement is T1 when gpuq reports enough memory; continue preparing the pinned build and evidence while waiting.
