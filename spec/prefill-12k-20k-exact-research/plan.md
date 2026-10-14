# Plan

## Architecture and data flow

Current prefill processes fixed-size chunks through 60 layers. Each layer transforms activations, executes EXL3 GEMMs, writes K/V and positions, performs online attention, and executes the MLP. Only the final chunk runs the vocabulary head. Inventory the actual Gxma-repacked path before transferring conclusions from earlier checkpoints.

First qualify skipping entirely masked key tiles in full-attention prefill. Keep tile boundaries and every live tile's operation order. Prove a whole threadgroup can skip together, including multiple blocked queries, tails, ring position order, and optional key-range passes. Test raw FP32 online state before normalization as well as FP16 outputs. A candidate that changes either is rejected. Investigate prefill kernel eligibility/layout specialization as a separate candidate if evidence justifies it.

The standalone shipping-source GEMM probe qualifies the existing `linear_gemm_mma_regpipe` directly at permutation mode 1: exact raw FP32 at all tested row tails and three production matrix sizes, with 4.0–5.2% median kernel time savings across 16 ABBA pairs. Extend eligibility for REGPIPE only; leave 4SG and K32 mode-1 fallbacks unchanged because both measured slower. No shader rewrite or new scratch is needed for this step. Verify the actual Rust dispatcher, raw buffer and finalized FP16 values, and deliberately break both routing and the candidate's next-tile indexing before claiming coverage.

## Touchpoints

| Path | Current behavior | Future candidate change |
|---|---|---|
| `crates/kernels/src/attention.metal` | Full flash path computes masked tile QK/PV before applying masks | Uniform tile liveness gate; identical live body |
| `crates/kernels/src/attention.rs` | Selects full/sliding families, query blocks, and optional passes | Preserve family selection; add production observability/tests if required |
| `crates/kernels/src/linear.rs` | Repacked mode 1 excludes REGPIPE despite its layout-aware address helper | Admit mode 1 only for qualified REGPIPE at integer-3/MCG; preserve other fallbacks |
| `crates/engine/src/model.rs` | Chunked GPU prefill and cache lifecycle | Preserve flow and scratch; future production quality/attribution hooks only if needed |
| `crates/engine/tests/` | Existing correctness and profiling gates | Future mutation-sensitive production-path checks |
| This spec folder | Research only | Findings, probe source, raw evidence, and implementation handover |

No external interfaces, weights, cache formats, or on-disk model layouts change in this research.

## Sequencing

R0 inventory/reference research → R1 baseline → R2 candidate correctness and negative controls → R3 paired timings → R4 finalize qualified recommendation. The user's subsequent scope expansion authorizes I1–I5 after qualification, in separate small commits. Prioritize whole masked flash tiles, query staging transpose, and direct colmajor REGPIPE qualification; reject unprofitable candidates rather than implementing a wishlist.

## Risks and fallbacks

Skipping masked operations can affect signed zeros, non-finite values, compiler optimization, or pass state. Threadgroup barriers require a uniform decision across all SIMD groups. Cache positions must not be assumed sorted. A nominal speedup can be eliminated by predicate overhead, branch imbalance, or a small attention share. Keep the baseline and reject unsupported candidates. Profile instrumentation is attribution, not acceptance timing. Paging or other GPU work invalidates performance comparisons.

## Requirement mapping

R1→R0; R2→R1; R3→R0; R4→R2; R5→R2/I1–I3; R6→R3/R4; R7→I3–I5; R8→R4.
