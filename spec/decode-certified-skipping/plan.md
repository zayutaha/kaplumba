# Technical plan

## Architecture and data flow

Unchanged checkpoint → exact weight reconstruction → conservative block summaries in memory. At decode: actual transformed input → contribution bounds → certificate → identical stored result or original baseline evaluation. No persistent checkpoint change or sidecar format in the initial study.

First study ordinary linear projections and the gate/up/GELU boundary. Summaries may store outward-rounded block norms/extrema; candidate block sizes are experimental variables. For unread block B, `|dot(w_B,x_B)| <= ||w_B||_2 ||x_B||_2` is a starting real-arithmetic enclosure, not a certificate for the shipped kernel. Tighten only with proved inequalities and include summary rounding.

The certificate must bound baseline execution error and propagate intervals through the existing transform/fusion chain to a real storage boundary. Accept only when every value in the enclosure produces one stored bit pattern under the actual conversion rules. Saturated GELU may offer a wider acceptance region, but no zero-rate or saving is assumed. Hadamard mixing can eliminate sparsity and couple outputs; a zero before a transform does not license skipping packed weights after it.

When only some outputs certify, require a separate proof that unresolved outputs still reproduce the original reduction order and rounding. The simplest safe fallback reruns the original whole operator with original inputs and scratch. Charge its duplicate work. Do not continue a reordered partial sum and call it equivalent.

## Budget and early rejection

Historical inputs: `../decode-20tok-crux/crux.md` §1–3 reports 12.058 GB weights, 2.181 GB KV at 16k, and ~245 GB/s sustained synthetic streaming. Revalidate these against the pinned baseline; synthetic bandwidth is an optimistic planning ceiling, not achieved EXL3 bandwidth.

At 22 tok/s, total budget is 45.455 ms. Reserving an illustrative 5 ms for non-streaming work gives `245 * (1/22 - 0.005) = 9.911 GB/token`. Against 14.239 GB this requires >=4.328 GB net savings: 30.4% of total traffic, or 35.9% of weights if KV remains unchanged. Summary reads consume this allowance. The 5 ms reserve is an assumption to replace with measurements, not a measured certificate cost.

Sensitivity: at 200 GB/s with the same reserve, allowance is 8.091 GB, requiring 6.148 GB savings. Even eliminating the entire 2.601 GB down projection is insufficient at the optimistic 245 GB/s budget. Avoid building a production kernel around an isolated attractive skip rate.

Stop if (a) a sound certificate cannot be specified for actual floating-point execution, (b) optimistic physical-read savings fail the budget, or (c) certificate/fallback overhead consumes the savings. Record a negative result without promising another route.

## Touchpoints and interfaces for future work

| Path | Current responsibility | Intended research touchpoint |
|---|---|---|
| `crates/engine/src/weights.rs`, `exl3.rs` | Load/reconstruct quantized weights | Exact summary derivation; metadata validation |
| `crates/engine/src/model.rs` | Dispatch transforms and fused projections | Identify real storage boundaries and baseline fallback |
| `crates/kernels/src/linear.rs`, `linear.metal` | EXL3 GEMV, fused MLP, finalization | Certificate feasibility and physical read granularity |
| `crates/kernels/src/elements.metal` | GELU and element operations | Bound actual activation/rounding semantics |
| `crates/engine/src/sampler.rs` | Token selection and RNG | Observe equality; preserve implementation |
| `crates/engine/tests/` | Engine tests | Future proof controls and adversarial comparisons |

Conceptual result: `Certified(stored_bits)` or `Fallback(reason)`. Metadata binds checkpoint content, tensor shape, codec, block layout, and certificate version. Initially ephemeral; a persistent format requires a spec amendment first. Research counters record certified blocks, actual avoided byte ranges, summaries read, duplicate work, and certificate time; disable timing-distorting counters in final throughput runs.

## Sequence, risks, and requirement mapping

| Task | Dependency | Requirements |
|---|---|---|
| T1: Pin baseline and define certificates | None | R1–R3, R6 |
| T2: Optimistic omission/traffic study | T1 proof gate | R4, R5, R7 |
| T3: Real-path certificate prototype | T2 budget gate | R2–R4, R6–R8 |
| T4: End-to-end decision | T3 correctness gate | R1, R4–R8 |

Principal risk: dense, cancellation-heavy dot products leave bounds wider than a rounding bin until nearly all weights are read. Metadata, output coupling, warp divergence, extra passes, and fallback rereads can erase nominal savings. Default fallback is the unchanged engine; no approximate mode.
