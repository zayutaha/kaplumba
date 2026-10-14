# Ordinary decode: large-gain qualification

## Goal

Qualify a quality-preserving ordinary-decode optimization for current Gxma-repacked chat that can move short-chat throughput from an illustrative 14 tok/s to at least 20 tok/s. This deliverable is a research specification and isolated probe evidence, not an engine implementation. No tested candidate presently qualifies. Another model must satisfy the gates below before committing a performance change.

## Agreed scope

Current branch was audited at `3b1df1c51a166cea3e9fe1226de1b9a70709201f`. The user confirmed this follow-up scope and folder creation: ordinary decode only, short chat first, 2k/8k/16k where supported, exact FP32/FP16 and same-seed token identity, temporary tests and spec documents only. Subsequent “Try this” requests evaluation of the pasted contig4 proposal within that scope.

## Non-goals / restrictions

- No product, engine, shader, test-suite, reference, checkpoint or dispatch changes in this research deliverable.
- No speculation, request batching, KV quantization, approximation, quality loss or altered sampling/RNG consumption.
- Preserve raw FP32 GEMV outputs and derived FP16 outputs for integer-only changes, and identical greedy and fixed-seed sampled token IDs.
- No performance claim from source cleanup, mathematical equivalence, synthetic throughput alone, or rounded FP16 equality alone.
- Preserve fixed scratch ownership, memory budget, and online attention; no context-sized score matrices or retained graph/pool scratch.
- Never load two models. Use gpuq and isolated build directories. Do not terminate user processes.

## Requirements

1. Establish the actual default chat dispatches on the pinned build. Record model/checkpoint identity, environment overrides, dimensions, per-stage time and critical path. `KAPLUMBA_TRACE_GEMV` identifies distinct names only; it does not provide frequencies or GPU timing.
2. Account for useful packed weight bytes from actual executed projections. Header inventory is a first estimate, not physical DRAM traffic. Report tok/s and useful bytes/end-to-end decode second separately. Chat includes the first prefill-produced token in generated tokens while excluding prefill time; count actual one-row forwards for the weight-byte numerator and also report the CLI rate.
3. A 14→20 result must save at least 21.428571 ms/token from a 71.428571 ms baseline. Quantify accelerated fraction and required local speedup before choosing a candidate.
4. Reject the pasted four-state contig4 mapping as an implementation of the current eight-state kernel. Keep all eight states, MSB-first extraction, ring wrap and the original floating-point contract.
5. Before performance qualification, compare raw FP32 outputs, derived FP16, full tile reconstruction, adversarial activations, K-loop/tail boundaries and production pipelines. Deliberately sabotage the tested entry point and observe a diagnosable failure.
6. Require at least 10 interleaved A/B pairs after warmup, identical prompt/tokens and clean isolated builds. Report paired medians, ranges and A/A noise. Time end-to-end decode with tracing disabled; use separate attributed runs for diagnosis.
7. Short-chat acceptance is ≥20 tok/s ordinary decode and a gain beyond measured noise; run 2k/8k/16k regression checks where supported, plus greedy and fixed-seed sampled identity. Unsupported contexts must be reported, not silently omitted.
8. Preserve reproduction commands, probe sources, failures and limitations in documentation. A rejected candidate must not be marked implemented or accepted.
9. Audit prior claimed hardware ceilings against the current implementation. A 37-bit lane window is not a proof that two scalar word loads or a particular layout are optimal. The union across all lanes is 768 ring bits, not 37.
10. Isolate compiler floating-point settings when a mathematically equivalent integer or load rewrite fails raw identity. A match against a strict-math reference does not satisfy identity against the current fast-math build.

## Acceptance criteria

Research acceptance: source contracts audited, isolated experiments run, mutation controls recorded, results and reproducible source delivered; code remains unchanged. This is achieved by D0 after documentation verification.

Performance acceptance: requirements 1–7 demonstrated on the full resident model. **Not achieved.** No prototype in this evidence supports a 43% end-to-end throughput increase. D0 lacked a fresh model run. D1 subsequently loaded the model on the user’s explicit instruction despite the warning, with no measured swap growth. Fresh short-chat baseline is14.91–15.01 tok/s (three unprofiled turns median14.98). The indexed quad prototype is an incremental local win, not an end-to-end20 tok/s result; context and application A/B gates remain outstanding.

## Open questions

Product scope is settled. Research questions remain: fresh critical-path attribution under healthy memory residency; the exact compiled arithmetic sequence of the current fast-math kernel; and which larger exact algorithm/layout transformation can meet the required gain. D1 controls establish that changing floating-point compilation settings changes the reference and removes the prefetch mismatch; they do not identify individual machine instructions. These are explicit experimental unknowns, not assumptions or requests to relax quality.
