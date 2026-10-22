# One-word SIMD-shuffle K4 decode experiment

## Goal

Measure whether K4 prefill can reduce per-lane packed-weight load instructions by loading each lane's current trellis word once and obtaining the preceding word with an intra-SIMD-group shuffle. Preserve bit-for-bit outputs and keep the experiment forced-only until exactness and timing gates pass.

## Non-goals / restrictions

- No quantization, reduced precision, approximate math, changed K accumulation order, quality loss, skipped work, or changed EXL3 storage.
- No changes to model weights, KV, default route, admission/pinning, one-shot/server routes, K3, or K8 head.
- No added model-sized or context-sized buffers; keep fixed scratch and existing 32x64/4SG mapping.
- No forced model loading. A full-model A/B is allowed only after the synthetic gate and healthy normal memory admission.
- Keep `simd_shuffle` within the 32-lane SIMD group; do not access across threadgroups.

## Requirements

1. Add an off-by-default clone of the production K4/MCG 32x64/4SG route. The clone loads one `trellis_word` per lane for each packed tile and reconstructs the previous lane word with `simd_shuffle`; preserve the ring mapping `j0=(lane+31)&31`, `j1=lane` including lane-zero wrap.
2. Preserve MCG conversion, FP16 operands, FP32 accumulators, per-output ascending K accumulation, output mapping and finalization exactly. Do not add barriers or buffers unless the protocol requires them and demonstrates no added hot-path overhead.
3. Prove raw FP32 and finalized FP16 bit equality across all eight installed checkpoint projection shapes, Q=14,16,24,26,28,29,32, packed offsets, guards, tails, and actual dispatch. Q33 and non-K4/ineligible shapes must fall back.
4. A fail-first mutation of the production dispatch identity must make the candidate-specific test fail with a diagnosable observed/expected variant.
5. Run two independent warmed, interleaved, checkpoint-weighted A/B/A tests against 32x64/4SG at Q=14,16,24,26,28,29,32. Use rotating weight buffers and A/A controls; report per-shape medians, range, MAD, weighted totals, and A/A spread.
6. Keep only if every tested Q improves by more than `max(5%, weighted A/A spread)` in both runs. Otherwise remove the candidate kernel, selector, pipeline, and tests while retaining evidence.
7. After synthetic qualification, an end-to-end test may run only under healthy normal admission. Compare exact outputs and first-visible TTFT using the parent spec's frozen fixtures and 10-run acceptance. Synthetic speed is not a TTFT claim.

## Acceptance criteria

This experiment completes when it either passes the exactness and two-run speed gates and remains forced-only, or is removed with the failed gate and evidence recorded. The parent <300 ms TTFT requirement remains open until end-to-end acceptance passes.

## Open questions

None; the parent TTFT spec defines the target, exactness, checkpoint, hardware, and deployment restrictions.
