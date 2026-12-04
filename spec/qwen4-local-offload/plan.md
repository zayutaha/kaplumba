# Plan

## Architecture and data flow

Use checkpoint revision `85a51187d937d87d799be9a10fa30732ee31432c`; shard 2 includes the n-gram table. The current Qwen4-capable llama.cpp build maps weights from the GGUF, reads n-gram rows lazily from SSD, and keeps a bounded hot-expert cache on Metal while the remaining experts are CPU-backed. Requests run single-stream. The existing macOS guard measures `phys_footprint`, kills a run above 12,000,000,000 bytes, and records the peak. BF16 KV stays unchanged.

The tuning loop separates storage/cache policy, prefill batching, and verified speculation. First establish repeated same-machine runs with identical prompt and output token IDs; then vary one setting at a time. Interleave candidate and control runs. Accept a change only when exact greedy token IDs match, measured prefill/decode improve beyond run spread, and footprint remains under cap.

## Reference findings and integration boundary

- Splash source describes bounded direct expert reads and layer-wise prompt reuse. Use as a design reference; do not modify `reference/splash`.
- Strata's Q4 guide uses a different GPU/runtime and reports no directly comparable M4 Pro result. Its expert residency and prompt grouping are hypotheses to measure here, not expected numbers.
- The per-layer-experts llama.cpp fork documents SSD-direct cache-miss reads, parallel readers, GPU keepalive, direct router IDs, and an optional expert-major sidecar. Its Oct 2026 Qwen4 implementation does not load the current Q4 XL GGUF schema (`hc_attn_down.weight` mismatch), and the sidecar needs more disk than is free. Treat this fork as read-only research; adapt only compatible mechanisms to the current Qwen4-capable source after a code/compatibility review.
- The user-requested targets are 90 generated tokens/s and 800 prompt tokens/s. No lower intermediate profile is considered completion.

## File/module touchpoints

- `spec/qwen4-local-offload/serve-llama.sh`: reproducible guarded profile and configurable cache/server settings.
- `spec/qwen4-local-offload/probe-llama.sh`: streamed TTFT, timings, text, and greedy token IDs.
- `spec/qwen4-local-offload/evidence/`: immutable benchmark logs, token-ID comparisons, and reference measurements.
- `crates/engine` and the external llama.cpp build are potential implementation locations only after a compatible path is identified; no product hot-path change is approved by this plan without a measured improvement and exact-output proof.
- `spec/qwen4-local-offload/{spec.md,plan.md,tasks.md,implementation_notes.md}`: acceptance, design, task status, and handover notes.

## Sequencing and mapping

1. Validate the pinned model and guard (R1 → T1/T2).
2. Establish repeatable baseline, token parity, memory, TTFT, prefill and decode (R2/R3 → T3).
3. Compare Splash Strata and llama.cpp fork mechanisms; check current-format compatibility and disk/memory needs (R3/R5 → T4).
4. Apply and A/B one compatible mechanism at a time, retaining only exact-output wins (R2/R3/R5 → T5).
5. Continue against both numeric targets; record an evidence-based limit if not reached (R5 → T6).
6. Evaluate oMLX separately only if its available model format and memory behavior can meet the same cap (R4 → T7).

## Risks and fallbacks

- SSD-direct reads can reduce page-cache competition while increasing random I/O overhead; compare cold and warm runs and keep mmap as fallback.
- Large batches can evict decode-hot experts or raise prefill memory; tune separately and measure both phases.
- Speculative drafting can change output or lose speed; exact token-ID mismatch rejects it.
- Older forks may not parse current GGUF tensor schemas. Do not coerce model metadata or rename weights to force loading; skip incompatible fork and port only isolated algorithms after reviewing current interfaces.
- The 90/800 targets may exceed this hardware/model/storage envelope; never hide a shortfall with a different quant, KV type, or memory cap.
