# Plan

## Architecture and data flow

Use checkpoint revision `85a51187d937d87d799be9a10fa30732ee31432c`; shard 2 includes the n-gram table. The current Qwen4-capable llama.cpp build maps weights from the GGUF, reads n-gram rows lazily from SSD, and keeps a bounded hot-expert cache on Metal while the remaining experts are CPU-backed. Requests run single-stream. The existing macOS guard measures `phys_footprint`, kills a run above 12,000,000,000 bytes, and records the peak. BF16 KV stays unchanged.

The tuning loop separates storage/cache policy, prefill batching, and verified speculation. The current llama.cpp build has built-in MTP, DFlash2, and prompt-token n-gram draft paths; a compatible Qwen4 DFlash2 sidecar is available as a 790 MB BF16 file. The Qwen4 bundled Engram table is a model component, while `ngram-mod` drafts from repeated tokens in the active prompt. Convert or load the DFlash2 draft only in the external build area, never in product code or the repository. First establish repeated same-machine runs with identical prompt and output token IDs; then vary one setting at a time. Interleave candidate and control runs. Also screen the cache's CPU handling for misses and the `none` and direct-I/O load modes against the mmap baseline because the loader explicitly warns that mmap with CPU tensor overrides can be slower. Accept a change only when exact greedy token IDs match, measured prefill/decode improve beyond run spread, and combined target plus draft footprint remains under cap.

## Reference findings and integration boundary

- Splash's current docs describe overlapping streamed expert reads with resident-expert compute, including next-layer routing read-ahead, and state that expert order/combine order stays fixed for bitwise-equivalent output (`https://github.com/incoai/splash/blob/main/docs/server.md`, streamed experts). Treat that pipeline as a future port candidate only after profiling this current llama.cpp path.
- Strata's current issue report for the same Q4 XL checkpoint attributes a rise from 13.5 to 41.3 decode tok/s to fully resident experts, but uses a 22 GB arena and a 32 GB M1 Max; that exceeds this task's 12 GB cap and is not transferable as a result (`https://www.stratat.com/en/issues/7849`). The useful hypothesis here is whether adding a small number of GPU-resident layers compounds with exact MTP2 under our cap.
- The per-layer-experts llama.cpp fork documents SSD-direct cache-miss reads, parallel readers, GPU keepalive, direct router IDs, and an optional expert-major sidecar. Its Oct 2026 Qwen4 implementation does not load the current Q4 XL GGUF schema (`hc_attn_down.weight` mismatch), and the sidecar needs more disk than is free. Treat this fork as read-only research; adapt only compatible mechanisms to the current Qwen4-capable source after a code/compatibility review.
- The user-requested targets are 90 generated tokens/s and 800 prompt tokens/s. No lower intermediate profile is considered completion.
- RadixArk publishes a Qwen4-35B-A3B DFlash2 draft. Its model card reports greedy acceptance length, but those figures are on a different GPU/runtime and are not throughput predictions for this M4 Pro. The draft is a trial candidate only; verify compatibility with the pinned Unsloth Q4 XL target and reject it on any token-ID mismatch.
- The current launcher uses `--no-repack`, though this llama.cpp build enables weight repacking by default. Screen default repacking against that control with exact MTP2; it may improve CPU expert kernels but can increase load time and active memory, so the same physical-footprint guard applies.
- Newer reference work adds two useful hypotheses. Splash overlaps streamed-expert reads and GPU compute with bounded staging, preserving expert and combine order. Slipstream reports layer-major prompt reading and one-layer-ahead lookahead on compatible Q4_K models; a second Slipstream research branch warns that layer-major scheduling may save under 1% when expert reads are already hidden. The current Unsloth Q4 XL includes IQ/Unsloth expert formats that the cited streaming forks do not support directly, and its repeated-prompt timings climb as pages warm, so neither a generic cache port nor a 2.7x prefill claim transfers without a model-specific test. Strata's same-checkpoint fully resident result uses a 22 GB expert arena and exceeds our 12 GB process cap; only the residency trend is relevant here.
- Metal-fused routing/reduction and MTP input-order fixes reported by the Qwen3.8-focused llama.cpp fork are code-review candidates only. Verify whether current upstream already contains them and whether Qwen4 uses those ops before considering a port. Do not import lossy router bias or quantized-KV paths.

## File/module touchpoints

- `spec/qwen4-local-offload/serve-llama.sh`: reproducible guarded profile and configurable cache/server settings.
- `spec/qwen4-local-offload/probe-llama.sh`: streamed TTFT, timings, text, and greedy token IDs.
- `spec/qwen4-local-offload/evidence/`: immutable benchmark logs, token-ID comparisons, and reference measurements.
- `~/.kaplumba/models` and the ignored `~/.kaplumba/dev/llama.cpp-qwen4`: external draft assets and any converted draft GGUF; do not put generated model files in the repository.
- `crates/engine` and the external llama.cpp build are potential implementation locations only after a compatible path is identified; no product hot-path change is approved by this plan without a measured improvement and exact-output proof.
- `spec/qwen4-local-offload/{spec.md,plan.md,tasks.md,implementation_notes.md}`: acceptance, design, task status, and handover notes.

## Sequencing and mapping

1. Validate the pinned model and guard (R1 → T1/T2).
2. Establish repeatable baseline, token parity, memory, TTFT, prefill and decode (R2/R3 → T3).
3. Compare Splash Strata and llama.cpp fork mechanisms; check current-format compatibility and disk/memory needs (R3/R5 → T4).
4. Screen cache sizes and expert placement, then compare exact greedy decoding, MTP, and DFlash2 one at a time (R2/R3/R5 → T5).
5. Screen cache-miss CPU share and the `none` and direct-I/O load modes under the existing guard and exact-output check (R2/R5 → T5e).
6. Compare prompt-token n-gram drafting with no-draft output on repeated and semantic prompts (R2/R5 → T5f).
7. Continue against both numeric targets; combine only previously exact components in isolated paired checks, including MTP2 with the exact eight-layer placement, screen four/six/eight/nine/ten/twelve/sixteen GPU-resident layers to locate the speed/greedy boundary, and validate both the no-draft and MTP2 eight-layer profiles on the same 13K prompt used by the throughput baseline (R5 → T6/T6k/T6l/T6m/T6n/T6o/T6p/T6q/T6r/T6s/T6t/T6u/T6v).
8. Continue balanced-profile tuning with the reference's 2,048-token ubatch as a single isolated variable; prior no-draft 4096/2048 was tied, while MTP2 at 8192/4096 regressed, so screen the intermediate point with exact MTP2 plus eight resident layers (R5 → T6w).
9. Screen one small 256 MiB bounded expert cache against the verified cache-off MTP2/eight-layer long-prompt profile. Earlier cache screens did not combine this placement with MTP2, so this single setting closes that interaction gap; retain it only if both throughput metrics improve (Splash/llama.cpp bounded-cache references → T6x).
10. Save the fastest exact, balanced llama.cpp settings as the launcher defaults. Audit oMLX model-format support, expert-offload eligibility, MTP compatibility, process memory and local disk before attempting a second runtime; skip any route that cannot satisfy the same cap (R4 → T7).
11. Integrate the local GGUF into Studio's model catalog and add a managed llama.cpp backend launch path. Reuse the T7 profile and the existing process-footprint guard; serve it through the existing OpenAI-compatible gateway while preserving the current Inkling selection (R5 → T8).

## Risks and fallbacks

- SSD-direct reads can reduce page-cache competition while increasing random I/O overhead; compare cold and warm runs and keep mmap as fallback.
- Large batches can evict decode-hot experts or raise prefill memory; tune separately and measure both phases.
- Speculative drafting can change output or lose speed; exact token-ID mismatch rejects it.
- Older forks may not parse current GGUF tensor schemas. Do not coerce model metadata or rename weights to force loading; skip incompatible fork and port only isolated algorithms after reviewing current interfaces.
- Studio integration must select backend by model entry and preserve existing model-manager lifecycle, single-model lock, memory guard and gateway behavior; do not change unrelated access-control or CORS settings.
- The 90/800 targets may exceed this hardware/model/storage envelope; never hide a shortfall with a different quant, KV type, or memory cap.
8. Recheck DFlash2 on the fixed semantic prompt against exact MTP2, including 256 greedy token IDs, acceptance length, active footprint, PP, TG and TTFT; retain only an exact, repeatable improvement (R12 → T8c).
9. Tune the MTP2 eight-layer decode profile using long-prompt A/B/A/B runs under the same exact-ID and 12 GB guard. GPU layer count maps to T6z; prompt-only worker count maps to T6aa. Preserve the balanced profile unless a candidate improves its target metric without an unacceptable regression in the other speed metric (R13–R14).
10. Before further model benchmarks, make the live guard account for resident mapped-file pages as well as charged footprint. First identify an API that includes clean mapped pages and submaps, and calibrate it against `vmmap -summary` on a controlled process; `PROC_PIDTASKINFO.pti_resident_size` is only a candidate, not an accepted metric, until that comparison passes (T6ab.1). Then switch guard decisions and diagnostics to the calibrated resident total while preserving `ri_phys_footprint` separately (T6ab.2). Prove the accounting test fails when its source value is sabotaged and have the guarded Qwen4 load refuse if resident bytes exceed 12 GB (T6ab.3; R15).
11. Perform a static research pass before any further model run. One worker traces the pinned llama.cpp build's Qwen4 prefill/decode/expert-offload paths and identifies candidate hot spots; another reviews Splash, Strata and compatible forks for exact-format, Metal, memory-bounded techniques. The coordinator reconciles both reports into a ranked plan with source locations, output-equivalence risks, memory implications, target-metric relevance and the minimum follow-up measurements needed. No worker may edit runtime code, start a model, alter Studio, or benchmark during this pass (R16 → T6ac).
