# Decode: five evidence-led optimization paths

Status: implementation authorized by user on 2026-10-15, including full relevant tests. Supersedes certified skipping as the selected direction; that hypothesis remains unimplemented.

2026-10-15 amendment: the current user request is documentation only. No further code changes or test/benchmark execution are authorized by this amendment. The user's six-turn interactive run reports **14.29 tok/s session average**, not 22 tok/s. No controlled before/after speedup has been demonstrated. The five paths are not five completed optimizations; implementation and acceptance remain incomplete. See `results.md`.

Follow-up audit found T4b attaches the residency set to `WeightArena`'s `MetalContext` queue, but `TextModel` creates a separate `forward_queue` for inference. The attachment therefore does not register the set with the queue used by chat. Existing `requestResidency` and mlock behavior mean this mismatch alone does not establish a throughput loss or predict a speedup from correction. On 2026-10-15 the user authorized implementation and tests for this specific T4d correction. Preserve the existing optional-residency fallback, but report its failure instead of swallowing it. Performance impact remains an empirical question.

## Goal

Improve single-user decode throughput on the existing M4 Pro and unchanged EXL3 model by validating faster QKV extraction, optimizing MLP instruction scheduling, preserving GPU sampling/pipelining, preventing weight eviction, and reducing CPU submission gaps. Preserve baseline numerical results and model behavior. Retain 22 tok/s at 16k as the requested stretch target, explicitly unproven; do not manufacture a guarantee from kernel timings.

## Non-goals / restrictions

- No drafter, speculation, token reuse, weight skipping, approximate vocabulary restriction, precision reduction, KV quantization, retraining, or changed checkpoint.
- No reordered floating-point reductions, changed math/compiler semantics, altered sampler/RNG behavior, context truncation, or reduced output budgets to obtain a speed claim.
- Rust and raw Metal only; single model instance; fixed explicitly owned scratch; no context-sized graph or retained transient pool.
- Existing GPU sampling, command-buffer rolling, and residency fixes must be audited before proposing replacements. An already optimized path may yield no additional gain.
- Implementation proceeds one task per commit; each task updates this ledger and handover notes immediately. Full model tests follow repository GPU and memory rules; low-memory periods permit non-model work and tests only.

## Requirements

1. **R1 — Correct baseline:** Pin revision, checkpoint hashes, active kernel names, flags, compiler settings, full vocabulary, sampler settings, and fixture token hashes. Resolve or explicitly isolate outstanding correctness issues from `../decode-repetition-regression/` before accepting speed claims.
2. **R2 — QKV extraction:** Compare the existing scalar 32-bit extraction candidate against the prior 64-bit extraction in actual fused2/fused3 QKV routes. Preserve codec arithmetic, wrap/tail handling, reductions, and stored results. Synthetic gains alone cannot justify default selection.
3. **R3 — MLP scheduling:** Profile gate/up/down register pressure, spills, occupancy, and dependent instruction chains. Change one scheduling/lifetime variable at a time. Preserve each output's arithmetic sequence; reject variants requiring numerical tolerances.
4. **R4 — Sampling pipeline:** Audit actual CLI and chat routes for supported GPU sampling and unintended CPU fallback. Preserve all supported sampler configurations, seed progression, EOS, cancellation, callbacks, and diagnostics. Unsupported device configurations retain the correct fallback; intentionally enabled diagnostics retain their behavior.
5. **R5 — Residency:** Reproduce long-chat memory behavior with one model. Count mapped weights, KV, scratch, and duplicated allocations. Change residency only where measured eviction/reloads or ownership problems exist; retain original weight values and avoid unconditional locking that creates memory pressure.
6. **R6 — Submission:** Attribute CPU encoding, queue gaps, waits, callbacks, and GPU execution on the active path. Optimize only identified idle time. Preserve buffer ownership and lifetimes, dependencies, errors, cancellation, and streaming behavior.
7. **R7 — Exactness:** Compare raw projection partials where changed, stored activations, KV, logits, token IDs, and sampled RNG state against the pinned reference. Test full vocabulary and long continuations. Empirical equality supplements reasoning about arithmetic equivalence; it does not prove all possible inputs.
8. **R8 — Measurement:** Use production end-to-end timing with profiling disabled for acceptance. Interleave A/B and A/A controls; preserve individual samples, medians and spread. Attribute each change separately, then test the combined configuration. No adding isolated percentage gains.
9. **R9 — Resources:** No attributable swap growth or footprint regression outside A/A spread. Use OS physical footprint, not `ru_maxrss`. Prefill and TTFT must not regress beyond measured A/A variation. GPU queue discipline is mandatory.

## Acceptance criteria

- Each path ends with a measured decision: retain, reject, or already satisfied/no change. Completing this research does not mean attaining 22 tok/s.
- Acceptance must exercise interactive chat, including the no-prompt CLI invocation that enters chat automatically, as well as explicit `--chat`. Shared-kernel or one-shot tests alone do not establish chat throughput improvement. Existing optimizations must not be counted as new gains.
- Retain a candidate only after exactness passes and paired end-to-end improvement exceeds the measured A/A variation on its target workload, with no regression beyond that variation elsewhere. If inconclusive, keep the reference default.
- Freeze prose, code, and structured-reasoning fixtures at 2k, 8k, and 16,384 starting context tokens; test greedy and `temperature=1, top_k=64, top_p=0.95` with fixed seeds. Generate 256 tokens with sufficient context capacity. EOS-shortened runs remain correctness observations and do not satisfy the throughput gate.
- At least five alternating A/B pairs and five A/A pairs per acceptance configuration after warmup; report medians, range, paired differences, prompt/generated counts, and actual route. Preserve all valid runs without cherry-picking. Use additional deterministic 1,024-token continuations for divergence checks.
- Multi-turn chat exercises context growth, cancellation, EOS, and repeated requests. Check memory and throughput after warmup and across turns.
- Stretch success requires >=22 tok/s median at 16k for every frozen workload in both sampling modes, with all correctness/resource gates passing. Otherwise report the achieved rate without lowering the target silently.
- Before claiming test coverage, sabotage the real candidate path and observe a diagnosable failure; restore it and rerun. Record exact commands and failures.

## Open questions

None blocking this specification. Current baseline speed, active fallback frequency, register bottlenecks, and residual eviction/queue gaps are measurements assigned below. No speedup is presumed.
