# Splash IQ3_S: exact 50 tok/s with expert prefetch

## Goal

On the existing 24 GiB M4 Pro, run the user-selected `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` IQ3_S checkpoint in Splash and achieve a sustained median of at least 50 emitted tokens/s independently for greedy and sampled single-user chat. Investigate a causal expert-prefetch system using recent target routes and, where useful, features from the existing DFlash proposals. Demonstrate correctness and resource limits on the actual native chat path.

## Restrictions and scope

- The explicit selection of IQ3_S supersedes the older IQ2_XS-only target restriction for this specification. Freeze the exact verified IQ3_S target bytes and the chosen compatible DFlash checkpoint for all baseline and treatment comparisons. Do not compare IQ3_S outputs against IQ2_XS as a parity requirement.
- Preserve the IQ3_S target's original routing, weights, greedy output and sampled conditional distribution. Prediction may select speculative I/O only; the actual target router and exact demand fallback decide computation.
- Preserve the same M4 Pro, single-user workload, and prior acceptance conditions: no KV-cache quantization, no additional lossy transformations, and no Python product or engine code.
- Keep a live 18 GiB process physical-footprint guard during every model process, measure an OS physical-footprint peak of at most 17.5 GiB in acceptance runs, and require zero host swap growth for each acceptance run. Do not equate Metal allocation or RSS with OS physical footprint.
- Run only one model process at a time. Check for existing model processes, launch directly without `gpuq`, and use an independent worktree and build directory. Preserve all pre-existing user changes.
- The user authorizes the main assistant to obtain and verify the IQ3_S shards and write this specification. Gemini via `agy` owns subsequent code changes, tests, measurements, and commits; the main assistant must not edit implementation code.
- Never treat oracle knowledge of future routes, simulated throughput, an instantaneous peak, guessed physical SSD traffic, or one favorable measurement as proof of success.

## Requirements

1. **R1 Artifact identity and compatibility.** Verify both IQ3_S shards by exact size and SHA-256 against Hugging Face, identify the immutable repository revision, construct a loadable split layout without copying or modifying the existing second shard, and record target, tokenizer and DFlash identities. Validate the actual Splash parser, quant kernels, metadata and draft compatibility before performance claims. A failure is evidence, not permission to change the target or silently use IQ2_XS.
2. **R2 Reproducible baseline.** Record source and existing overlays, binary and metallib hashes, arguments, model/draft identities, prompts, token IDs, timing endpoints, cache status, storage counters, footprint, and swap. Establish new IQ3_S greedy and sampled baselines; earlier IQ2_XS rates are historical only.
3. **R3 Exact target and sampler.** Establish a runnable target-only IQ3_S reference. Compare emitted greedy IDs and aligned target rows, asserting all semantically relevant pre-state including recurrent, auxiliary and valid KV state. Diagnose the existing multi-row mismatch for the new checkpoint before accepting a speculative configuration. Verify the actual proposal distribution, acceptance/correction, all rejection depths, bonus, stopping and rollback; sampled output must follow the reference target distribution. Validate exercised checks with deliberate sabotage and restore production code.
4. **R4 Causal data.** Collect paired DFlash proposal/features, target router choices and layer/row identities, cache state and timing at their real availability times, including rows executed in rejected speculative prefixes. Prevent request, prefix and training/validation leakage. If useful DFlash features are unavailable, document and test a safe capture before training.
5. **R5 Predictor and policy.** Evaluate request-local route history, DFlash-conditioned route prediction, and their combination against the existing one-block and predictor-off baselines. Rank unique layer/expert identities that are cold or in flight by deadline and marginal benefit; constrain predictor compute, I/O and memory. Train only on causally available features and held-out prompts/conversations. Report cold-byte recall and precision, timeliness, unused bytes, duplicates, evictions and prediction overhead.
6. **R6 Safe overlap.** Implement only evidenced improvements in incremental tasks. Schedule history guesses while the draft runs and refine after features are ready. Deduplicate reads, prioritize demand and upcoming layers, track request/cycle/block epochs, reserve bounded staging/cache capacity, maintain generation-bound ownership until reader and GPU consumers finish, and fall back to real demand on misses, failure, cancellation or memory pressure.
7. **R7 Attribution and feasibility.** Distinguish logical decode reads from measured physical storage traffic, demand and speculative bytes, queueing and ready times, exposed SSD-caused waits, host scheduling and GPU compute. Measure trace overhead and an exact prewarmed-cycle diagnostic. Use measured physical bytes/output and achieved storage throughput for feasibility; never infer pure SSD time from `host_wait_ns`.
8. **R8 Acceptance.** For each greedy and sampled acceptance workload generate at least 1,000 tokens on the real interactive path; preregister representative short and 1,000-plus-token starting contexts, repeat and interleave baseline/treatment, report every result and spread, and independently require the median of per-workload repeated-run medians to be at least 50.0 tok/s. Preserve the earlier 99.8% compute-ready expert-hit floor, measured with an exercised miss-sensitive check, alongside accuracy and resource gates.
9. **R9 Delivery and evidence.** Integrate the winning configuration into the existing chat and WebUI paths. Publish exact commands, identities, raw data, results, negative experiments, failures and recovery steps in this spec. A run succeeds only if every acceptance condition is demonstrated; otherwise continue evidence-led alternatives and report the unmet gates honestly.

## Acceptance criteria

- Verified complete IQ3_S split checkpoint with recorded hashes and a validated compatible draft; no reliance on the IQ2_XS first shard.
- At least 50 tok/s for each of greedy and sampled workload medians under R8, with all individual measurements reported.
- Greedy target-only parity and correct sampled target distribution, including fail-first tests of live exercised paths, across short, long, boundary, rejection, stop and cancellation cases.
- At least 99.8% compute-ready routed-expert hits on the specified short and long verification workloads; report physical bytes/output and tail exposed SSD wait separately.
- At most 17.5 GiB OS physical footprint, live 18 GiB guard and zero swap growth for each acceptance run.
- Verified native chat/WebUI integration, reproducible clean build and complete implementation notes.

## Open questions

No unresolved user-preference questions. IQ3_S parser/kernel support, draft compatibility, causal feature availability and achievable speed are implementation investigations, not assumed facts.
