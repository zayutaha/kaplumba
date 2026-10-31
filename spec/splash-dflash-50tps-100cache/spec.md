# Splash: sustained, exact 50 token/s decode

## Goal

Achieve at least 50 emitted model tokens per second, sustained over 1,000 or more generated tokens in single-user greedy chat, with the existing `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ2_XS` target on the 24 GiB, 20-GPU-core Apple M4 Pro. Use an exact target-verified strategy, including the installed DFlash2 checkpoint when beneficial, and deliver the result through the existing interactive chat path. The performance metric is decode throughput, excluding prompt processing and time to first token; cache readiness, latency, physical footprint, and swap are measured alongside it.

## Non-goals and restrictions

- Do not change the target checkpoint, hardware, user-visible greedy output, target routing, or model quality. The unmodified target greedy token sequence under identical inputs is the correctness reference.
- Preserve the existing sampled-generation semantics and exact verification; do not claim distributional exactness solely from a greedy test. The 50 token/s acceptance workload is greedy, as previously confirmed.
- No new or additional lossy KV quantization; preserve the existing Splash configuration previously approved by the user. No new Python product or engine code. Single user only.
- Keep the existing live 18 GiB process memory guard enabled, peak OS physical footprint at or below 17.5 GiB, and zero host swap growth during each acceptance run. Measure rather than infer these quantities.
- Do not use simulator throughput, peak instantaneous rates, SSE chunk counts, synthetic token parity, oracle-only route knowledge, or assumed bandwidth/acceptance as live evidence.
- Do not run multiple model processes at once. Launch the model directly; do not use `gpuq` as a gate or wrapper. Splash's per-port lock is not proof of a machine-wide model lock: verify that no model process is running before starting the single test server.
- Preserve pre-existing user changes in both repositories. Work from an isolated Splash worktree with an independently built binary and record its source and binary identity. Do not overwrite or restart an unrelated server.
- Exact future target routes cannot be inferred from draft token IDs alone. Predicted routes may affect prefetch only; real target routing and demand fallback remain authoritative.

## Requirements

1. **R1 — Reproducible baseline.** Identify source commit, tracked patch, relevant untracked files, build settings and binary hashes, model/draft checkpoint identities, server flags, workload, and host state for every live comparison. Capture existing dirty state without changing the original checkout.
2. **R2 — Valid timing and token accounting.** Count actual emitted model token IDs, not nonempty stream chunks. Define the timed decode interval and its endpoints explicitly and consistently; include draft, target verification, acceptance, rollback, and emission overhead. Record complete cycles, emitted tokens, and per-position accepted-prefix counts. Record TTFT separately.
3. **R3 — Correctness.** On the actual native generation path, compare target-alone and optimized greedy output token IDs for identical prompts, template, stop conditions, and state. Cover first rejection, later rejection, all accepted, short and long contexts, cancellation, and multiple turns. Retain the target's tie-breaking and rollback semantics. Add fail-first sabotage of the exercised verification and measurement paths, observe diagnostically useful failures, and revert sabotage.
4. **R4 — Accurate attribution.** Distinguish GPU execution, host submission/synchronization, DFlash, target verification, exposed demand I/O wait, speculative I/O, cache readiness, and state-advance costs. Measure route unions and SSD/DRAM traffic or explicit proxy counters before attributing a bottleneck. Instrumentation overhead must be measured; performance claims use an untraced run.
5. **R5 — Exact speculative operation.** Sweep supported logical verification budgets and compare complete-cycle output throughput, exactness, demand traffic, and physical work. Account for the fixed eight-row physical target path; a logical row reduction is not evidence of a smaller dense GEMM. Use block-parallel DFlash timing rather than assuming serial draft calls.
6. **R6 — Safe causal prefetch.** Evaluate the existing one-block predictor, request-scoped historical or separately trained longer-horizon candidates, and bounded rolling read-ahead. Protect staging until both readers and GPU consumers finish; preserve slot generation/lease ownership, deterministic cleanup, exact demand fallback, and request isolation. Count requested, completed, repacked, actually routed, and wasted bytes separately. Enable a candidate only when its measured end-to-end benefit justifies its overhead.
7. **R7 — Compute-ready cache target.** Retain the existing objective of 100% compute-ready expert hits; the previously specified acceptance floor is 99.8% across the recorded verified decode steps. This is independently measured and does not substitute for the speed criterion.
8. **R8 — Optimization program.** Test row budgeting, causal lookahead and expert-cache capacity, and target-side kernel/dataflow improvements against the live baseline. Prioritize measured critical-path reductions, not presumed wins. Reassess the 50 token/s cycle budget after every material improvement and document failed experiments.
9. **R9 — Operational behavior.** Deliver the winning configuration to the existing interactive CLI and WebUI path with actual decode throughput and cache telemetry. Preserve normal cancellation, errors, prefill, context growth, and request reset behavior.

## Acceptance criteria

- **AC1 — Sustained speed:** on the M4 Pro, each reported acceptance run emits at least 1,000 model tokens through the real interactive chat path, and its actual output-token count divided by the specified decode wall interval is at least 50.0 token/s. Run repeated, interleaved baseline and treatment comparisons on preregistered representative conversational prompts and short and 1,000-plus-token starting contexts; report every result, median, and spread. No single favorable peak or simulated measurement is a pass.
- **AC2 — Exact greedy output:** actual output token IDs match target-alone greedy output exactly on the acceptance workloads and correctness matrix, including rejection and context-boundary cases. Show a diagnostic failing result under deliberate corruption of the exercised live verification path, then restore it.
- **AC3 — Expert readiness:** at least 99.8% compute-ready routed-expert hits across verified decode steps in both short and 1,000-plus-token generation runs, targeting 100%; describe the precise numerator and denominator and prove the measurement can detect induced misses.
- **AC4 — Memory:** `/usr/bin/time -l` or another validated OS `phys_footprint` measurement reports peak physical footprint at or below 17.5 GiB with the live 18 GiB guard enabled; `sysctl vm.swapusage` shows no growth over each run. Do not substitute RSS for footprint.
- **AC5 — Product integration:** the winning binary, configuration, `./bin/chat`, and WebUI use the same verified target path; real emitted-token and cache telemetry agree with native measurements.
- **AC6 — Reproducibility:** publish exact commands, immutable source/binary/checkpoint identities, prompt and generation configuration, raw measurements, negative results, failure modes, and restoration steps in this spec's evidence and implementation notes. Existing historical T2–T5 trace/simulator results are not live acceptance evidence.

## Evidence boundaries

- `evidence/live-coding-results.md` reports a live 11.91 token/s coding average; validate its count and timing method before using it as an acceptance baseline.
- The previous 117–122 token/s T5 numbers are produced by a future-trace replay with hardcoded timings. The T4 512-token comparison uses synthetic random ground truth. Neither establishes live speed or target parity.
- One earlier target-only comparison reported 15.53 token/s at 75.16% hits and 15.24 token/s at 100% oracle hits. Individual historical measurements do not by themselves identify the bottleneck or establish a current baseline.
- Prior reports of 54.4% aggregate draft acceptance and 261 ms batch time have unverified definitions. A constant conditional survival assumption of 0.544 would yield about 2.18 emitted tokens per seven-proposal cycle and a 43.5 ms cycle budget at 50 token/s; this is an illustration, not a measured bound.

## Open questions

None for starting the confirmed scope. The user may clarify whether the 50 token/s criterion should additionally be required for sampled chat or relaxed to a workload median; until then the stricter greedy per-run criterion above applies and sampled behavior remains correct.
