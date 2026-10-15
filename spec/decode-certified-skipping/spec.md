# Certified weight skipping for 22 tok/s decode

Status: approved research scope; specification only. No implementation or speedup demonstrated.

## Goal

Determine whether mathematical certificates can avoid enough weight reads to sustain 22 output tokens/s at 16,384 tokens of context on the existing M4 Pro and unchanged EXL3 checkpoint, while reproducing the baseline's activation and logit bits. A block may be omitted only when all possible contributions, including floating-point error, lead to the same stored result. Otherwise run the original computation.

## Non-goals / restrictions

- No drafter, speculation, lookahead, prompt/history token reuse, retraining, reduced weight precision, KV quantization, or approximate pruning.
- No hardware/model substitution, multi-user batching, Python, context truncation, or quality tolerance substituted for equality.
- No change to sampler semantics, RNG consumption, KV contents, or prefill behavior.
- No production implementation in this task. Future implementation requires its own execution authorization.
- No claim that 22 tok/s is feasible until measured. A rigorous negative result completes the research, but does not satisfy the performance target.

## Requirements

1. **R1 — Baseline:** Pin revision, checkpoint identity, flags, compiler/Metal settings, sampler configuration, and actual dispatched kernels. Record baseline correctness separately from optimization equivalence; matching an already broken baseline does not establish model quality.
2. **R2 — Certificate:** Enclose the result of the actual baseline floating-point program, including EXL3 reconstruction, signs/scales, Hadamard transforms, reductions, fused operations, and storage conversion. Skip only if the enclosure maps to one identical stored bit pattern. Real-arithmetic dot-product bounds alone are insufficient.
3. **R3 — Fallback:** Ambiguous rounding, unsupported operations, nonfinite values, invalid metadata, or failed checks must select the unchanged baseline path. Preserve signed zero, ties, subnormal/flush behavior, overflow, and error behavior. Never silently accept an uncertified result.
4. **R4 — Traffic:** Count summaries, weight reads, cache-line amplification, rereads, scratch, and unchanged KV traffic. Count a weight block as saved only when all consumers sharing its physical read can omit it.
5. **R5 — Feasibility:** Before production work, establish a plausible total step budget below 45.455 ms. Reject the mechanism if even optimistic measured omission rates cannot meet that budget; do not substitute kernel-only throughput.
6. **R6 — Equivalence:** Preserve stored activations, KV, logits, generated tokens, and seeded sampler state. Exercise both greedy and existing supported sampling paths. Prove the certificate independently of empirical output comparisons.
7. **R7 — Resources:** Bounded, explicitly owned scratch; no context-sized speculative graph or retained pool. No additional model instance. Include metadata residency and actual OS memory footprint in the budget; reject swapping or an increase over baseline footprint beyond measurement spread.
8. **R8 — Measurement:** Use single-model `scripts/gpuq status` then `scripts/gpuq try --`; exit 75 means retry after useful non-GPU work. Interleave A/B rounds and report median, range, and individual samples. Prove test sensitivity by deliberate sabotage before making coverage claims.

## Acceptance criteria

- Research: reproducible proof, traffic/cost evidence, and explicit proceed/stop decision. A failed feasibility gate is recorded, not hidden by changing the target.
- Performance, if implemented later: median >=22 tok/s for each of prose chat, coding, and structured reasoning fixtures, each starting at exactly 16,384 context tokens and generating 256 tokens. Use at least five interleaved A/B pairs per fixture, identical configuration and context capacity >=16,640. Record EOS-shortened runs separately; they cannot satisfy the gate. Freeze fixture text/token hashes before optimization.
- Report 2k and 8k results as regression checks; do not use them to satisfy the 16k target. Decode timing includes certificates, fallbacks, sampling, and host synchronization; report prefill/TTFT separately.
- Exactness and resource requirements pass; tests fail diagnostically under certificate corruption, forced false acceptance, and broken fallback, then pass after reverting sabotage.
- Production integration remains blocked until feasibility and proof gates pass.

## Open questions

None about agreed scope. Bound tightness, skip rate, layout cost, and attainable throughput are research unknowns to resolve through T1–T4, not assumed facts.
