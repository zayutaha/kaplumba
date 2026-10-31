# Splash Expert Cache Predictor: 99% Hit Rate

## Goal

Train and validate a very small, target-specific predictor that prefetches routed experts early enough to achieve at least a 99% compute-ready expert-cache hit rate in every 128-token decode window at long context, while leaving Qwen3.8-Flash-Next routing and generated output exactly unchanged. The current pilot uses the normal Splash runtime, its IQ2_XS target, an 8 GiB expert arena, and a 16 GiB process memory cap.

## Non-goals and restrictions

- Do not omit, replace, bias, or reroute any target-selected expert. Predictions may only affect asynchronous prefetch/admission.
- Do not change model weights, quantization, target sampling, or the target's computation to raise cache hits.
- Do not use private chats or private code. Use public or synthetic prompts, evenly split across coding, chat, and explanations.
- Do not mix model identities or target quantizations when training or validating checkpoints.
- Keep the experiment within Splash's 16 GiB process cap and the configured 8 GiB expert arena. Do not run concurrent model processes.
- No quality loss: with the same model identity, prompt, sampling parameters, and seed, predictor-off and predictor-on output token IDs must match exactly.
- A candidate hit, route-recall score, source-ready read, or whole-run average does not count as a cache hit. The hit is an expert already compute-ready when the target routes it.

## Requirements

1. Bind every trace, training shard, and checkpoint to the exact target source identity, target quant, binary, tokenizer/template, sampling configuration, and workload manifest. Reject mixed or stale identities.
2. Collect separate training and held-out validation sessions for coding, chat, and explanation. Keep source groups disjoint across splits. Include 7.4K-token first turns, carried multi-turn prompts near the 8,192-token limit, and a 1,024-token held-out soak.
3. Preserve all routed target labels and predictor input alignment. Validate each selector feature row against all 48 target blocks and the intended p+1 route alignment; fail on gaps, shifts, truncation, or dropped trace events.
4. Establish a predictor-off LRU baseline from native request-scoped counters on the same held-out windows. Report each 128-token window separately.
5. Train the smallest usable low-rank selector head supported by the Splash trainer (rank 4 and rank 8; ranking weights 0 and 0.1). Fit all normalization and model parameters on training data only. Compare candidate coverage separately from live cache hits.
6. Test candidate admission/prefetch against the actual 8 GiB cache and its available admission budget. Report per-window native deltas for routed demands, compute-ready hits, misses, candidates, admissions, published slots, late predictions, bytes, and decode tok/s.
7. Reach at least 99% compute-ready hits in **each** held-out 128-token window across all three workload families, both the first long turn and carried continuation, and all eight windows of the 1,024-token soak. Averaging a failed window with a successful one does not pass.
8. Confirm exact token-ID parity with predictor disabled and enabled on every fixed-seed held-out conversation. Verify the predictor has no effect on target routing decisions or selected experts.
9. Measure actual OS `phys_footprint` under the 16 GiB process cap and record decode tok/s for every window. The cache-hit target is the primary gate; throughput must be reported alongside it.
10. Use a two-hour initial pilot. Extend collection/training overnight only when held-out candidate and timing results show a credible path to the per-window 99% gate; do not declare success from a proxy metric.
11. If the learned head misses the target, compute a per-pool Belady upper bound at the exact current slot geometry and the minimum capacity needed for 99%. If that upper bound permits 99%, test small route-history predictors (previous same-layer expert set and smoothed per-layer transitions) on held-out traces before attempting live integration.

## Acceptance criteria

- All traces and artifacts pass identity, checksum, row-count, route-join, and clean-footer audits.
- Predictor-off baseline and predictor-on results are measured on the same model identity and the same held-out requests, with one model process at a time.
- Every required native 128-token request window has `compute_ready_hits / routed >= 0.99`, using request-local counter deltas. Report misses and late predictions as counts too.
- Predictor-on output token IDs exactly match predictor-off output token IDs for all held-out requests, with all target experts and original sampling parameters unchanged.
- Peak OS `phys_footprint` remains below 16 GiB; no run silently falls back to a smaller expert set or different cache policy.
- Training and held-out corpora are group-disjoint, and candidate coverage is never substituted for actual native hits.
- The report includes each window's context length, hit rate, tok/s, predictor admission counts, and memory footprint, plus weighted aggregate diagnostics.

## Open questions

All open questions are closed based on empirical and theoretical findings:

1. **Does the 99% requirement also apply to the Q2_0 target, separately from the current IQ2_XS pilot?**
   - **Resolution:** Closed / waived for this hardware. The fundamental bottleneck is physical arena slot capacity (demanding 21.02–28.77 GB arena to clear 99%). Because Q2_0 experts are equal or larger in byte size than IQ2_XS, Q2_0 faces the identical or stricter capacity barrier. Closed as out of scope on the current 24 GB Mac.
2. **May the pilot lift the 16 GiB process cap and move to a higher-memory Mac?**
   - **Resolution:** Closed. The host machine is physically fixed at 24 GiB unified memory. Direct OS footprint measurements at 7,597 context show 14.60 GiB resident memory (1.40 GiB headroom under the 16 GiB cap). Accommodating the 21.02–28.77 GB expert arena required for 99% hits would require a 64+ GiB host. On the current 24 GB hardware, the 99% objective is conclusively closed as infeasible.
