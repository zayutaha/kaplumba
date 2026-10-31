# Handover: Splash 99% expert-cache hit goal

**Updated:** 2026-10-31  
**Status:** Goal unmet. Work is at a measured feasibility boundary; no predictor was integrated and no engine code was changed.

## Goal and constraints

Reach at least **99% compute-ready expert-cache hits in every 128-token decode window** at long context, including carried turns and an eight-window soak. Keep the original target routing and model outputs exactly unchanged. The pilot used normal Splash, the IQ2_XS target, public/synthetic prompts balanced across coding, chat, and explanations, an 8 GiB expert arena, and a 16 GiB process cap on this 24 GB Mac.

## Where the work stands

- Captured identity-bound, group-disjoint train/validation data for 7.4K and near-8K contexts and multi-turn use. The archive contains 12,777 training rows and 10,220 held-out rows, joined to all 48 target blocks with no missing routes.
- Predictor-off LRU measured **74.71% weighted** hits across the eight-window soak; individual windows ranged from **63.38% to 79.67%**.
- Trained and evaluated the supported small selector heads offline. Best top-128 candidate coverage was **41.51% overall, 35.99% in the weakest window**. Candidate coverage is not a cache hit; no head was activated.
- Simulated perfect-future Belady replacement on the exact held-out routes. At the current 5,629 slots it reaches **89.665% weighted** and **84.324% in the weakest soak window**. This is an upper bound for the current per-pool capacities, before disk-read latency.
- Proportional capacity searches found first observed all-window 99% points of **21.02–28.77 GB of expert arena**, before fixed model/KV/staging memory. These are offline fixed-route results, not live runs.
- Checked non-proportional allocation with a deliberately generous rounded-up envelope. It allowed **10.121 GB** of arena budget—**2.045 GB more** than the real 8.076 GB budget—and still topped out at **89.277% in the weakest soak window** (55,477 / 62,140). The sampled per-window curves were monotonic. This rules out a better split of the current 8 GiB arena as a route to 99%.
- Direct `/usr/bin/footprint` sampling of the native Splash child during a 7,597-token prompt produced a peak `phys_footprint` of **15,679,098,960 bytes (14.60 GiB)**, leaving **1,500,770,224 bytes (1.40 GiB)** under the 16 GiB guard. The generous non-proportional envelope already allowed more additional cache than this measured headroom.

**Conclusion:** On the current 24 GB machine with the 16 GiB process cap, the 99% goal is infeasible for these exact long-context routes. Better prediction cannot exceed the cache-capacity upper bound. Reaching the goal requires a user-approved higher-memory environment and a higher process limit. The original 99% objective remains open and unchanged.

## Throughput context

- A historical fixed clairvoyant schedule recorded **15.244 tok/s at 100% hits** over 192 output tokens (113,389 / 113,389 decode hits; 12,594.97879 ms). Its memory field is Splash device/runtime accounting, not OS `phys_footprint`; it is not evidence for the current long-context workload.
- A separate long-context oracle replay at 97.94% averaged 13.69 tok/s.
- The current 7,597-token footprint probe generated one token and took 19.5 s TTFT. That is a memory probe, not a meaningful decode tok/s measurement. There is no measured 99%-hit tok/s result because no feasible 99% configuration exists under the current memory limits.

## Experiment identity and locations

- Target: `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ2_XS`
- Target source identity SHA-256: `aeb411f12c35583f451f5413aec5a6f941bd538c35863e9a579e237312303511`
- Splash checkout: `/private/tmp/splash-t10a-slot-trace`, branch `perf/t10a-slot-trace`
- Splash binary: `/private/tmp/splash-t10c-buffer-build/splash`, SHA-256 `eb62e16f9f67da9bcf1970b3cafda7e7e65890a7f387c90fea453dba8c0c272b`
- Resolved model: `/Users/zayaantaha/Library/Application Support/Splash/models/.resolved/aeb411f12c35583f451f5413aec5a6f941bd538c35863e9a579e237312303511`
- Identity-bound traces and receipts: `~/.kaplumba/experiments/splash-expert-predictor/pilot-20261031/t10c2-aeb411/`
- Spec folder: `spec/splash-expert-cache-predictor-99/`

Training/validation used the same model/binary identities and exact template-then-tokenize prompt counts. The agreed sampling configuration was temperature 0.7, top-p 0.80, top-k 20, min-p 0.0, presence penalty 1.5, repetition penalty 1.0. Deferred trace serialization is required: synchronous per-cycle JSON writes changed output in an earlier diagnostic run.

## Key evidence artifacts

- Proportional Belady capacity results: `/private/tmp/splash-t10c-buffer-build/belady-capacity-work/belady-results.json`, SHA-256 `4283aafc1ec814617eb6bb251d4175cb5030407a542cd512b273d4acf4c54ef6`.
- Non-proportional optimizer: `/private/tmp/splash-t10c-buffer-build/belady-nonprop-soak.rb`, SHA-256 `0b6e2ca0f847b655080835bf204b70d452c66271a98dfdb2ac0189549e3ec118`.
- Non-proportional hit curves: `/private/tmp/splash-t10c-buffer-build/belady-nonprop-work/nonproportional-curves.json`, SHA-256 `b380d77b948dd99b48060c691374928310462f144dbeffd61a9b8864ef916206`.
- Non-proportional result: `/private/tmp/splash-t10c-buffer-build/belady-nonprop-work/nonproportional-results.json`, SHA-256 `24209ea043b60ee20b2c68abc2bbef7d1c7f01fcca858146cd69def9bc718452`.
- Independent verifier: `/private/tmp/splash-t10c-buffer-build/verify-nonprop.rb`, SHA-256 `a6c540d541b6e5861503e1dbc48d92d05226d4bd974711651c0b61f4b5d814ee`. It checks per-window capacity monotonicity, the pool-byte budget, coverage of all feasible capacities by upward rounding, and the reported maximin envelope.
- Native footprint samples: `/private/tmp/splash-t10c-buffer-build/footprint-native-child.json`, SHA-256 `c8559a5df0bbbae28f587fa40e1b6185939e57f765c7c905ee6037f0a7788fb9`.
- Exact 7,597-token request/response: `/private/tmp/splash-t10c-buffer-build/footprint-request.json` and `/private/tmp/splash-t10c-buffer-build/footprint-response.json`.
- Corrected learned-head evaluation: `/private/tmp/splash-t10c-buffer-build/selector-eval-final.json`; independent evaluator: `/private/tmp/splash-t10c-buffer-build/verify-selector-eval.rb`.
- Historical perfect-hit throughput status: `~/.kaplumba/experiments/splash-expert-predictor/pilot-20261030/oracle-long-context/long-oracle-clean-status-final.json`, SHA-256 `c0be76af910a7bc071a75b22d8f22b54940b96470362e68ea371caa844b0b4f1`.

## Reproduction commands

Model-server command used for the 8 GiB / 16 GiB footprint run (start directly, without `gpuq`; run only one model process):

```sh
/private/tmp/splash-t10c-build/server-venv/bin/python -m server.server \
  "/Users/zayaantaha/Library/Application Support/Splash/models/.resolved/aeb411f12c35583f451f5413aec5a6f941bd538c35863e9a579e237312303511" \
  --model ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ2_XS \
  --port 18765 --binary /private/tmp/splash-t10c-buffer-build/splash \
  --max-memory 16G --max-context 8192 --ple-memory 32M --expert-memory 8G \
  --kv-format bf16 --state-format fp32 --verify-rows all --no-webui
```

The sampled native child was PID 15757 for that run:

```sh
/usr/bin/footprint --pid 15757 --sample 0.5 --sample-duration 90 \
  --json /private/tmp/splash-t10c-buffer-build/footprint-native-child.json
```

The server was stopped cleanly after sampling. At handover, no Splash model, footprint sampler, or Belady replay process is running; port 18765 is free.

## Worktree/spec state

- T0–T4 are complete. T4 closed as a negative feasibility result, so conditional route-history predictor work was correctly skipped.
- T5 (live predictor prefetch) and T6 (exact-output/per-window acceptance) are not started; both are gated on a feasible memory scope. No engine source was changed and no predictor was integrated.
- T7 (Q2_0) remains unresolved; do not reuse IQ2_XS traces or checkpoints for Q2_0.
- Evidence/spec commit: `b6cf8e2b` (`spec(splash-expert-cache-predictor-99): close cache upper-bound study`). Task-status commit: `fff04bda` (`spec(splash-expert-cache-predictor-99): record T4 evidence commit`).
- The delegated agent stopped because the workspace ran out of credits. Its partial non-proportional script used Ruby 2.7-only `filter_map`; the coordinator replaced that call for Ruby 2.6 and completed/re-verified the result locally.

## Next steps

1. Ask the user whether the work may move to a higher-memory Mac and exceed the 16 GiB process cap. This decision is still open.
2. If the cap remains, do not spend time integrating or tuning a predictor: the current held-out soak cannot reach 99% even under the optimistic pool-split bound.
3. If the user approves a higher-memory environment, rerun the native capacity plan there, measure OS `phys_footprint`, then repeat all five held-out traces at the new per-pool capacities. Activate a predictor only if the offline exact-route bound first clears 99% in every 128-token window.
4. Resolve separately whether Q2_0 needs its own pilot. If yes, capture and validate it under a separate model identity.
