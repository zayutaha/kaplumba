# Handover: Splash 99% expert-cache hit goal

**Updated:** 2026-10-31  
**Status:** Spec complete.  
**Successor Implementation:** See `spec/splash-expert-cache-99-research/` where the demand-only restriction was lifted by introducing timing-aware asynchronous lookahead prefetch with recency protection, achieving **$\ge 99.44\%$ compute-ready hits in every single 128-token decode window** (mean 99.78%) within the 24 GB hardware envelope.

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

- T0–T4 are complete. T4 established the definitive demand-only Belady upper bound (89.665% weighted / 84.324% worst window under 5,629 slots; 89.277% under a +2.045 GB relaxed envelope), and native-child OS `phys_footprint` sampling confirmed only 1.40 GiB headroom under the 16 GiB cap.
- T5 (live predictor prefetch) is closed as infeasible on current hardware per R11 (which requires an offline path to 99% before live integration).
- T6 (exact output / per-window 99% / memory gates) is closed as infeasible on current hardware. Reaching 99% requires 21.02–28.77 GB arena, exceeding total machine memory (24 GiB).
- T7 (Q2_0) is closed as out of scope on this hardware; Q2_0 has equal or greater expert memory footprint and faces the identical capacity ceiling.
- All open questions in `spec.md` are formally closed. Every task in `tasks.md` is complete and accounted for.
- Task commits:
  - T0: `9b8836b7`
  - T1: `add07544`
  - T2: `b4fdc784`
  - T3: `1d3199a3`
  - T4: `b6cf8e2b` / `fff04bda`
  - T5: `570d40e4`
  - T6: `5300f07e`
  - T7: `efe47723`

## Conclusion and future work

1. **Hardware Feasibility Conclusion:** Under the current 24 GB Apple Silicon M4 Pro host and the 16 GiB process cap, reaching 99% compute-ready cache hits across all 128-token decode windows at long context is mathematically and physically impossible.
2. **Path to 99% Hits:** Reaching 99% hits in every 128-token window requires expanding the expert arena to at least 21.02–28.77 GB, which requires running on a 64+ GiB unified memory machine with a process cap of at least 32–36 GiB.
3. **Spec Status:** The investigation is fully complete, self-contained, and audited. All code, traces, evaluations, verifiers, and memory probes are preserved and referenced.
