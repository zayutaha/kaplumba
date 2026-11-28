# Direct Splash GPU profile — 2026-11-29

## Identity

- Source checkout: `/Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-profile-src`, commit `d40c250ff248938edebdb91fb6124514e32daeaa`.
- Computed source build ID: `src-0fd8c23ce45286249feff235b54ac706213a2529db67daf572a21f3290240cf0`, exactly the live Studio `/status` build ID.
- Direct harness: `build/engine-tests/decode-profile`, SHA-256 `f14e62b582b84a79f1ea88b1b41378d995dda24650626adde972c8d57b817f88`; metallib SHA-256 `eb4f453e238e9b62f2d91ca5813406974c04cf716eab1e6c9339da4954483694`.
- Same target model SHA-256 `b79c514d193e79ab23df191f84aeb9bf45eb1943cc6ebba4ff8dc07e3a13c4a2`; BF16 KV, fp32 recurrent state, 8 GiB expert cap, `verify-rows auto`, one lane. Prompts were obtained from the Studio `/apply-template` tokenizer and saved as token IDs. No second model process ran.
- The direct harness's `--temperature 1` sets top-k 20 / top-p 0.95; it cannot express the accepted Studio profile's top-k 50 / top-p 1. Its output and rates are attribution-only, not quality or UI acceptance.

## Sampled decode profile

Prompt: same 55-token prose prompt as the controlled Studio baseline; 8 cycles, seed 1, temperature 1, thinking budget 128, 256-token lane budget. Full output: `decode-profile-55-2026-11-29.log`.

- B1 fused GPU cycle median: 66.58 ms; mean 60.994 ms. Cycle times ranged 27.54–129.97 ms, so the eight-cycle rate is noisy. Median wall time was 66.90 ms for 5.12 tokens/cycle (11.97 wall ms/token). This direct runtime rate is not the Studio acceptance rate.
- Attributed cycle table (1,499 dispatches, 54.36 ms total): M8 MoE gate/up 17.077 ms (31.4%), MoE down 10.262 ms (18.9%), expert loads 3.823 ms (7.0%), fused Q5K projection 3.061 ms (5.6%), and Q6K projection 2.280 ms (4.2%). Gate/up plus down are 50.3% of attributed GPU time.
- Expert counters: 2,508/3,072 slots resident in the 8,191 MiB store; 1,894 routed expert uses/cycle, 31 not resident, 40.9 read-ahead, 199.62 MiB read over the run. Host expert-work step mean 0.498 ms, p50 0.002 ms, p95 2.048 ms.
- `/usr/bin/time -l` peak physical footprint: 13,587,254,704 bytes; no swap.

## 8K cold-prefill profile

Prompt: 8,189 Studio-tokenized tokens, unique request context; one decode cycle after prefill. Full output: `prefill-profile-8189-2026-11-29.log`.

- Fused prefill GPU time: 13,283.61 ms; per-dispatch attributed sum: 13,221.09 ms across 5,337 separate dispatches. Do not interpret their difference as a speedup; the tables use a different submission shape.
- M32 MoE gate/up: 4,993.814 ms (37.8%). M32 MoE down: 2,354.099 ms (17.8%). Together 55.6%. Q6K projection: 1,500.279 ms (11.3%). Relative attention direct kernels: 869.507 + 555.946 ms (about 10.8%).
- Whole process real time was 44.02 s including engine/model startup; use the unprofiled Studio prompt-progress baseline (~616 tok/s at 8K) for end-to-end rate.
- `/usr/bin/time -l` peak physical footprint: 15,189,069,304 bytes (below 18 GiB); no swap.

The first 8K attempt used a one-token output budget. The harness correctly rejected it because the request ended before a decode cycle (`completed request was decoded`); peak footprint was 15,107,329,456 bytes. The successful run used the normal 256-token budget.

## Interpretation

The same MoE gate/up and down projection family dominates both high-value paths: about 50% of sampled decode attribution and 56% of 8K prefill attribution. Q6K projection and attention are secondary prefill costs. Expert loads account for 7% of the short decode profile, and the 7/6 GiB cache screens showed that lowering residency makes decode slower. The next useful candidate is a kernel scheduling/occupancy change for the existing M8 decode and M32 prefill expert projections, preserving the exact per-row reduction order and memory footprint. This candidate needs a separate implementation spec and exactness-gated A/B before coding.
