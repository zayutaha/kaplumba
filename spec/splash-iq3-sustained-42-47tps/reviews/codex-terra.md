**Verdict: neither 42 nor 47 tok/s is established as reachable.** At 5 GB/s, 42 is a narrow, conditional projection; 47 has almost no margin and is especially speculative. The best cited measured rate is 11.49 tok/s. The external SSD is absent, the replay uses synthetic future-informed predictions, and neither the proposed cache nor its overlap schedule has been demonstrated.

## P0 — Blockers

1. **The predictor replay does not establish the claimed live demand.** [lookahead_cache.rb](/Users/zayaantaha/coding/kaplumba/scratch/lookahead_cache.rb:78) randomly selects 61.5% of the *actual next-cycle routes*, then invents false positives. It does not replay T4’s actual predictions, issue speculative reads, model deadlines, cap protection at 25%, or charge prediction overhead. Its labels also say “L1 protection” even for the L2-protection run. The reported 14.729/14.154/13.325 GB are therefore conditional retention simulations, not T4 demand measurements. The measured 61.5/54.75 statistics do not imply those particular useful predictions or their timing. See [results](/Users/zayaantaha/coding/kaplumba/scratch/lookahead-47-results.jsonl) and [spec](/Users/zayaantaha/coding/kaplumba/spec/splash-iq3-sustained-42-47tps/spec.md:45).

   There is also a concrete mislabel: **12.8205 GB is the 90% coverage/80% precision row**, not 80/70. The 3,500-slot 80/70 result is **13.862 GB**, or 46.17 tok/s before overhead at 5 GB/s. Thus the stated 3,500-plus-improved-predictor route to 47 is unsupported. Compare [results](/Users/zayaantaha/coding/kaplumba/scratch/lookahead-47-results.jsonl) with [notes](/Users/zayaantaha/coding/kaplumba/spec/splash-iq3-sustained-42-47tps/implementation_notes.md:14).

2. **The device gate and throughput budgets are inconsistent.** At 5 decimal GB/s, the 128-output budgets are correctly 15.238 GB for 42 and 13.617 GB for 47. Those are budgets for **all physical reads**, including useless speculation, amplification and competing reads—not demand alone. With perfect overlap and no overhead:

   | Device rate | 14.729 GB, 3,400 slots | 13.325 GB, 3,584 slots |
   |---|---:|---:|
   | 5.00 GB/s | 43.45 tok/s | 48.03 tok/s |
   | 4.85 GB/s | 42.15 tok/s | 46.59 tok/s |
   | 4.10 GB/s, approximate internal figure | 35.63 tok/s | 39.38 tok/s |

   Thus the [4.85 GB/s pass gate](/Users/zayaantaha/coding/kaplumba/spec/splash-iq3-sustained-42-47tps/spec.md:100) leaves only **0.36%** wall-time margin for 42, and fails 47 even before overhead. At 5 GB/s the margins are 3.50% and 2.20%, respectively. The separate 2.642 s zero-host-gap residual leaves only **3.22%** wall-time margin for 47; it is a counterfactual from one short trace, not a measured sustained compute ceiling. The source report explicitly says host gaps are not automatically SSD service: [headroom report](/Users/zayaantaha/coding/kaplumba/spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3g-cache-headroom/report.md).

   Measure the actual external device and mixed demand/speculative workload. Failure of these particular gates would reject this proposed path, not prove all 42 tok/s designs impossible.

3. **The 3,400-slot memory reclaim requirement is slightly too small on the stated worst-case arithmetic.** Using decimal GB and `17.5 GiB = 18.790481920 GB`, the calculation is `base − 1.988 + (new cache − 9,200 MiB) + 0.200 − reclaim`:

   | Profile | High base, before reclaim | Reclaim needed | After stated reclaim |
   |---|---:|---:|---:|
   | 60/3,400 | 19.200 GB | **0.410 GB** | 18.800 GB with 0.40: **~9.6 MB over** |
   | 60/3,500 | 19.410 GB | **0.620 GB** | 18.510 GB with 0.90 |
   | 60/3,584 | 19.587 GB | **0.796 GB** | 18.687 GB with 0.90 |

   At the lower 17.151 GB base, corresponding required reclaim is approximately **0.114/0.324/0.500 GB**. These figures reproduce the short-context table, subject to rounding. They assume the 1.988 GB scratch is actually resident and wholly released, the 9,200 MiB is the replaceable resident cache, and the extra 0.2 GB is not already present in the baseline. None is proved by subtracting allocation sizes from a measured peak; peak phases may differ. The 0.90 GB covers the stated high-base projection, but leaves only ~104 MB for 3,584. Measure prefill and decode peaks, exact layout allocations, 8k KV/state and actual reclaim independently. The previous 10,500 MiB startup was refused by the memory planner, so post-prefill growth also requires planner changes. See [spec memory table](/Users/zayaantaha/coding/kaplumba/spec/splash-iq3-sustained-42-47tps/spec.md:62) and [headroom report](/Users/zayaantaha/coding/kaplumba/spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3g-cache-headroom/report.md:42).

4. **The no-copy arena is plausible, but the proposed direct SSD-to-slot path is not the current implementation.** In the inspected `/private/tmp/splash-s2-integrated` checkout, `ExpertStore.cpp:293–299,455–476` lays out projection **planes** in separate arena regions and keeps per-block expert-to-slot tables. `ExpertStore.cpp:2299–2321` reads into shared staging and invokes `MoE::addExpertLoad`; `MoE.cpp:434–439` submits a GPU repack from staging into the arena. Consequently, preserving the current plane layout needs this staging/repack traffic on SSD misses even if L2 promotion is copy-free. Alternatively, a byte-exact sidecar must encode the actual GPU layout and support suitable scattered destinations; contiguous 2.1 MB reads alone do not do that.

   Existing slot tables may provide useful indirection, so a wholly new kernel interface is not necessarily required, but global per-layout allocation, plane offsets, publication after GPU completion, generation-safe leases, rollback, and concurrent GPU/read ownership all need a concrete design and tests. A logical global LRU replay is not evidence this implementation meets the 2% wall budget. The current shared-pool experiment was **26.6% slower** and read **38% more demand bytes**; it does not disprove a protected two-tier design, but is a warning against assuming global pooling is free. [Shared-pool report](/Users/zayaantaha/coding/kaplumba/spec/splash-iq3-expert-prefetch-50tps/evidence/t73af1-shared-isolated-20261102/report.md).

## P1 — Should fix

- **Next-cycle demand cannot generally be issued before its routes are known.** [R6](/Users/zayaantaha/coding/kaplumba/spec/splash-iq3-sustained-42-47tps/spec.md:198) promises both next-cycle demand and predicted reads during current GPU work. Specify which exact routes are causally available, when; predicted reads are speculative until routing resolves. A finite-bandwidth, deadline-aware replay must count in-flight reads that cannot be cancelled, false positives, staging/repack, lease contention, and physical bytes. Report exposed wait, not just aggregate bandwidth.

- **The repack has no demonstrated economic case.** The [spatial replay](/Users/zayaantaha/coding/kaplumba/scratch/spatial-locality.json) gives 4.10× amplification for five adjacent IDs; it does not test learned pairs. For a two-expert line, ≤1.2× amplification requires at least **83.3% of fetched expert payloads to be useful** under that definition. Furthermore, 13.325 GB × 1.2 = **15.99 GB**, already above both 5 GB/s budgets; the separate ≤13.6 GB group-demand gate is therefore essential and must include speculative and padded bytes. A 5 MB predictor is cheap in memory but its accuracy and runtime value are unproven; train and evaluate on disjoint prompts and long contexts before building a sidecar. The 4.2 MB payload versus “~5 MB padded” needs an explicit physical-byte accounting.

- **Acceptance needs stronger sustained and context definitions.** Eight cells and three interleaved repeats are a useful minimum, but 1,024 outputs at 42 tok/s last only ~24 seconds. Four 256-token windows can hide shorter stalls and slow degradation; “four 256-token windows” also leaves outputs beyond 1,024 unspecified. Require full-run coverage, rolling windows and gap distributions, a longer steady-state run or repeated continuous requests, cold/warm cache policy, thermal/device temperature and rate over time, physical I/O and swap sampling. Clarify whether “8,192 prompt tokens” permits another 1,024 generated tokens within the configured context; test the actual maximum live KV position. [R2/R8](/Users/zayaantaha/coding/kaplumba/spec/splash-iq3-sustained-42-47tps/spec.md:146).

- **Averages cannot prove a hard floor.** The matrix says every cell must meet 42, while tasks refer to cell medians. State whether **every repeat** or only its median must pass; a median permits failures. Define the sampled distribution test’s sample size and power via the parent gate, and preserve exact-ID checks for greedy.

## P2 — Nice to have

- Compare alternatives at equal **measured bytes**, including different L1/L2 splits, actual ARC eviction traces and no predictor. The [Belady analysis](/Users/zayaantaha/coding/kaplumba/spec/splash-iq3-expert-prefetch-50tps/evidence/t5b1-belady-bound.md) is a replacement bound at different geometry and byte proxy; it neither validates nor rules out this design.
- Include read-size distributions and queue-depth/latency under simultaneous GPU traffic. A standalone 2 MiB benchmark alone cannot establish the effective mixed-workload rate.

**Smallest changes to make the spec credible:** correct the predictor rows and memory threshold; replace “actually reachable” with conditional hypotheses; gate on measured **total physical bytes and deadline-aware throughput** on the attached device; specify the staging/repack and lease design; and strengthen sustained acceptance to cover every output and longer steady-state behavior. Keep 42 and 47 as targets until those gates pass.