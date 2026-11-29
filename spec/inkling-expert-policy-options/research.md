# Expert retention policy replay: no supported decode candidate yet

## Decision

No policy tested offline supports the requested decode rate within a 3.3 GB residency/staging/source-page allowance. The best tested past-only hybrid (prime-trained hot pins plus LRU) still generates a **26.55 GB packed-miss proxy** in the follow-up decode. At the measured concurrent contiguous-read rate, this is an optimistic 5.58 s of read service, versus the captured 4.88 s for 256 output tokens at 52.5 tok/s. This is not a production timing prediction: misses may be prefetched or served by resident OS pages, and the trace does not record those completion times. It is enough to reject these policies as demonstrated paths to 100 tok/s. No model, GPU, or live service was used.

## Inputs and ranges

- Route trace: `spec/inkling-joint-performance/evidence/live-route-trace-20261130/routes.log`, store 1, 10,258 events, sequence 1–10,258. The byte ledger is `spec/inkling-joint-performance/inkling-expert-sizes.json` (9,523,298,304 packed B; 9,735,634,944 prepared B).
- Train popularity on prime-request decode, sequence 1105–5198. Score on follow-up-request decode, sequence 5245–10258 (5,014 stages, 78,340 routed accesses). The trace is one captured execution, not a statistical sample.
- Replay budget: 3,300,000,000 decimal bytes. Replay budgets prepared expert slots only; it does not reserve staging buffers or count attributable mapped source pages. Therefore all replay results are optimistic against the whole-stack cap.

## Past-only policy comparison

| Policy | Training | Follow-up result | Interpretation |
|---|---|---:|---|
| Global stage-aware LRU (existing baseline) | Empty at sequence 1; carry through preceding trace | Existing committed replay: 9,888 misses / 30.91 GB packed proxy | Past state is retained; still far above the deadline screen. |
| Equal per-layer LRU | No training; 3.3 GB split equally, 137.5 MB per each of 24 blocks | 11,606 misses / 38.45 GB; 411 stages infeasible under their block quota | Static partitioning strands capacity and cannot fit some routed sets. |
| Prime-trained popularity pins only | Counts from sequence 1105–5198; pins use 3.299 GB | 9,191 misses / 29.76 GB | No dynamic space remains; popularity alone is insufficient. |
| Prime-trained popularity pins + LRU | Pins selected from sequence 1105–5198 using 1.731 GB; remaining 1.569 GB is dynamic LRU | **8,447 misses / 26.547 GB**; 53,468 pinned accesses; 145.3 MB packed bytes to initially load pins | Best evaluated past-only policy; agrees with coordinator’s independent 26.54 GB calculation. Still no deadline pass. |

The packed-byte totals count the ledger’s packed size for each routed expert miss. They are not measured device reads: they omit alignment, read coalescing, prefetch, cache residency, staging and whether the same bytes were already in the OS page cache. Popularity pin selection ranks access frequency per prepared byte; selection sees only the stated training interval.

## Decode timing screen (measured and derived separately)

Measured in existing evidence: concurrent SSD plus production MoE fixture achieved 4.755 GB/s median (`spec/inkling-joint-performance/evidence/prefill-io-gpu-overlap.log`). Existing decode-sized read fixture measured 44.33 ms median for one missing expert per layer application and 157 MB/circuit (`spec/inkling-joint-performance/evidence/decode-layer-io.log`). Existing sampled follow-up decoded 256 tokens at 52.5 tok/s, about 4.88 s (`spec/inkling-joint-performance/evidence/live-route-trace-20261130/` capture metadata/logs). These are different fixtures and one captured request; none directly times these replay policies.

Derived optimistic screen: 26.547 GB / 4.755 GB/s = 5.58 s of continuous read service. Even assuming this unusually favorable aggregate rate applies to all replay bytes, the total exceeds the observed 4.88 s request interval. The 100 tok/s target permits 2.56 s for 256 tokens; moving 26.547 GB in that time requires 10.37 GB/s. This arithmetic is only a rejection screen under the explicit assumption that all packed-miss bytes must be read during generation. It does not prove they must be; prior prefetch or resident file pages could change exposed stalls, while those pages still consume the memory cap.

The measured 44.33 ms decode-sized stage also exceeds the roughly 10 ms/token limit for a single token if demand-read latency is exposed. It cannot be multiplied by miss count to infer decode time: the route trace and fixture do not encode causal overlap, grouping or acceptance timing.

## Future-informed prefill reuse bound (oracle only)

The three-pass loop analysis uses all three observed routes and therefore knows future requests. For the 8K prefill repeated 8,189-row loop (sequences 829–874, blocks 6–17), the union requires 5.296 GB prepared; entries seen in at least two passes require 4.943 GB and entries in all three require 4.078 GB. For the 16K 8,192-row chunk (sequences 875–1058), corresponding values are 5.274, 4.892 and 3.972 GB. Even the all-three-pass intersection exceeds 3.3 GB before staging or source pages. These numbers are an oracle set-size bound, not a past-only policy, and do not rule out selective future-aware scheduling or staging.

## Recommendation and gates for any prototype

**No-go for claiming a policy or 8 GB cap acceptance from this replay.** If a narrowly scoped prototype is pursued, test the 1.731 GB popularity-pin + LRU policy first because it is the best past-only result here. Do not change weights, sampling distribution, or KV precision. A prototype must simultaneously demonstrate:

1. Exact sampled output distribution and current answer quality against the same checkpoint/settings.
2. At least 100 generated tokens/s on uncached 1K–16K prompts, with real read completion timestamps proving whether bytes arrive before use.
3. Peak active Studio-stack memory no greater than 8,000,000,000 bytes, counting expert buffers, staging, and resident source pages, with KV subtracted per the confirmed target.
4. Fail-first coverage: deliberately break route-hit lookup and eviction, and show the replay test fails with a targeted message; similarly inject a missed read deadline and memory-cap breach into the end-to-end harness and confirm each is detected.

The 1,000 tokens/s uncached-prefill goal remains a separate gate and is not assessed by this decode-focused policy replay. The main missing evidence is real causal per-layer read/prefetch completion order plus whole-stack active memory attribution under the candidate policy. The trace alone cannot close either gate.

## Reproduction

Run from repository root in this worktree:

```sh
ruby spec/inkling-joint-performance/test_replay_routes.rb
ruby spec/inkling-joint-performance/replay_routes.rb --budget 20000000000 --store 1 < spec/inkling-joint-performance/evidence/live-route-trace-20261130/routes.log
ruby spec/inkling-expert-policy-options/test_policy_replay.rb
ruby spec/inkling-expert-policy-options/policy_replay.rb
```

Policy script/tests are standalone Ruby analysis only. Its tiny fixture tests cover per-layer isolation, an infeasible per-layer stage, training-only pin selection, pin/dynamic transition, and three-pass oracle arithmetic. Sabotage evidence: replacing `cache.key?(expert)` with a constant-false lookup made `test_block_partitions_preserve_another_blocks_hot_slot` fail with `ArgumentError: per-block stage cannot fit`; restoring the lookup returned 5 tests / 17 assertions, 0 failures. Existing route tests pass 6 tests / 26 assertions; full trace replay validates store 1 through sequence 10,258.
