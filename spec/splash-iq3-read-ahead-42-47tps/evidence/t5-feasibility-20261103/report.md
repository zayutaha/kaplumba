# Feasibility screens: verification, cache and early expert prediction

2026-11-03. User requested feasibility tests and new ways to predict future expert loads. These are exploratory measurements, not implementation or acceptance of T5 and not proof of 50 tok/s.

## Native interleaved verification screen

Same pinned T2a binary and model as `../ssd-attribution-20261103/report.md`, same 127-token prompt, greedy seed 42, 256 actual outputs, `SPLASH_EXPERT_SERVICE_TIMING=1`, 9,425,928,192-byte expert arena, one-lane staging, bounded:1 read-ahead, and direct launch. Sequential A/B/A/B model processes, where A uses `--verify-rows auto` and B uses `--verify-rows all`; separate model instances never overlapped. No route or decode JSONL tracing. Timing instrumentation cost and OS process footprint were not independently measured. System swap rose during first startup (about 1,092 MiB before launch, 1,198 MiB at request start), then stayed at 1,182 MiB after A1 throughout the subsequent three requests. Record startup growth; per-request snapshots do not bound swap peaks.

| Run | Mode | Decode tok/s | Demand GB | Prefetch GB | Drafted / accepted |
|---|---|---:|---:|---:|---:|
| A1 | auto | 8.9306 | 61.905 | 11.589 | 183 / 125 |
| B1 | all 8 | 4.9256 | 136.587 | 9.333 | 708 / 154 |
| A2 | auto | 9.0390 | 60.744 | 11.599 | 178 / 125 |
| B2 | all 8 | 4.9352 | 136.587 | 9.333 | 708 / 154 |

All four output text strings have SHA-256 `700f92216637bedc20c1d4cee2a9966e05570fa9948d3e5616df9046d837be6b`; text equality is not token-ID or sampled-distribution proof. Full-width verification almost doubled time and increased demand reads by about 2.2x for this prompt. These are 256-token diagnostic screens; they cannot establish sustained throughput. Status, swaps, request, server logs, compressed SSE and runner are retained in `a1/`, `b1/`, `a2/`, `b2/` and `speculation-screen.rb`.

## Long-trace clairvoyant fixed-access cache

`oracle-expert-cache-source.rb` replays the existing 1,024-output request 1 in `../t3-traces/run1/slots.jsonl.gz`: route-hit and route-miss events are grouped by the existing per-layout pools with capacities 990, 353, 1,061, 320 and 637. It uses farthest-next-use replacement, perfect future knowledge and free initial fills, with exact native expert payload sizes from `IQ3LayoutCacheOptimizer.source_expert_bytes`. It ignores leases, read-ahead contention, deadline costs, alignment, extra staging storage and physical I/O; the trace's verified token paths and slots are held fixed. Fully resident single-block pools have no route-miss stream here.

Observed trace: 418,327 traced accesses, 129,867 recorded route misses. The idealized simulation gives 60,923 misses (85.44% hit rate) and 123,310,361,600 bytes of modeled source payload, 120.42 MB/output. The observed route-miss payload proxy is 262,858,009,600 bytes; it is not the same as the 238.033 GB measured demand-source bytes because route misses can already be source-ready. The oracle assumes its future is correct, takes its starting fills for free, and does not charge any prefetch. With the additional assumption that all oracle payload comes from SSD at the separately measured 3.35 GB/s, it implies about 27.8 tok/s before other costs; this conditional estimate is not a universal bound on a changed routing, cache size, compressed storage or speculative verifier.

Independent sanity check `ruby test-oracle.rb` compared the replacement algorithm to exhaustive state search over 9,837 tiny sequences/capacities. Sensitivity probe: changing `miss+=1` to `miss+=0` in the candidate failed at `seq=[0, 1] cap=1 candidate=0 exact=1`; the unmodified check passed. This checks the toy oracle algorithm, not trace completeness, byte attribution or all runtime behavior.

## Can earlier layers predict later cold experts?

`early-router-cold.rb` tests an exploratory association predictor: use up to the first 16 actual routed expert IDs from block 0 as features; count co-occurrence with later block misses from earlier cycles; evaluate request 1 only after 64 training cycles and freeze the predictor after request 1 for the independent request 2. `layer-lookahead-cold.rb` repeats using the router four blocks before each target layer. For each prediction it reconstructs a snapshot of currently published slots, removes candidates already resident, and reports native expert payload. It is a causal feature/label replay but its slot snapshots, ranker, and formulas are an exploratory implementation, not validated live cache behavior; it does not simulate leases, evictions caused by guesses, route-ready source staging, scheduling, end-to-end latency or physical I/O.

On held-out request 2, using block-0 features and only one cold guess per later block covers 4.78% of cold-miss payload at 24.30% candidate precision: 11.410 GB candidate payload for 57.997 GB of candidate-eligible cold-miss payload. Ten guesses cover 26.04% at 13.24% precision, requiring 114.100 GB of candidate payload. Existing-resident candidates are filtered at the feature snapshot; candidate bytes may be avoided or repeated in an actual scheduler. Predictor training and memory costs are not measured. Four-block lookahead at one guess covers 4.51% at 23.43% precision; the median measured feature-to-demand interval was 15.785 ms in the heavily traced run, not a production deadline guarantee. Both learned associations outperform a simple per-layer historical-miss-frequency comparator in this offline replay, but their waste is prohibitive without a materially better predictor or selective admission.

The previous-cycle same-layer identity rule, `expert-history-predictability.rb`, covered only 5.39% and 6.97% of subsequent recorded misses for requests 1 and 2 respectively. Its naive candidate-precision numbers do not filter already-resident experts and are not prefetch efficiency.

## Wider drafts and exact-weight compression samples

`draft-candidate-replay.rb` checks the saved greedy candidate lists against the known target continuation. At observed rejection points, the correct next token was among the first four recorded draft candidates in 79 of 122 cases across both requests. An idealized future-aware selection across the fixed observed anchors averaged 4.505 and 4.360 outputs per cycle from the first 16 candidates, versus observed 1.893 and 1.842. This uses future target tokens as an oracle, does not execute branches or verify subsequent state, has no branch-memory or read cost, and is not a speed bound or achievable throughput. Sampled-exact tree verification remains unproven.

`gguf-expert-sample.rb` inspected eight named tensors from blocks 0–2 of the first GGUF shard, sampling 128 KiB from five expert positions per tensor. Zlib level-1 on the original samples retained approximately 92.5–100% of the bytes; bytewise XOR of each of four sampled experts against expert 0 retained approximately 99.2–100.04%. It is a small nonrepresentative sample, not a bound on specialized lossless compression. It rejects only this basic XOR-plus-zlib approach as an obvious fourfold traffic reduction.

`/private/tmp/suffix-proposal-test.rb` (also saved here) checked causal prompt/output suffix copying at the original cycle anchors. Context length 2 found a previous continuation for 66 of 541 anchors in request 1 and 8 of 139 in request 2; only 22 and 4 continuation tokens respectively matched. Longer exact contexts matched less. This is an offline teacher-forced exploratory screen; no live proposal method or speed claim is implied.
