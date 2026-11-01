# T5a.2 — Complete native IQ3 route-trace screen

Date: 2026-11-01. Model layout: `df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3`. Splash source: `/private/tmp/splash-s2-integrated`, commit `c096d3554518b9a104cc6b664f966c67af7f4c3e`. Binary SHA-256: `0ab274aa55b381e6408072968db92d923d3f428482a1b479a92e8343dade602a`; metallib SHA-256: `394aab6e0ed99a9362b2a7e7a48d02a272dd570c48c0dea934b3248820e834d1`.

## Capture

One directly launched, guarded production server used the Stage 13 profile (9,200 MiB isolated ARC pool, overlap execution, staged MoE, DFlash, bounded:1 read-ahead, prefetch limit 1, INT8 KV, FP32 state). `SPLASH_MOE_TRACE_LIMIT_BYTES=536870912` allowed the trace to finish. The 83-token short prompt generated 128 greedy tokens (seed 42); this diagnostic request had zero cached prompt tokens. Traces were enabled, so this is not an acceptance throughput run.

The complete MoE trace has 23,712 route records, zero dropped records, and `truncated=false`. Request ID `1` has 816 prefill and 2,400 decode route records (48 MoE blocks × 17 prefill chunks and 50 decode cycles). Native token/decode traces reconcile all 128 output IDs over 50 cycles; the baseline analyzer reports 10.002 tok/s using its documented first-batch-excluded token timing, 12.648 s summed inclusive cycle-command wall, and 10.046 s contained host-wait total. The last two are diagnostic aggregates; host waits overlap and are not disk or shader attribution. Receipt says 0 cached prompt tokens. Completion and exactness acceptance remain not assessed.

A first attempt with the default 64 MiB MoE trace bound ended with 15,140 dropped records and was discarded. The complete retry is `moe-routes.jsonl.gz` (SHA-256 `54b31e3a0c3938c36bafa97032ceb684462091898c8bf02491b5a8f0d3bede`); decompression reproduces the raw JSONL SHA-256 `8be2010c9b2d04bc242c5939a845064522200abee7c847310ec832efa3f7b1c6`. The trace identity and end markers were checked before analysis. Token/cycle reconciliation is in `reconciliation.json`.

## Offline route-overlap screen

For each layer, selected routed expert IDs on rows whose logical positions were before the next cycle's start were used as a retrospective previous-cycle history. On the next cycle's first row, the union of those IDs covered 10,741/23,520 routed edges (45.67%); the candidate union averaged 18.9 unique expert IDs per layer. Ranking that prior history by frequency covered 4.61%, 8.92%, 16.66%, 29.24% and 40.29% with top-1/2/4/8/16 IDs respectively.

These are hindsight overlap numbers, not a causal predictor result: the row-retention boundary is reconstructed from the following cycle's position, and the trace has no expert residency snapshot. They do not include source bytes, transfer deadlines, admission/repack time or whether a candidate was already resident. Therefore they cannot establish cache-miss reduction or throughput. Even the top-16 history shortlist leaves most first-row routes uncovered; blindly widening read-ahead is unlikely to close the 5× gap to 50 tok/s and risks repeating the measured over-prefetch regression.

## Paired ExpertStore trace follow-up

The follow-up capture enabled `SPLASH_MOE_TRACE` and `SPLASH_EXPERT_SLOT_TRACE` together on the same 128-token request. It is archived in `../t5a2-paired-128/`; both traces completed without drops. The paired native trace reports 128 output IDs over 51 cycles at 10.049 tok/s (trace-on diagnostic; 0 cached prompt tokens). ExpertStore recorded 41,062 decode route hits and 13,814 misses across 48 blocks. Per-block hit rates ranged from 52.5% (block 0) to 94.4% (block 15), with a 76.3% median.

The runtime emitted 11 read-ahead plans targeting block 0 over 51 decode cycles. Their source block-47 cycles were 17, 18, 19, 43–50; the last had no following cycle in the capture. Comparing each candidate to the next block-0 route set, only 1 of the 10 candidates with an observed following cycle appeared in that cycle's selected routed experts. Layer 47 still had 10–59 demand misses per cycle (median 17). Thus the wraparound prefetch exists in source and occasionally issues, but it rarely predicts the next cycle's block-0 route in this workload. It cannot explain or close the 5× throughput gap.

Offline per-block LRU replay used the complete slot-event access order, including startup/warmup routes, and counted misses only during request 1 decode. At the current 86 slots/block, replay predicted 14,692 misses versus 13,814 observed under ARC. Increasing uniformly to 100 slots/block predicted 12,456 (9.9% fewer slot-byte-proxy misses than observed ARC); 128 predicted 8,828 (36.0% fewer); 192 predicted 4,208 (69.5% fewer); 256 predicted 2,848 (79.4% fewer); and 384 predicted 2,369 (83.0% fewer). Weighting each block's misses by its measured arena bytes/slot gives the same percentages. These are cache-policy counterfactuals, not measured source-byte or speed results. The current expert arena is 8.67 GB across 4,128 slots; a uniform 192-slot geometry would require about 19.3 GB for the expert arena alone, before other model/runtime memory, beyond the 18 GiB process-footprint guard. A 100-slot geometry adds about 1.41 GB of expert arena but predicts only a ~10% miss reduction.

This evidence narrows the next direction: neither the existing wraparound prefetch nor a small redistribution of the fixed pool can deliver the required 70–84% byte reduction. Any viable 50 tok/s plan needs a measured source-byte service rate plus a much larger improvement in route residency, weight-source traffic, or both. The LRU replay is an offline screen and should be repeated with byte-accurate demand-read events before changing cache allocation.

## What the traces prove and what remains unknown

The paired `ExpertSlotTrace` adds request/cycle route identities, ordered prefetch plans, and per-piece source read start/finish timestamps and byte counts. Joined with the MoE and decode traces, this proves which planned candidate was later routed. Gaps remain: speculative read-piece records do not carry the originating route serial, and the decode trace records row retention only at cycle completion. A causal adapter must join source-route timestamps and exact read intervals, label retention only after its decision becomes available, and reject ambiguous joins. Do not infer process-level physical I/O from these logical read events.

Next required step is a tested adapter over the paired traces. It must preserve event timestamps and route identity, derive candidate bytes only from unambiguous read intervals, and expose row-retention decision time separately from route availability. Any ambiguous source-read join stays unknown. Keep throughput control captures trace-off and compare exact output IDs.

## Artifacts and reproduction

- `manifest.json`, `completion.json`, `chat-receipt.json`, `chat.raw`
- `tokens.jsonl`, `decode.jsonl`, `reconciliation.json`
- `moe-routes.jsonl.gz` (complete native route trace)
- `../t5a2-paired-128/` (same-request MoE + ExpertStore slot traces, receipt, token/cycle reconciliation)
- Repeatable cache screen: `ruby spec/splash-iq3-expert-prefetch-50tps/tools/iq3_slot_cache_replay.rb --trace spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/slot-events.jsonl.gz --request 1 --phase decode --capacities 86,92,100,128,160,192,256,384,512`; output is `../t5a2-paired-128/cache-replay.json`.
- Analyzer: `ruby spec/splash-iq3-expert-prefetch-50tps/tools/iq3_baseline_analysis.rb --manifest spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-route-capture/manifest.json --output spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-route-capture/reconciliation.json`
