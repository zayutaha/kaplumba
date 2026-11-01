# T5b.1/T5b.2 — fixed-capacity IQ3_S cache oracle

Date: 2026-11-02. Offline replay only; no model process or GPU loaded.

## Method

Tool: `tools/iq3_belady_cache_bound.rb`. It consumes a complete `ExpertSlotTrace`, preserves event order and pool identity, and computes two future-aware bounds at a fixed per-pool capacity:

1. **Full-trace Belady:** starts with empty pools and uses farthest-next-use replacement over the complete trace, scoring misses only for the selected request/phase. It is a replacement-only oracle with future knowledge.
2. **Free-target-warmup Belady:** replays only the scored request/phase and starts each pool with the first K distinct experts that request will use, at zero timed cost, then uses farthest-next-use replacement. This is more optimistic than causal warmup and is not a realizable online policy.

Both weight logical misses by `pool.arena_bytes / pool.slots`. This is an arena-byte proxy, not source bytes, physical storage traffic, an I/O deadline schedule, or throughput. The trace begins with runtime warmup and prefill events; full-trace Belady can use all later events. The free-warmup arm intentionally grants the measured decode a perfect initial cache and free loads.

## IQ3_S request 1 decode at 86 slots/pool

Input trace: `evidence/t5a2-paired-128/slot-events.jsonl.gz`, SHA-256 `b7cd51f4e4aebda3e9e12af2a16057b366b05ce2d75cc758ab7b1587511e8936`; paired `decode.jsonl`, SHA-256 `5650743825cc663448bc4a927bdcdc0070eb8c66347ff1c90ce9b581e996edc3`. The capture used IQ3_S layout `df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3`, Splash source commit `c096d3554518b9a104cc6b664f966c67af7f4c3e`, binary SHA-256 `0ab274aa55b381e6408072968db92d923d3f428482a1b479a92e8343dade602a` and metallib SHA-256 `394aab6e0ed99a9362b2a7e7a48d02a272dd570c48c0dea934b3248820e834d1`. The trace has 1,719,897 complete events; request 1, decode phase has 48 pools and 54,876 route accesses. Uniform capacity uses 8,669,642,752 arena bytes.

| Policy | Misses | Arena-byte miss proxy | Change vs observed ARC |
|---|---:|---:|---:|
| Observed ARC | 13,814 | 28.908 GB | baseline |
| Uniform-capacity LRU | 14,692 | 30.691 GB | 6.2% higher |
| Full-trace Belady, empty initial pools | 6,913 | 14.432 GB | 50.1% lower |
| Belady with free perfect request warmup | 6,548 | 13.663 GB | 52.7% lower |

The optimistic free-warmup oracle therefore still has nearly half the observed ARC arena-byte miss proxy. It gives no evidence that the current-capacity replacement policy alone can remove the much larger amount of traffic needed for 50 tok/s.

### Uniform capacity sweep

The same scored decode was replayed at several uniform per-pool capacities. These are hindsight replacement diagnostics, not loadability or runtime tests:

| Slots/pool | Expert arena allocation | Full-trace Belady proxy | Reduction vs ARC | Free-warmup Belady proxy | Reduction vs ARC |
|---:|---:|---:|---:|---:|---:|
| 86 | 8.670 GB | 14.432 GB | 50.1% | 13.663 GB | 52.7% |
| 100 | 10.081 GB | 11.603 GB | 59.9% | 10.772 GB | 62.7% |
| 128 | 12.904 GB | 7.833 GB | 72.9% | 6.806 GB | 76.5% |
| 160 | 16.130 GB | 5.896 GB | 79.6% | 3.634 GB | 87.4% |
| 192 | 19.355 GB | 5.133 GB | 82.2% | 1.390 GB | 95.2% |
| 256 | 25.807 GB | 4.927 GB | 83.0% | 0.078 GB | 99.7% |

The conditional storage budget below calls for an 82.2% demand-source reduction, but these cache values are arena-byte proxies from another capture. Directionally, even the free-warmup oracle does not reach that reduction until 160 slots/pool, whose 16.130 GB expert arena alone is about 15.02 GiB; adding KV, weights, draft state, runtime and staging would leave only about 2.98 GiB for every other process allocation under the 18 GiB process guard, so it is unlikely to fit. At 128 slots/pool, the oracle proxy reduction is 76.5% and the arena is already 12.904 GB (~12.02 GiB), leaving under 6 GiB for all other process footprint. This is not a proof of actual source bytes, rate feasibility, or a universal cache bound, but it makes simple uniform capacity growth an implausible route under the current guard. The full machine-readable sweep, including per-pool profiles, is `evidence/t5b1-belady-capacity-sweep.json`, SHA-256 `d0d072ce93bf8192de6ab7a45c73ebcad2fc46de3df4958b13cb90131f40646d`.

## Relation to the conditional storage budget

The separate T7.3e service-timed request measured 38.073 GB of ExpertStore demand source bytes and 41.923 GB of whole-device reads from first output through completion over 128 outputs. At that request's roughly 2.65 GB/s whole-device read rate, 50 output tokens/s would allow about 52.9 MB/output; the observed demand source bytes were about 297.4 MB/output, an **82.2% conditional reduction**. This assumes the observed read rate is the sustainable concurrent service capacity and that those bytes are model-related; it is a conditional budget, not a universal SSD ceiling.

The Belady arena-byte proxy is from a different capture and cannot be converted directly into source bytes. Comparing the percentages is directional only: even the oracle's 52.7% proxy reduction is materially below the conditional 82.2% demand-source reduction target. This does not prove that every cache/data-path design fails; it rejects the claim that choosing better victims within the current pool geometry is already enough.

### Paired-trace source extent volume

A separate pass over the same paired 128-output trace counted non-speculative `read_start.bytes` whose start falls between request 1's first decode `route_begin` and final decode `route_end`: **36,963 extents / 26,407,026,688 bytes = 206.305 MB per emitted output**. These are exact bytes submitted by the native source-read path in this trace; they are not physical-device bytes and can include reads satisfied by an OS cache. The decode route interval was 12.625 s. If every byte reached storage at the separate T7.3e whole-device rate of 2.65 GB/s, 50 tok/s permits 53.0 MB/output and this trace would need a **74.3% reduction** in those source bytes. This is a conditional cross-capture calculation, not an observed source-byte reduction or physical lower bound. It is distinct from T7.3e's 38.073 GB ExpertStore counter and 82.2% conditional reduction; neither measurement may be substituted for the other.

Reproduction from the repository root:

```sh
ruby -rjson -rzlib - <<'RUBY'
path = 'spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/slot-events.jsonl.gz'
request = '1'
events = []
Zlib::GzipReader.open(path) do |gzip|
  gzip.each_line do |line|
    row = JSON.parse(line)
    events << row if %w[route_begin route_end read_start].include?(row['kind'])
  end
end
begins = events.select { |e| e['kind'] == 'route_begin' && e['request'].to_s == request && e['phase'] == 'decode' }
route_ids = begins.to_h { |e| [e['route'], true] }
ends = events.select { |e| e['kind'] == 'route_end' && e['request'].to_s == request && route_ids[e['route']] }
first_ns = begins.map { |e| e['timestamp_ns'] }.min
last_ns = ends.map { |e| e['timestamp_ns'] }.max
reads = events.select { |e| e['kind'] == 'read_start' && e['timestamp_ns'].between?(first_ns, last_ns) && !e['speculative'] }
bytes = reads.sum { |e| e['bytes'] }
puts "route_events=#{begins.size}/#{ends.size} span_s=#{(last_ns - first_ns) / 1e9} extents=#{reads.size} bytes=#{bytes} bytes_per_128_outputs=#{bytes / 128.0}"
RUBY
```

## Reproduction and checks

```sh
ruby spec/splash-iq3-expert-prefetch-50tps/test/iq3_belady_cache_bound_test.rb
ruby spec/splash-iq3-expert-prefetch-50tps/tools/iq3_belady_cache_bound.rb \
  --trace spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/slot-events.jsonl.gz \
  --request 1 --phase decode --capacities 86 \
  > spec/splash-iq3-expert-prefetch-50tps/evidence/t5b1-belady-86.json
```

Focused test result: 8 runs, 16 assertions, pass. Fail-first changed farthest-next-use eviction to nearest-next-use; the known sequence test failed (expected 4 misses, observed 5), and the cold arm of the warmup fixture failed (expected 4, observed 6). Restored the oracle and reran the suite successfully. Full per-pool output and identities: `evidence/t5b1-belady-86.json`, SHA-256 `6f55b5b5b19c5c4da8e035ca4f7bf26ae0022db1ef9c4f481d8f3ffc97c9be08`.

## Decision

Do not spend the next runtime change solely on an ARC/LRU victim-order tweak at 86 slots/pool. The result leaves two materially different avenues open: more effective resident capacity under the hard memory guard, or an I/O/data path that substantially reduces source bytes or overlaps the exact demand before its deadline. A finite-rate staging/deadline oracle remains separate work; the cache oracle does not answer it.
