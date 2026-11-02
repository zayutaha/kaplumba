# T0.7 grouping-tool handover

- Added `tools/iq3_group_cluster.rb` for existing ExpertStore slot-event JSONL
  or JSONL.GZ traces. It pairs experts within each `[block, pool]`; it checks
  each pool's `pool_init.blocks` membership so the observed pool/layout boundary
  is enforced.
- Inputs are the trace's `route_begin`, `route_hit`, `route_miss`, and
  `route_end` events. By default it scores request `1`, decode phase, and uses a
  2,100,000-byte per-expert payload proxy. Use `--expert-bytes` for another
  proxy and `--min-partner-use 0.8` to exclude pairs whose member-expert
  co-occurrence is below the 1.2x per-pair amplification target.
- Matching is a deterministic greedy approximation: highest
  `2 * co_routed_cycles / (cycles_a + cycles_b)`, then co-route count, then
  expert IDs. It does not solve maximum-weight matching. Unpaired observed
  experts remain singleton reads. It cannot infer unobserved experts or exact
  source payload sizes from the route trace.
- The byte estimate assumes a pair read costs two expert payloads whenever
  either member is used, and a singleton costs one payload. It does not model
  L1/L2 group cache hits, source-read batching, speculation, retries, SSD
  bandwidth, or sidecar construction. This is exploratory amplification, not a
  42/47 feasibility result.
- Tests: `ruby -c` passed for the tool and test. `ruby
  spec/splash-iq3-sustained-42-47tps/test/iq3_group_cluster_test.rb` passed:
  7 runs, 34 assertions. Cases cover known pairs, a 1.2x single-unused-partner
  boundary, pool separation, request/phase filtering, malformed/truncated
  traces, route/pool mismatch, pool membership, CLI output and threshold bounds.
- Fail-first: replaced the `[block,pool]` partition key with a block-only key
  and merged same-cycle expert sets. The boundary test failed:
  `Expected: [[0, 4], [0, 9]]; Actual: [[0, 0]]`. Restored the pool key; the full
  suite passed again.
- Existing short-trace screen:
  `ruby spec/splash-iq3-sustained-42-47tps/tools/iq3_group_cluster.rb spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/slot-events.jsonl.gz --request 1 --expert-bytes 2100000 --min-partner-use 0.8`
  parsed 48 partitions and 2,448 decode route sets, selected 2,036 pairs, and
  estimated 115,239,600,000 useful bytes vs. 119,834,400,000 estimated
  uncached source-read bytes (1.0399x). This is a per-route-set estimate on the 128-token
  trace, not physical SSD demand; it does not pass or predict the spec's total
  physical-byte gate. Run on each complete T0.5 capture before drawing a
  grouping conclusion.
- No model process or GPU was used.
