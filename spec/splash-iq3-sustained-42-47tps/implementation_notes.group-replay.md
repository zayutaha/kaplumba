# Grouped-read replay handover

- Added `tools/iq3_group_replay.rb`. It consumes the existing ExpertStore slot
  trace (`.jsonl` or `.jsonl.gz`) and JSON output from
  `iq3_group_cluster.rb` with schema `iq3-group-cluster-v1`.
- Group-map input requires `expert_bytes_proxy` and `partitions[]`; each
  partition contains integer `block`, integer `pool`, pair entries with
  `expert_a`/`expert_b`, and `unpaired_experts`. It rejects malformed pairs,
  duplicate partition keys, experts assigned to multiple groups, missing
  trace experts, and a trace block that changes pools. Trace validation checks
  begin/end records, footer event count, truncation flag, pool membership,
  matched route begin/end records and the selected request/phase.
- Capacity is one global LRU measured in expert-payload slots. A pair occupies
  two slots, a singleton one. A miss reads the complete unpadded group payload;
  a group larger than capacity is charged as a miss and bypasses insertion.
  The replay does **not** model the runtime's per-block L1 reservations.
- It reports useful expert bytes, source bytes charged on misses, total and
  miss-only amplification, LRU hits/misses/evictions/bypasses, and pair partner
  use. It omits speculation, retries, SSD/device rates and latency, filesystem
  cache, GPU overlap, and other concurrent I/O. The grouping report and replay
  use the same short trace below, so the sample is in-sample exploratory data,
  not held-out evidence or a 42/47 result.
- Test command: `ruby spec/splash-iq3-sustained-42-47tps/test/iq3_group_replay_test.rb`
  → **9 runs, 62 assertions, 0 failures/errors**. Both `ruby -c` checks and
  `git diff --check` passed. Tests cover full-group miss bytes, exact LRU hits,
  recency/evictions, too-small-capacity bypasses, per-block/pool cache scope,
  invalid cross-pool block assignment, trace footer/truncation/route errors,
  bad/missing group-map entries, and CLI JSON.
- Fail-first: changed a pair miss to charge only requested-member bytes. The
  one-of-two test failed with `Expected: 200; Actual: 100`. Restored full pair
  payload charging; the complete suite passed again.
- Example commands:

  ```sh
  ruby spec/splash-iq3-sustained-42-47tps/tools/iq3_group_cluster.rb \
    spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/slot-events.jsonl.gz \
    --request 1 --expert-bytes 2100000 --min-partner-use 0.8 > /tmp/iq3-groups.json
  ruby spec/splash-iq3-sustained-42-47tps/tools/iq3_group_replay.rb \
    spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/slot-events.jsonl.gz \
    /tmp/iq3-groups.json --capacity-expert-slots 6464 --request 1
  ```

- Short-trace screen on 2,448 route sets with the 0.8 partner-use grouping:
  - 3,400 expert-slot global LRU: 29,899 hits, 15,354 misses, 12,436
    evictions; useful bytes 115,239,600,000; estimated source bytes
    39,761,400,000; total ratio 0.3450; pair partner use 0.8979.
  - 6,464 expert-slot global LRU (2,880 + 3,584 profile capacity, with no L1
    reservation model): 37,106 hits, 8,147 misses, 2,760 evictions; useful
    bytes 115,239,600,000; estimated source bytes 21,640,500,000; total ratio
    0.1878; pair partner use 0.8979.
  These total ratios include cache reuse; source bytes exceed the 13.62 GB/15.24
  GB target budgets in both runs. They are not acceptance values: the trace is
  short/in-sample, layout sizes use a proxy, and the cache omits L1 reservations,
  speculation, retries and device behavior.
- No model process or GPU was used.
