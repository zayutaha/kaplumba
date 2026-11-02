# Handover: L1-aware grouped-read replay

Implemented in worktree `/private/tmp/kaplumba-group-tiered`, branch
`work/iq3-group-tiered`.

## Files

- `tools/iq3_group_tiered_replay.rb`
- `test/iq3_group_tiered_replay_test.rb`
- This note

No shared spec/task files, existing replay/cluster tools, or Splash source were
changed.

## Model

Consumes the existing `iq3-group-cluster-v1` map and slot-event JSONL or gzip
trace via `IQ3GroupReplay`. Each block has an L1 reservation measured in
expert-payload slots; one global L2 LRU is shared across blocks. A pair group
uses two logical slots and a singleton uses one. Cache keys include
`[block, pool, members]`, so same-numbered experts in different partitions are
not shared.

L1 eviction demotes the group to L2; an L2 hit promotes it to L1 if its group
fits that block's reservation. Those operations move ownership metadata only.
No payload copy is counted. If the requested group is absent from both tiers,
the source read is charged for every expert in the group, including an unused
partner. There is no artificial padding. Groups too large for a tier bypass or
remain in the larger tier; occupancy counters expose both tier and combined
logical-slot peaks.

## Validation

Commands:

```sh
ruby -c spec/splash-iq3-sustained-42-47tps/tools/iq3_group_tiered_replay.rb
ruby -c spec/splash-iq3-sustained-42-47tps/test/iq3_group_tiered_replay_test.rb
ruby spec/splash-iq3-sustained-42-47tps/test/iq3_group_tiered_replay_test.rb
```

Focused verification commands and output:

```text
ruby -c .../tools/iq3_group_tiered_replay.rb                  Syntax OK
ruby -c .../test/iq3_group_tiered_replay_test.rb              Syntax OK
iq3_group_cluster_test.rb:                                   7 runs, 34 assertions, 0 failures
iq3_group_replay_test.rb:                                    9 runs, 62 assertions, 0 failures
iq3_group_tiered_replay_test.rb:                            10 runs, 67 assertions, 0 failures
```

All suites also reported zero errors and zero skips.

Fail-first sabotage changed source-byte charging from `members.length *
expert_bytes_proxy` to `requested_count * expert_bytes_proxy`. The focused
one-of-two pair test failed as intended: expected 200 bytes, actual 100 bytes.
The correct full-group accounting was restored and the entire suite passed.

CLI integration check on the existing trace and a generated cluster report:

```sh
ruby spec/splash-iq3-sustained-42-47tps/tools/iq3_group_cluster.rb \
  spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/slot-events.jsonl.gz \
  --request 1 --expert-bytes 2100000 --min-partner-use 0.8 > /tmp/iq3-tiered-groups.json
ruby spec/splash-iq3-sustained-42-47tps/tools/iq3_group_tiered_replay.rb \
  spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/slot-events.jsonl.gz \
  /tmp/iq3-tiered-groups.json --request 1 --l1-slots-per-block 60 \
  --l2-expert-slots 3400 > /tmp/iq3-tiered-result.json
```

Exploratory output: 2,448 route sets, 8,505 source misses, 22,575,000,000
physical source bytes, 26,563 L1 hits, 10,185 L2 hits, and zero payload copies.
This is a short-trace replay only; it is not a 42/47 feasibility result.

## Limits

- Uses the cluster report's single `expert_bytes_proxy`; it does not account for
  exact per-layout byte sizes or variable extents.
- Reports source-byte demand, not actual device throughput, queueing, latency,
  cache residency in the OS, GPU overlap, or decode-wall time.
- Does not model speculative reads, retries, failed/canceled reads, prefetch
  protection, leases/in-flight slots, or read deadlines. Add their full physical
  bytes in a later model before treating this as a device-byte budget.
- L1/L2 movement is metadata-only by design; zero payload-copy cost is a model
  invariant, not a measurement of a runtime implementation.
- Pairing/report quality depends on the upstream cluster map. Cross-partition
  pairing is rejected by the cluster map/trace parser.

No model or GPU was loaded.
