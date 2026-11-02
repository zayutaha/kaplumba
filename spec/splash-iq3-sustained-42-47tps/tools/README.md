# Offline replay tools

Run these commands from the repository root. They consume the paired 128-token
trace at `spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/` and
write JSON to stdout.

```sh
ruby spec/splash-iq3-sustained-42-47tps/tools/two_tier_cache.rb
L1_PROTECT=0 L2_PROTECT=1 ruby \
  spec/splash-iq3-sustained-42-47tps/tools/lookahead_cache.rb \
  spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/slot-events.jsonl.gz \
  1 60 3584 0.615 0.5475 42
ruby spec/splash-iq3-sustained-42-47tps/tools/spatial_locality.rb
ruby spec/splash-iq3-sustained-42-47tps/tools/victim_cache.rb \
  spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/slot-events.jsonl.gz \
  1 1024
```

These are historical replay prototypes. They do not model the selected global
slot arena, payload-copy cost, leases, deadline scheduling, or physical SSD
traffic. `lookahead_cache.rb` samples synthetic future candidates from observed
routes; it is not the real T4 predictor. Use these outputs as offline bounds
and historical evidence only.

`iq3_extent_bandwidth.c` is the no-model random extent harness. It hashes each
read buffer; run it against the attached device only when doing the T0.2 device
gate. The raw source is also retained beside its parent evidence.

Run the focused replay checks with:

```sh
ruby spec/splash-iq3-sustained-42-47tps/test/replay_tools_test.rb
```
