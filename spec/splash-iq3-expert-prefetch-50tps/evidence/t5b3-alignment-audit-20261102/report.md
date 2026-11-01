# T5b.3.1 — join decode misses to source extents

Date: 2026-11-02. Offline analysis of the complete paired T5a.2 trace; no model/GPU process.

Input: `evidence/t5a2-paired-128/slot-events.jsonl.gz`, SHA-256 `b7cd51f4e4aebda3e9e12af2a16057b366b05ce2d75cc758ab7b1587511e8936`.

## Join result

`tools`-independent audit script `join.rb` links each request-1 decode `route_miss_source` to the next `slot_published` for the same block/pool/expert and to all completed source read extents covering that expert. Read jobs pair by block, pool, expert range, projection, piece offset, byte count and speculative flag.

- Decode route begin/end pairs: 2,448 / 2,448.
- Source misses: 13,814; source already ready: 948; not ready: 12,866.
- All 12,866 not-ready events join to source read extents completed by that expert's slot publication; none are unmatched.
- The joined extent set has 37,407 unique operations and 26,735,869,952 native source bytes, including speculative extents that were already in flight.
- Non-speculative read starts in the decode route interval total 36,963 extents and 26,407,026,688 bytes. This is the source-demand volume used in T5b.2; it is not physical-device traffic.

The source demand timestamp (`route_miss_source`) and completion/publication timestamp are present and can anchor per-expert deadlines. This join does not establish when a future target route becomes causally predictable. The bounded candidate trace records actual `read_ahead_plan` times; a future-aware schedule must state a separate optimistic release assumption (for example, full next-cycle labels available at the previous cycle boundary) and must not label that result online or causal.

## Reproduction

```sh
ruby -c spec/splash-iq3-expert-prefetch-50tps/evidence/t5b3-alignment-audit-20261102/join.rb
ruby spec/splash-iq3-expert-prefetch-50tps/evidence/t5b3-alignment-audit-20261102/join.rb
```

Both commands passed. Output:

```text
request=1 decode_routes=2448/2448 source_misses=13814 source_ready=948 source_not_ready=12866
not_ready_joined_to_read_extents_and_publication=12866/12866 unmatched=0
joined_unique_extents=37407 joined_source_bytes=26735869952
extents_per_joined_miss_min_median_max=[1, 3, 3]
decode_window_nonspec_extents=36963 decode_window_nonspec_bytes=26407026688
```

This closes only the trace-alignment prerequisite. The finite-rate/staging schedule and its scenario/sensitivity outputs remain to be built; the byte counts are not a speed claim.
