# T6r cache layout screen — 2026-11-03

## Decision

Reject a fixed per-layout cache allocation as the next runtime change. Its
same-budget gain on the training trace was small, and the allocation lost to
the block-weighted distribution on an independent held-out trace. Do not
increase the cache or trim context/state buffers based on this screen. The
current selected cache change is the independently specified two-tier
L1/L2 expert cache under the same total memory budget; see the active plan's
cache decision and T6r.4. This replay does not establish that the tiered cache
will fit or improve throughput.

## Method

Offline replay only; no model process, GPU, runtime edits, or throughput claim.
The existing exact-layout optimizer
`spec/splash-iq3-sustained-42-47tps/tools/iq3_layout_cache_optimizer.rb` used
the paired 128-output route/slot trace
`../t5a2-paired-128/slot-events.jsonl.gz` to select a per-layout allocation.
The full arena cap was 11,960,631,296 B with L1 fixed at 40 slots/block. The
optimizer's block-weighted comparator was also filled to the same byte cap.
Decode replay included the trace's preceding prefill cache state. Source
demand is exact quantized expert payload bytes per simulated miss; page
alignment, read amplification, prefetch, physical device traffic, and service
deadlines are not modeled.

The 128-output trace's allocation was then evaluated unchanged on the separate
held-out 32-output actual-predictor trace
`../t4-predictor-cache-heldout-20261102/slots.jsonl.gz`, against a block-
weighted allocation using the same full arena cap. Both used L1=40 and the
same L2 payload budget. The held-out replay was warm-seeded by its own prefill.

## Results

| Trace / allocation | L2 slots by layout | Arena bytes | Demand bytes | Misses |
|---|---|---:|---:|---:|
| 128-output, block weighted | 79, 708, 79, 1,101, 236, 1,180, 393 | 11,960,631,296 | 18,804,582,400 | 9,196 |
| 128-output, optimized on same trace | 42, 322, 129, 1,435, 276, 1,225, 463 | 11,960,172,544 | 17,679,513,600 | 8,405 |
| Held-out 32-output, block weighted | 79, 708, 79, 1,101, 236, 1,180, 393 | 11,960,631,296 | 8,549,862,400 | 4,198 |
| Held-out 32-output, 128-trace allocation | 42, 322, 129, 1,435, 276, 1,225, 463 | 11,960,172,544 | 8,851,993,600 | 4,239 |

The training trace improved by 1,125,068,800 B (5.98%). On the held-out trace,
the fixed allocation used 302,131,200 B (3.53%) more demand payload than the
block-weighted allocation. The optimizer-selected allocation was within
458,752 B of the arena cap; the weighted comparator used the exact cap.

The earlier exploratory runs specified only 2,816 L2 slots for the weighted
comparator, which used 9,944,907,776 B and left about 2.016 GB unused. Their
26–32% apparent gains were not equal-memory comparisons and are superseded by
this report.

At 128 outputs, the optimized training trace still projects 138.1 MB of source
payload per output. Even at the separate 4.8 GB/s planning assumption, 50
tok/s allows 96 MB/output before read amplification. This replay therefore
does not establish a 50 tok/s operating point. It is also not a measured SSD
rate or a proof against other causal cache policies.

## Reproduction

```sh
ruby spec/splash-iq3-sustained-42-47tps/tools/iq3_layout_cache_optimizer.rb \
  spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/slot-events.jsonl.gz \
  --byte-budget 11960631296 --l1-slots 40 --request 1 --phase decode
```

The held-out allocation replay uses the module functions
`parse_block_layout`, `select_accesses`, `build_l1_miss_streams`, and
`profile_for` with the allocations reported above and the corresponding trace.
