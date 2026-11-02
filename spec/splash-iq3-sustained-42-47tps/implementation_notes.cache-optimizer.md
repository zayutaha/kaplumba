# T0.3g — per-layout L2 allocation optimizer

## Scope and environment

- Worktree: `/private/tmp/kaplumba-layout-cache-optimizer`, branch
  `agent/t03g-layout-cache-opt`, based on Kaplumba `f7a04e91`.
- Own files only: `tools/iq3_layout_cache_optimizer.rb`,
  `test/iq3_layout_cache_optimizer_test.rb`,
  `evidence/t0.3-memory/layout-cache-optimizer.json`, and this note.
- Ruby 2.6 compatibility matters: avoid `filter_map` and newer syntax.
- No model or GPU was used.

## Implementation

The tool maps trace blocks to exact quantized layouts through each layout's
`status_arena_bytes_per_block`, computes expert payload bytes from the input
quant formats, fixes the 60-slot-per-block L1, then searches per-layout L2
counts under the exact Metal arena alignment and total byte cap. Its objective
is source-demand payload bytes, not miss count. The comparison allocation is
block-weighted; with an explicit byte budget and no comparison count, it picks
the largest block-weighted L2 allocation that fits the same budget. Explicit
comparison allocations above the budget are rejected.

Decode replay now starts from a cold process state, applies prefill accesses to
L1/L2, then scores decode accesses. The report also includes a decode-only cold
control. A promotion removes the expert from L2 before it becomes L1 resident;
the replay raises if an expert is resident in both tiers. L1 reservations above
the block's expert universe are rejected.

## Tests and fail-first checks

Focused command:

```sh
ruby -c spec/splash-iq3-sustained-42-47tps/tools/iq3_layout_cache_optimizer.rb
ruby -c spec/splash-iq3-sustained-42-47tps/test/iq3_layout_cache_optimizer_test.rb
ruby spec/splash-iq3-sustained-42-47tps/test/iq3_layout_cache_optimizer_test.rb
```

Latest result: **11 runs, 60 assertions, 0 failures, 0 errors**.

Fail-first observations:

- Replaced byte objective with miss-count objective: brute-force fixture failed
  (`expected 17,301,504`, `actual 22,020,096` source-demand bytes).
- Omitted the L2 delete during promotion: exclusive-tier test errored with
  `exclusive L1/L2 residency violated after promotion; stale-slot hit is unsafe`.
- Disabled prefill seeding: warm decode test failed (`expected 1` L2 hit,
  `actual 0`).
- Disabled the L1-vs-expert-universe check: boundary test failed because the
  later arena-budget error replaced the expected `exceeds experts_per_block`
  diagnostic.
- Made default comparison ignore the byte cap: same-budget test errored with
  `comparison allocation (144 L2 slots) exceeds byte_budget 23789568`.

All sabotages were restored and the focused suite was rerun successfully.

The first full-trace run after adding prefill seeding was stopped after about
three minutes in the serial per-layout capacity sweep. The exact sweep is now
forked by layout when `Process.fork` is available; the fallback uses the same
search serially. Per-layout capacity is bounded by the maximum unique L2 victim
keys in any one request, because this replay resets cache state between request
IDs. The paired-trace evidence is being recomputed with this version.

## Evidence command and limits

```sh
ruby spec/splash-iq3-sustained-42-47tps/tools/iq3_layout_cache_optimizer.rb \
  spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/slot-events.jsonl.gz \
  > spec/splash-iq3-sustained-42-47tps/evidence/t0.3-memory/layout-cache-optimizer.json
```

The input has 379,805 prefill and 57,530 decode route accesses. The final
prefill-seeded result is recorded in
`evidence/t0.3-memory/layout-cache-optimizer.json`. At the exact 9,971,449,856 B
cap, the block-weighted comparison uses 1,869 L2 slots and projects 28.635 GB
of decode source-demand payload. The optimized allocation uses 2,000 slots
distributed `[13, 150, 21, 391, 215, 889, 321]`, occupies 9,971,417,088 B, and
projects 27.355 GB: 1.279 GB (4.47%) fewer decode source-demand bytes and 1,015
fewer source misses. The separate cold-decode projection is 35.100 GB for the
comparison and 34.701 GB for the optimized allocation; it is reported to show
the effect of prefill seeding, not as the primary decode result.

The result is only an exploratory replay of one paired 128-output trace. It
uses exact layout payload sizes, but not page-read amplification, retries,
read-ahead, prediction errors, GPU staging/repack costs, physical SSD traffic,
or context variation. The memory byte cap is an arithmetic projection, not
live approval. It is not a throughput or acceptance result.
