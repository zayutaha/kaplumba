# Goal
Reduce actual unified RAM occupied by Inkling's KV cache at equal conversation length and answer quality. Measure both while generating and after a turn finishes.

## Basis for investment
An idle live snapshot showed 2,302,672,896 allocated KV bytes (2.14 GiB), zero active pages, 627 cached pages and 39 free slots. The engine reported 132,120,576 bytes reclaimable. That is a concrete first target. Cached pages can still be valuable. The entire 2.14 GiB is not waste. Window trimming already operates: 288 cached pages were full and 339 slim. Full and slim storage costs are 6 MiB and 1 MiB per 32 tokens respectively. Every legitimately convertible full page therefore saves 5 MiB of payload before extent rounding.

## Requirements
1. At ready, during prefill, during decode, at end of turn and after idle, report KV allocated bytes, live payload, full/slim cached payload, free slots, fragmentation, backing shared by branches and transient peak during compaction. Separate KV from expert memory, resume state, scratch, OS compression and disk. Measure at 8,192, 32,768 and near 65,536 total tokens including generation.
2. First return empty or provably redundant storage. Investigate exactly which leases and resume points require full local-attention pages after a turn. Retain each byte needed for any supported exact continuation. Preserve global-attention history. Count actual backing returned, including temporary source/destination overlap.
3. Preserve BF16 values, context length, model settings, greedy output IDs and sampled distribution. No quantization, shortened windows, extra disk spill, blanket cache flush or shifting memory costs to weights, disk or another process.
4. Record absolute MiB and percentage savings separately for peak and retained memory. Report bytes per token for a single growing chat and additional bytes for a shared-prefix branch. Report latency as a regression guard only.

## Acceptance and decision
Target a 50% reduction in physically allocated KV RAM on the same representative workload. Evaluate active 32k/64k decode separately from idle multi-turn retention. A reduction that occurs only at idle is an idle-only result. Before building a runtime candidate, use a trace of page owners and allocation extents to show that exact changes could return at least half the baseline backing. Require five paired runs, a corresponding reduction in engine physical footprint beyond baseline noise, no repeatable latency regression, and all existing correctness gates. Stop if the byte budget cannot close.

## Candidate and feasibility bound
Maintain full local-attention backing only for the union of windows required by active readers and supported fast resume points. Share immutable backing only for provably identical pages under identical model, token, position and media history. Release backing once the last owner and GPU reader finish. Existing trim and compaction already do part of this; measure the additional eligible pages first.

A second idle sample contained 2,142 MiB allocated, 284 full and 288 slim cached pages. Halving requires returning 1,071 MiB. With identical page count, shrinking a full page saves 5 MiB before extent rounding. Even assuming all 126 MiB reported reclaimable can be released independently, another 189 full-to-slim conversions are needed. Do not add the two savings unless an extent replay proves they are disjoint.

For one linear chat with 32-token pages and one 32-page full window, the optimistic uncompressed payload is 1 MiB per page plus 160 MiB for the window: 1,184 MiB at 32k and 2,208 MiB at 64k. Verify actual window boundary and in-flight requirements. If active allocation is already near this bound, trimming cannot halve it. As a separate offline feasibility experiment, apply reversible byte shuffling and a lossless codec to representative BF16 pages, including all metadata. Require bit-identical round trips and model total resident backing with the active working set uncompressed. Only benchmark a runtime prototype if the full budget supports 2× and the global-attention reads can meet the existing decode latency gate.

## Open questions for measurement
How much reclaimable backing survives normal idle maintenance? How many full pages are required by distinct resume windows versus stale leases? The snapshot cannot answer either.
