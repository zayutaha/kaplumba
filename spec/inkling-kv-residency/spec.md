# Bound historical Inkling KV in RAM

Reduce KV retained by old restore points in long Studio chats. Keep the newest restore point and the live attention windows intact. Older edits may replay from an earlier surviving point. Keep BF16 and preserve context and output. Do not change disk formats or delete token history.

1. At the post-prefill scratch release and after a turn drains, drop unprotected old restore points that pin resident Full pages. Retain the newest resume point, requested and leased states, and the head and newest state per active chain.
2. Trim newly unpinned pages to Slim with the existing memory governor and allocator, then reclaim empty extents while keeping the runway.
3. Prove the current resume point still works and older lookups can fall back. Test the maintenance path with the pruning disabled to prove failure.
4. Before deployment compare a multi-turn Studio workload at approximately 18k with exact verification. Measure physical footprint and KV, prefill and decode throughput, follow-up TTFT and an older branch. Keep the candidate out of Studio if exact output or the normal path regresses.

## Follow-up acceptance

The target is about 1.6 GiB less resident engine memory at roughly 18k context on a workload that reproduces the reported large historical cache. Compare like phases and the same messages. The 372 Full-page snapshot identified the opportunity, but measured only retained cache after a reply. Require exact native output and no measurable TTFT, prefill throughput or decode throughput regression for normal follow-ups or an older branch. An exactness failure rejects a candidate immediately. Use interleaved repeated measurements to assess timing variation.
