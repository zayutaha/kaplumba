# Bound historical Inkling KV in RAM

Reduce KV retained by old restore points in long Studio chats. Keep the newest restore point and the live attention windows intact. Older edits may replay from an earlier surviving point. Keep BF16 and preserve context and output. Do not change disk formats or delete token history.

1. At the post-prefill scratch release and after a turn drains, drop unprotected old restore points that pin resident Full pages. Retain the newest resume point, requested and leased states, and the head and newest state per active chain.
2. Trim newly unpinned pages to Slim with the existing memory governor and allocator, then reclaim empty extents while keeping the runway.
3. Prove the current resume point still works and older lookups can fall back. Test the maintenance path with the pruning disabled to prove failure.
4. Before deployment compare a multi-turn Studio workload at approximately 18k with exact verification. Measure physical footprint and KV, prefill and decode throughput, follow-up TTFT and an older branch. Keep the candidate out of Studio if exact output or the normal path regresses.
