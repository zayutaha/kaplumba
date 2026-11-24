# plan
10 parallel agy research jobs (cxjob, worker agy), one angle each, own folder ~/.kaplumba/dev/r95/aNN (WORKER-RULES.md
there), shared read-only traces. Angles (tasks/aNN.md):
a01 horizon value: k-cycle oracles (k=1,2,4,8,16,32) — how much of Belady needs how much future; upper bounds.
a02 Belady imitation: train on Belady's eviction decisions (pairwise/listwise ranking, LRB/PARROT-style), not next1.
a03 cross-layer signals: this cycle's routes at OTHER layers (already routed earlier in the cycle / previous cycle)
    as features for layer L's future use.
a04 sequence model: tiny GRU/1D-conv over each (layer, expert) usage history (and per-row weights) predicting next-k use.
a05 reuse-distance / hazard modelling per expert: survival model → expected next-use time → evict max.
a06 admission/bypass: never cache predicted one-shot experts (bypass slots), probation tiers (S3-FIFO/W-TinyLFU
    variants tuned on these traces).
a07 dynamic per-layer allocation: global pool with marginal-utility slot moves between layers (ghost lists).
a08 two-tier with the OS page cache: exclusive arena + ~2 GB LRU page-cache tier; what to keep where; count tier-2
    hits as half-cost; optimise joint cost (bytes from SSD).
a09 token/draft signals: whether row_contexts / verify rows / draft structure in the trace (or a documented engine
    signal: lookahead predictions, draft tokens) predict next-cycle expert sets; quantify information available.
a10 topic/phase signals: conversation-level drift (sliding expert-usage vectors, change detection) to predict
    medium-horizon (5–50 cycle) reuse — the part a 1-cycle oracle misses.
