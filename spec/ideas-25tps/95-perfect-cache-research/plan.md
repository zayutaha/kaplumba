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

## Round extension (user 2026-11-24: "also opencode hy4 free — deploy 30 agents"): a11–a30 on opencode/hy4-flash-free
a11 ARC (adaptive replacement cache) and CAR, tuned per layer.
a12 LIRS / LIRS2 (inter-reference recency).
a13 CLOCK-Pro and S3-FIFO (small/main/ghost FIFO queues).
a14 online mixture of experts-of-policies (LeCaR / CACHEUS regret-weighted LRU+LFU mixing).
a15 cross-conversation popularity priors: static pinned hot set per layer + dynamic rest; pin-set size sweep.
a16 bigger GBM / feature engineering on spec 94's learn.py (interactions, more decay rates, ranks within cycle).
a17 small attention/transformer over a window of the last N cycles' usage for each layer.
a18 rejected-draft-row signal: do experts picked by draft rows (rows > accepted) in cycle t predict cycle t+1 picks?
a19 router-weight-mass soft-LFU: decayed sum of routing weights instead of counts; grid over decay and mixing.
a20 within-layer expert co-occurrence graph: if A is used now, which B follow within k cycles; graph-boosted retention.
a21 reply-position effects: early vs late in a reply, turn boundaries, cycles after prefill; position-aware policy.
a22 optimal static per-layer slot allocation from traces (hot layers more slots) + per-layer LRFU half-life tuning.
a23 cost-aware eviction (GreedyDual-Size-Frequency): refetch cost differs if the expert is likely still in the OS page
    cache; evict cheap-to-refetch ones first; score in SSD bytes, not hits.
a24 offline reinforcement learning / contextual bandit eviction trained on traces (reward = future hits).
a25 nearest-neighbour cycles: find past cycles with similar usage vectors; predict next-cycle sets from what followed.
a26 first-order Markov model of expert sets per layer: P(e at t+1 | set at t), learned transitions as retention score.
a27 minimal feature set / distillation: smallest engine-cheap policy keeping ≥90% of the best learned gain.
a28 learning curves & generalisation: train size vs gain; sc1→sc2 transfer; overfitting diagnostics; what data volume
    is needed.
a29 Belady-gap decomposition: which experts/layers/positions account for the gap (one-shot experts, bursty experts,
    long-period experts); report where the remaining points are.
a30 hybrid prefetch-aware eviction: evict experts that the existing next-layer lookahead (P≈0.49, R≈0.56 from spec 87)
    would refetch anyway vs ones it would miss; quantify value using the trace's routes as the prediction proxy.

## Target extension (user 2026-11-24: "we need 80% with 4 GB"): a31–a33, opencode hy4
Single-tier Belady at 4–4.5 GB is 69–74% (provable optimum for one cache), so ≥80% at a 4 GB arena requires counting
the OS page cache (outside our footprint, already holding 1.4–2.7 GB of experts) as an exclusive second tier.
Metric for a31–a33: % of decode lookups served WITHOUT the SSD (arena hit + page-cache hit), arena = 40 slots/layer
(~4 GB), page-cache tier modelled as an LRU of P GB (P = 2, 3, 4) that only holds what the arena does not
(exclusive: reads into the arena are not kept by the page cache; arena evictions are inserted into the tier).
a31 exclusive two-tier simulation: today-style arena + exclusive LRU tier vs inclusive (today); best realistic policy
    pair; Belady two-tier bound.
a32 learned placement for two tiers: which evicted experts deserve the page-cache tier vs dropping (use spec 94
    features); target ≥80% SSD-free at 4 GB arena + ≤3 GB tier.
a33 engine mechanics on macOS: how to make the page cache exclusive and steerable without growing it — F_NOCACHE
    reads for arena-bound experts, F_RDADVISE / pre-reads to place evicted experts, madvise/fcntl limits, what macOS
    actually does (cite docs/source; code reading only, no model runs). Estimate the achievable SSD-free rate.
