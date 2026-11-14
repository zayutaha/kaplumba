# Plan
Angles (one Haiku each):
- h1-traces: mine existing traces/evidence (spec/ideas-25tps/*/evidence, ~/.kaplumba/scratch) for patterns: per-layer miss rates, repeated experts across cycles, cycles that are unusually slow, what fraction of reads come from which draft position.
- h2-host-gpu: the 38 ms GPU + 12 ms host/signal/encode: per-layer kernel list in engine (~/.kaplumba/dev/wt-stack), what can run while waiting on SSD (reorder layers' work so GPU never idles), shared-expert/attention work done before routed experts arrive.
- h3-long-context: how cost changes with chat length (KV, attention, PLE), multi-turn reuse, whether prefix/turn caching can skip work exactly.
- h4-literature: recent papers/repos (2025-2026) on SSD-offloaded MoE inference with speculative decoding (e.g. expert caching, MoE-aware drafting, flash offload); extract techniques not on our dead list. Web allowed.
Mapping: R1-R3 -> each agent.
