# Exact web search cartridges
## Goal
Reduce repeated prefill after web search by reusing the complete continuation state for an identical rendered prefix.
## Restrictions
Keep BF16 KV, exact continuation state, current sampling, and existing RAM limits. No sparse attention, quantization, shifted KV, or reuse of stale search results. Preserve conversation isolation. Use only this Mac.
## Requirements and acceptance
1. Run search normally. Reuse only if complete ordered token prefix, model/runtime identity, settings affecting state, and conversation namespace match.
2. Use bounded local storage or the existing bounded cache. On mismatch, corruption or eviction use normal prefill. No new permanent RAM allocation.
3. Demonstrate saved prefill tokens on repeat and cold/warm output parity. Test changed results, conversation, and model identity and prove mismatch tests catch a deliberately weakened key.
## Open questions
None.
