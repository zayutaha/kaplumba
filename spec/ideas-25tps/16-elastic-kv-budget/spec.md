# 16 elastic-kv-budget — lend the empty part of the conversation memory to the part cache
## Goal
Memory for an 8k-word conversation is reserved up front, but a chat at 1–2k words uses a fraction of it. That idle
RAM could hold more parts now and be handed back as the chat grows. Same total footprint, higher hit rate early.
Each +1% hit ≈ −1.5 ms/step. Target: +3–5 hit points at short context → ~+5%.
## Restrictions
No KV quantization, no total-footprint increase (measured), exact, flag-gated. Never evict KV; only the part cache yields.
## Requirements
R1 Allocation-vs-use measurement. R2 ≥300 MB gate. R3 Borrow/release with hard ceiling. R4 Footprint + ABAB.
## Acceptance
Footprint ≤ today at 1k/4k/8k; ≥+4% tg/s at ≤2k context; no loss at 6k; committed.
