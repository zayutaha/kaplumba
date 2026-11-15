# spec/elastic-context-memory — Elastic KV context reserve with dynamic transfer to expert cache

## Goal
Launch the engine with a minimal initial context window reserve (2,048 tokens = ~192 MB KV cache),
allocating the remaining ~1.3 GB of memory budget directly to the expert cache to achieve peak
throughput on short and medium turns. As the conversation grows, dynamically allocate context
memory in discrete +1,024 token chunks (borrowing memory from the expert cache), supporting
resizing mid-generation when needed. When the conversation exceeds the 16,384 token ceiling,
emit a warning and apply a sliding window eviction to maintain constant memory.

## Non-goals / restrictions
1. Exactness: generation output under verification must remain distribution-faithful and exact.
2. Memory ceiling: total physical footprint must never exceed the 17.5 GiB OS budget limit at any point (2k, 8k, 16k).
3. Sliding window eviction must not cause NaN, index corruption, or memory leaks.
4. Quantization constraint: KV cache stays int8 (per current engine config).

## Requirements
R1. Initial launch parameters: initial context window = 2,048 tokens; expert cache arena expanded by the freed ~1.3 GB headroom.
R2. Boundary trigger: monitor token position during generation; when token count approaches the active context boundary, trigger a dynamic chunk expansion (+1,024 tokens).
R3. Mid-generation resizing: safely pause GPU queue, adjust KV cache capacity and reclaim corresponding slots from the expert cache arena, then resume decode.
R4. 16k Warning & Sliding Window: when token position hits 16,384 tokens, emit a visible warning event/log that context limit has been reached, and evict the oldest tokens using a sliding window.
R5. Exactness test: confirm output correctness before and after chunk resizing.
R6. Benchmarks: measure tg/s at 1k, 4k, 8k, 12k, and 16k context lengths, confirming speedup at <4k context and stability up to 16k.

## Acceptance criteria
- AC1. Engine boots with 2k context window and elevated expert memory without memory guard failure.
- AC2. Mid-generation expansion (+1,024 tokens) successfully completes when generating beyond 2,048 tokens without crash or corrupted text.
- AC3. When context reaches 16,384 tokens, warning is logged and sliding window maintains operation without exceeding memory budget.
- AC4. Footprint remains <= 17.5 GiB at all context lengths (2k, 8k, 16k).
