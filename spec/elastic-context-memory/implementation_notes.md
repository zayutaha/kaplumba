# Implementation Notes — elastic-context-memory

## Qwen 3.8 Flash Arithmetic
- GQA: 2 KV heads, head dimension 256, 48 layers, int8 quantization.
- Bytes per token: 2 * 48 * 2 * 256 * 1 = 98,304 bytes = 96 KiB/token.
- 2,048 tokens = 192 MiB.
- 16,384 tokens = 1,536 MiB (1.5 GiB).
- Available elastic transfer: ~1.34 GB = ~640 expert slots across 48 layers (~13 slots/layer).

## Dynamic Context & Paging Architecture
- In the splash engine, context is paged in dynamic 416 KiB blocks (`KvPool`) rather than allocating a monolithic 1.5 GiB buffer up-front.
- The server starts with `--max-context 16384` so that requests can grow dynamically up to 16k tokens without re-launching or blocking.
- When memory pressure approaches physical limits, the server uses SSD cache paging (416 KiB pages) for cold KV blocks.

## Client Sliding Window Implementation
- Located in `/Users/zayaantaha/.kaplumba/bin/splash-chat`:
  - `trim_sliding_window(messages, max_tokens=16384)`: Runs prior to sending request. If estimated conversation length approaches 16,384 tokens (within 1,024 margin), it emits `[warning: context exceeded 16384 tokens; applying sliding window eviction to oldest messages]` and deletes the oldest user/assistant turn pair while strictly preserving the initial system prompt (if present).
  - In `chat()`: Intercepts server-side context errors (e.g. `ContextLengthError` emitted when tokenized prompt > limit), logs the warning, trims the oldest history turn, and retries seamlessly.

## Test & Sabotage Verification (AGENTS.md §3.4)
- Test script: `spec/elastic-context-memory/bench/test_all_elastic.py`
  - Normal test: verified small conversations remain untouched (3 messages preserved), oversized conversations (>16k tokens) trigger eviction, system prompt at index 0 is preserved, and reactive retry on server context error succeeds.
  - Sabotage test: ran with `--sabotage` (disabling trimming logic); asserted that the test fails immediately with diagnosable message: `AssertionError: Large chat must trigger trim`. Reverted sabotage; clean run passed with code 0.
