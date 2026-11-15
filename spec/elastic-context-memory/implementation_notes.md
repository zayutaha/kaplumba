# Implementation Notes — elastic-context-memory

## Qwen 3.8 Flash Arithmetic
- GQA: 2 KV heads, head dimension 256, 48 layers, int8 quantization.
- Bytes per token: 2 * 48 * 2 * 256 * 1 = 98,304 bytes = 96 KiB/token.
- 2,048 tokens = 192 MiB.
- 16,384 tokens = 1,536 MiB (1.5 GiB).
- Available elastic transfer: ~1.34 GB = ~640 expert slots across 48 layers (~13 slots/layer).
