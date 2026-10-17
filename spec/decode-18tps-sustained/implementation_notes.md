# Implementation Notes: Sustained 18.0+ tok/s Decode on Gemma 4 31B

## 2026-10-17: Spec Initialization & Post-T119 Baseline State

### 1. Hardware & Environment
- Machine: Apple Silicon M4 Pro (20 GPU cores, 273 GB/s memory bandwidth, 24 GiB unified RAM).
- Model: Gemma 4 31B EXL3 (~12.04 GB weights) at `~/.kaplumba/models/Gxma-repacked`.
- Verified Baseline (Post T117–T119):
  - Greedy 16 tokens: 16.58 tok/s (60.3 ms/tok).
  - Greedy 64 tokens: 16.03 tok/s (62.4 ms/tok).
  - Multi-turn interactive chat (temperature 1.0, top_k 64, top_p 0.95):
    - Turn 1 (23 ctx): 16.02 tok/s (62.4 ms/tok).
    - Turn 2 (212 ctx): 15.74 tok/s (63.5 ms/tok).
    - Turn 3 (478 ctx): 15.61 tok/s (64.1 ms/tok).
    - Session average: 15.67 tok/s.
  - Raw GPU forward step execution time: 58.9 – 60.1 ms/tok.

### 2. Mathematical Target
- 18.0 tok/s = 55.55 ms/tok.
- Required GPU execution reduction: ~4.5 - 5.5 ms per token.
- Sustained target: 256 tokens generation across contexts up to 4,096 tokens, supporting 32k context.
