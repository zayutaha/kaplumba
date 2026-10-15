# Implementation Notes: Decode $\ge 18.0\text{ tok/s}$ ($\le 4\text{k}$) and $\ge 16.0\text{ tok/s}$ ($16\text{k}$)

Running log per `AGENTS.md §5`. Factual and dense.

## Baseline Measurements (2026-10-15)

- **Machine:** Apple M4 Pro (20 GPU cores, 273 GB/s peak, 24 GiB unified RAM).
- **Model:** `~/.kaplumba/models/Gxma-repacked` (EXL3 ~3.0 bpw weights, 6 bpw head, ~12.6 GiB resident memory).
- **Settings:** `temperature = 1.0, top_k = 64, top_p = 0.95` and `temperature = 0.0`.
- **Baseline throughput:**
  - Short context (31 prompt tokens): 14.98 tok/s (66.7 ms/step)
  - 2k context (1,994 prompt tokens): 14.09 tok/s (71.0 ms/step)
  - 4k context (3,974 prompt tokens): 13.99 tok/s (71.5 ms/step)
  - 8k context (7,994 prompt tokens): 13.76 tok/s (72.6 ms/step)
  - 16k context (15,974 prompt tokens): 13.05 tok/s (76.6 ms/step)
- **Current Latency Breakdown per Step (~68.5 ms total):**
  - `gate_up_gelu`: 26.37 ms (60 layers, 5.20 GB weights)
  - `down_proj`: 13.39 ms (60 layers, 2.60 GB weights)
  - `qkv_proj` + `qk_proj`: 11.54 ms (2.17 GB weights)
  - `o_proj`: 7.04 ms (1.30 GB weights)
  - `head/gemv`: 4.15 ms (1 layer, 1.06 GB weights)
  - `attention`: 0.96 ms (short) $\to$ 7.45 ms (16k)
  - Norms & elementwise: 3.80 ms
  - Dispatch & command gaps: 2.16 ms
