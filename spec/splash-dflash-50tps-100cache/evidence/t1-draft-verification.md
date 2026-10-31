# T1 Draft Model Checkpoint Verification

**Spec:** `spec/splash-dflash-50tps-100cache`  
**Date:** 2026-10-31  
**Status:** COMPLETE (Sabotage verified per AGENTS.md §3.4)  

---

## 1. Drafter Checkpoint Provenance

- **Drafter Identity:** `Qwen3.8-Flash-Next-DFlash2`
- **Location:** `/Users/zayaantaha/Library/Application Support/Splash/models/.resolved/aeb411f12c35583f451f5413aec5a6f941bd538c35863e9a579e237312303511/draft`
- **Architecture:** `DFlash2DraftModel`
- **Configuration Parameters:**
  - `hidden_size`: 2560
  - `num_hidden_layers`: 5
  - `intermediate_size`: 7680
  - `vocab_size`: 248320
  - `target_layer_ids`: `[5, 15, 25, 35, 45]`
  - `dflash_config.block_size`: 8
- **Weights Geometry:**
  - On-disk `model.safetensors`: **1,206,140,008 bytes (1,150.26 MiB)**
  - In-memory quantized footprint: **523,436,032 bytes (499.19 MiB)**

---

## 2. Fail-First Sabotage Demonstration (AGENTS.md §3.4)

- **Sabotage:** Altered `hidden_size` to 1024 (invalid for Qwen3.8 hidden dimension 2560).
- **Result:** Harness rejected the config immediately with:
  ```text
  Invalid hidden_size: 1024
  ```
- **Reversion:** Restored valid config (`hidden_size: 2560`). Harness passed.
- Test script: `spec/splash-dflash-50tps-100cache/tools/verify_draft_model.rb`.
