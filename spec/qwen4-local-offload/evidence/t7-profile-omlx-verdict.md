# Saved profile and oMLX feasibility (2026-12-05)

## Selected llama.cpp profile

The guarded `serve-llama.sh` defaults now match the best exact balanced long-prompt result:

- Unsloth Qwen4-35B-A3B UD-Q4_K_XL; `--no-repack`, mmap/lazy weights.
- MTP2 (`draft-mtp`, max 2), eight GPU-resident MoE layers (`--n-cpu-moe 32`), expert cache off.
- BF16 K/V, 16,384 context, batch 2,048 / ubatch 1,024, one server slot.
- Process-footprint ceiling 12,000,000,000 bytes.

The verified long-prompt result was 230.1 PP / 22.58 TG tokens/s, 60.12 s TTFT, with exact output against MTP2 all-CPU and 164/180 draft acceptance. Nine GPU layers raised TG slightly but lowered PP and raised TTFT; 4,096/2,048 batching and a 256 MiB expert cache both regressed. The 90 TG / 800 PP targets remain unmet.

All settings remain overridable with `QWEN4_CONTEXT_SIZE`, `QWEN4_BATCH_SIZE`, `QWEN4_UBATCH_SIZE`, `QWEN4_EXPERT_CACHE_MIB`, `QWEN4_CPU_EXPERT_LAYERS`, `QWEN4_SPEC_TYPE`, and `QWEN4_SPEC_DRAFT_N_MAX`.

## oMLX verdict

Do not download or run oMLX for this target under the current conditions. The official MLX Qwen4-35B-A3B oQ4e-MTP checkpoint is 35.2 GB on disk; with its n-gram table offloaded, it still requires 22.4 GB of weights before KV and runtime buffers. This machine currently has 16 GB free. More importantly, the current oMLX expert-offload eligibility includes `qwen4_exp` (Qwen3.8-Flash-Next) but not the target's `qwen4_moe` family, so the shipped path cannot reduce those weights to the 12 GB process cap. The target model card lists type `qwen4_moe`; its GGUF checkpoint cannot be passed to the MLX loader. There is no qualifying oMLX speed or quality result.

Sources: [oMLX Qwen4 model card and storage figures](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp), [oMLX expert-offload model eligibility](https://github.com/jundot/omlx/blob/main/docs/experimental/MoE_Expert_Offload.md), [official Qwen4 model config](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json).
