# Implementation notes — splash-draft-finetune
- 2026-11-07: spec created after the user approved lifting "don't touch the draft model" for a fine-tune of the same architecture. Success bar is ≥ +30% tok/s.
- Draft: ~/.kaplumba/models/incoai/Qwen3.8-Flash-Next-DFlash2/ (model.safetensors 1,206,140,008 B; config: block 8, target_layer_ids [5,15,25,35,45], selector_rank 256, selector_top_k 16, 5 sliding-attention layers, hidden 2560, inter 7680).
- Context: the floors analysis (scratch/research/agy/r7-floors.md, checked) shows that with the draft frozen, even perfect kernels plus SSD cap out at about 34–39 tok/s, realistically about 30. Tokens per cycle is the only multiplier.
- Tooling: python3 has torch 2.8 (MPS available) and mlx 0.29.3.
- T2 done (agy, 2026-11-07). Prompts are in ~/.kaplumba/scratch/draft-ft/prompts/: train.jsonl has 3,000 and heldout.jsonl has 200, split 1/3 per domain with 20% multi-turn. Sources: UltraChat 200k (MIT), GSM8K (MIT), ARC (CC-BY-SA 4.0), MMLU (MIT), WritingPrompts (MIT). There is no exact overlap, and the max Jaccard between splits is 0.478.
- Q1 answered (Q1-training-code.md): NO public DFlash2 training code exists. z-lab/dflash is Apache-2.0 and covers v1 inference only, and inco.ai has not released training. So T4 must reimplement the forward pass, with the engine's DFlashDraft as the parity reference.
  - Model: 603M params in 81 tensors. Features from 5 layers are concatenated to 12,800 dims, then fc [2560, 12800].
  - The selector codebooks are 2×[248320, 256], about 127M params; freeze them in the first pass.
  - Memory: full fine-tune with AdamW peaks around 12 GB; LoRA r=32 around 4 GB.
