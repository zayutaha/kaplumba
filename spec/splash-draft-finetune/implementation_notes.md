# Implementation notes — splash-draft-finetune
- 2026-11-07: spec created after the user approved lifting "don't touch the draft model" for a fine-tune of the same architecture. Success bar is ≥ +30% tok/s.
- Draft: ~/.kaplumba/models/incoai/Qwen3.8-Flash-Next-DFlash2/ (model.safetensors 1,206,140,008 B; config: block 8, target_layer_ids [5,15,25,35,45], selector_rank 256, selector_top_k 16, 5 sliding-attention layers, hidden 2560, inter 7680).
- Context: the floors analysis (scratch/research/agy/r7-floors.md, checked) shows that with the draft frozen, even perfect kernels plus SSD cap out at about 34–39 tok/s, realistically about 30. Tokens per cycle is the only multiplier.
- Tooling: python3 has torch 2.8 (MPS available) and mlx 0.29.3.
