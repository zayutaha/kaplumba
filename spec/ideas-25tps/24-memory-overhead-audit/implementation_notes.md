# implementation notes

## T1 GGUF tensor table (offline, done)
Reader: ~/.kaplumba/scratch/mem-audit/gguf_table.py (stdlib only, outside repo). Input: splash-iq3-abliterated/IQ3_S
shards 00001+00002 (what ~/.kaplumba/models/splash-iq3 symlinks to). GGUF v3, arch qwen4exp, total tensor bytes 78.09 GiB.
- Routed experts 46.84 GiB (IQ4_NL 17.14, IQ3_XXS 10.17, IQ2_S 10.01, IQ3_S 6.71, IQ4_XS 0.83, unknown ggml type 42 1.98
  = blk.*.ffn_down_exps for 9 layers; sized by offset delta, type 42 not in our table).
- per_layer_token_embd [160, 320001536] IQ4_NL = 26.82 GiB (PLE table; engine uses --ple-memory 24 MiB, so not resident).
- Dense (non-expert, non-PLE) 4.43 GiB: per-layer misc BF16 1.39 (hc_* hyper-connection mats 4x0.29, ffn_gate_inp,
  ple_*), attn/ssm Q6_K 0.75 + Q8_0 0.75 + Q5_K 0.27 + IQ4_XS 0.14 + Q4_K 0.13 + BF16/F32 0.02, embed/lm_head 0.81,
  shared-expert ~0.15. Quantized-dense only (excl. BF16/F32 norms and hc): projections at q6_K 3.78 GiB / q5_K 3.17 GiB.
  NOTE: a first-pass table had PLE inside "dense" (42.9 GiB at q6_K) -- wrong, corrected here.
- Splash-iq3-packed experts (~/.kaplumba/models/splash-iq3-packed/experts) are a separate on-disk copy used by SPLASH_EXPERT_PACKED.

## Rule change (coordinator): no engine/server start while drafter training runs
One audit run was launched before the rule arrived. It loaded the engine and served one request, then was stopped by
SIGTERM to its own process group (audit_run PID 2128, lockf 2130, server 2131, engine 2140). Lock verified free.
The drafter job (PID 78627, refine_train.py, ~0.8 GB RSS at check time, earlier 5.9 GB) was untouched.

## T3 requant projections (offline)
Dense = non-expert, non-PLE tensors (4.43 GiB as stored). Quantized-dense part projected by element count:
q6_K 3.78 GiB, q5_K 3.17 GiB, q4_K 2.59 GiB (saving vs q6_K: q5_K -0.61 GiB, q4_K -1.19 GiB). The BF16 hc_*/router
(1.39 GiB) and F32 norms are not requantized in this projection.

## Python server import RSS
Known from coordinator: 69 MB footprint at import (not re-measured; no server start).
