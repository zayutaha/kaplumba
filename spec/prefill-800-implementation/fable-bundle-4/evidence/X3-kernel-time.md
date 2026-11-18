# X3 per-kernel GPU time, paste5k (traced run, flag SPLASH_OP_TRACE; build agent/radical-64a 35a5ac7)
Traced mode commits+waits each dispatch, so per-kernel GPU µs are isolated (no overlap); TTFT traced 23.0 s.
Answer md5 traced = untraced = 47452f3071195907d4b76af5ab70ec7e (identity OK).
GPU busy sum in prefill window: 11.888 s over 9,067 dispatches (MEASURED).

| Group | Kernels | GPU s |
|---|---|---:|
| Routed experts | moe_expert_gguf_m32l_gate_up_mixed 2.051, m32l_a (down) 1.423, m32l_gate_up 1.001 | 4.475 |
| Expert slot copy | moe_expert_load | 0.652 |
| MoE glue | gather_rows 0.126, combine 0.089, route select/group 0.010 | 0.225 |
| Dense GGUF projections | q80 2.100, q6k 1.449, q5k 0.600, iq4xs 0.371, q4k 0.339, bf16 0.049, af4g64 0.037 | 4.945 |
| Attention | sparse q8 0.559, reduce 0.021, qkv 0.018, gate 0.009, store 0.003 | 0.610 |
| GDN | scan 0.316, prepare 0.040, gate 0.030 | 0.386 |
| Hyper-connections | combine 0.154, norm 0.141, mix 0.087, low/init/mean 0.007 | 0.389 |
| Conversions | gguf_float_bf16_f32 0.156, bf16_bf16 0.018 | 0.174 |
| Indexer, PLE, other | | ~0.03 |

Routed-expert useful rate (DERIVED): 22.12 TFLOP / 4.475 s = 4.94 TFLOPS (dense projections reach ~7.0-7.2).
Padding (MEASURED from metadata, approximate): down IQ4_NL 4.7%, down Q2_0 13.8%, fused gate/up 1.5-16.8% by quant.
Metadata caveats: the iq4xs class reports executed < live (bug), and summed live rows exceed 4,788×10×48, so treat
padding as indicative only.
Machine-state caveat: untraced TTFT was 16.4/16.5 s for this build AND 17.4 s for the unchanged E1 build in the same
session (E1 measured 12.27 s earlier). The box was loaded (concurrent clang builds, 2.7 GB swap in use), so no
timing comparison is made from these runs.
