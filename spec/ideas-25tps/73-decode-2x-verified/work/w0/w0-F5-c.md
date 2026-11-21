# F5 — Model and expert shapes

All shape constants are from the shipped model family `Qwen4ExpLayout` (Qwen3.8-Flash-Next, GGUF arch `qwen4exp`); the routes trace and live status confirm them. `@15GB` labels the memory-trim/r9 and 24-audit dense breakdowns — tensor set identical to shipped, only arena differs.

| fact | value | label (MEASURED/DERIVED/GUESS) | source path:line |
|---|---|---|---|
| Family / model | Qwen3.8-Flash-Next, `Qwen4ExpLayout`, model type `qwen4_exp_text` | MEASURED | `.../wt-59-t4i/runtime/model/Qwen4Exp.hpp:45-46,94` |
| Layers | 48 (all MoE: `leadingDenseLayers=0`; 24,576 expert slots = 512×48) | MEASURED | `Qwen4Exp.hpp:59`; `.../69-ten-gb-no-loss/evidence/t9/tenGB/BASE_1/result.json:558` |
| Attention vs GDN layers | 12 full/sliding attention, 36 GDN (linear attention). `fullAttentionPeriod=4` → attention = layers with (idx+1)%4==0 (idx 3,7,…,47); GDN = the other 36 | MEASURED/DERIVED | `Qwen4Exp.hpp:76`; `.../QwenHybridLayout.hpp:114-121`; `result.json:415` (attention_layers=12) |
| Experts per layer / total routed | 512 routed + 1 shared per layer; 24,576 routed across 48 layers | MEASURED | `Qwen4Exp.hpp:80`; `routes.jsonl:2` (`experts:512`); `result.json:558` |
| top_k (experts/token) | 10 routed (+1 shared = 11 routes/token) | MEASURED | `Qwen4Exp.hpp:81`; `routes.jsonl:2` (`top_k:10`); `.../ops/MoE.hpp:89-90` |
| Shared expert | 1 slice (`sharedExpertSlices=1`), id 512 in `selected`; gate on; intermediate = 1×640=640 | MEASURED | `.../QwenHybridLayout.hpp:86`; `routes.jsonl:2` (`shared_slices:1`); `.../ModelDescriptor.mm:282` |
| Hidden size | 2560 | MEASURED | `Qwen4Exp.hpp:60`; `routes.jsonl:2` (`hidden:2560`) |
| Expert intermediate size | 640 (per routed expert; gate/up [640,2560], down [2560,640] = 1,638,400 weights each) | MEASURED/DERIVED | `Qwen4Exp.hpp:82`; `routes.jsonl:2` (`expert_intermediate:640`) |
| Vocabulary | 248,320 | MEASURED | `Qwen4Exp.hpp:61`; draft `config.json:56` |
| Per-expert bytes on SSD, six sizes | 460,800 / 524,800 / 627,200 / 704,000 / 870,400 / 921,600 B per projection | MEASURED | `.../69-ten-gb-no-loss/plan.md:54`; `.../implementation_notes.md:309-310`; `.../63-fable-experiments/evidence/e1/run1-server.log` (ledger bytes=) |
| — 460,800 B | iq1s (type 19), q2_0 (type 42) → 2.25 bpw | MEASURED/DERIVED | `.../69-ten-gb-no-loss/bench/rebuild_packed_experts.py:20-22`; `1,638,400×2.25/8=460,800` |
| — 524,800 B | iq2xxs (16), iq2xs (17), iq2s (22) → 2.5625 bpw | MEASURED/DERIVED | same `rebuild_packed_experts.py:20-22` |
| — 627,200 B | iq3xxs (18) → 3.0625 bpw | MEASURED/DERIVED | same `rebuild_packed_experts.py:20-22` |
| — 704,000 B | iq3s (21) → 3.4375 bpw (the checkpoint's headline "IQ3_S") | MEASURED/DERIVED | same `rebuild_packed_experts.py:20-22` |
| — 870,400 B | iq4xs (23) → 4.25 bpw | MEASURED/DERIVED | same `rebuild_packed_experts.py:20-22` |
| — 921,600 B | iq4nl (20) → 4.5 bpw | MEASURED/DERIVED | same `rebuild_packed_experts.py:20-22` |
| Total expert bytes on SSD | 50,292,326,400 B = 46.84 GiB (73,728 projections = 144 tensors × 512 experts; 144 = 3 projections × 48 layers). Packed file 51.15 GB (16 KiB-padded) | MEASURED | `.../69-ten-gb-no-loss/plan.md:54`; `.../24-memory-overhead-audit/implementation_notes.md:5` |
| Dense target weights (total) | 9,064,894,736 B = 9.065 GB (loaded; shipped 10.7 GB config) | MEASURED | `result.json:421` |
| Dense by group, as-stored @15GB | 4.43 GiB total = attn/ssm 2.06 (Q6_K .75 + Q8_0 .75 + Q5_K .27 + IQ4_XS .14 + Q4_K .13 + BF16/F32 .02) + per-layer BF16 misc 1.39 (hc_* 4×.29, router, ple_*) + embed/lm_head 0.81 + shared-expert ~0.15 | MEASURED | `.../24-memory-overhead-audit/implementation_notes.md:9-12` |
| Dense by group, loaded image @15GB | ATTN/GDN 2,044,031,104 B; hc_*→Q8_0 688,128,000; lm_head 533,544,960; shared-expert 146,360,320; router `ffn_gate_inp` 125,829,120; PLE 66,334,720; streamed embed 11,272,448; headers 18,569,088 | MEASURED | `.../splash-memory-trim-r9/implementation_notes.md:28-54`; `.../evidence/t1_breakdown.tsv` |
| Drafter (DFlash) architecture | DFlash2DraftModel: 5 layers (all sliding_attention), hidden 2560, intermediate 7680, 32 query heads / 8 KV heads / head_dim 128, sliding window 2048; dflash block_size 8, conv group 16 / kernel 2, selector rank 256 / top_k 16, target_layer_ids [5,15,25,35,45], target reduction = stream_mean | MEASURED | `~/.kaplumba/models/incoai/Qwen3.8-Flash-Next-DFlash2/config.json:1-56`; `.../ModelDescriptor.mm:657-722`; `.../DraftAttention.h:16-35`; `.../ExecutionGeometry.h:5-6,46,48` |
| Drafter size | 523,436,032 B = 0.523 GB (model.bin 273,170,432 + 5 draft layers 250,265,600) | MEASURED | `result.json:422`; `.../splash-memory-trim-r9/implementation_notes.md:45,53` |
| PLE ("per-layer embeddings") size | Table `per_layer_token_embd.weight`, shape [160, 320001536], IQ4_NL (4.5 bpw) = 28,800,138,240 B = 26.82 GiB | MEASURED/DERIVED | `result.json:514`; `.../24-memory-overhead-audit/implementation_notes.md:7`; `160×320001536×4.5/8 = 28,800,138,240` |
| PLE streaming | Streamed from GGUF via `--ple-memory 25165824` (24 MiB); resident cache 25,165,776 B, capacity 63,608 rows — NOT resident as 26.82 GiB | MEASURED | `result.json:515-516,477`; `.../24-memory-overhead-audit/implementation_notes.md:7`; `.../ModelFactory.cpp:122` |
| PLE compute geometry | pleLayer=1, ngram=3, heads=(3−1)×8=16, head_dim=160 (width 2560), conv taps 4; QSA indexer 4 heads × dim 128, top 512 blocks × 4 tokens | MEASURED/DERIVED | `Qwen4Exp.hpp:85-93`; `.../QwenHybridLayout.hpp:162-165` |

Notes:
1. `formats` in routes.jsonl is a 6-entry array = [routed gate, up, down, shared gate, up, down] internal quant-format indices; `dominant_format` is the layer's most common one (`.../ops/MoeTrace.hpp:58`; `.../ops/MoE.cpp:574`). Example values seen: [9,0,9,1,2,6], [12,1,12,0,43,6], dominant 9/12 — these are internal IDs, NOT the GGUF type IDs (16-23,42) that map to the six byte sizes.
2. Internal-format-ID → byte-size mapping: NOT FOUND. The byte sizes are taken directly from the E1 ledger and the packed-expert rebuild script, and cross-checked by bpw arithmetic; I did not guess the ID mapping.
3. The shared expert (id 512) is the 11th route per token; visible in `selected` at stride 11 (10 routed + 1 shared); confirmed by `routesPerToken()`.
4. All 48 layers are MoE (no leading dense layers); 24,576 expert slots measured. Hyper-connections: 4 streams, rank 320.
5. Expert total 46.84 GiB by GGUF type (IQ4_NL 17.14, IQ3_XXS 10.17, IQ2_S 10.01, IQ3_S 6.71, IQ4_XS 0.83, type-42 1.98) agrees with 50,292,326,400 B native.
6. Dense totals at 15 GB only; do NOT substitute the 4.969 GB shipped arena for the 9.375 GB r9 arena — tensor sets are the same.
7. Rebuilt packed `experts.bin` = 51.15 GB (16 KiB padding per projection) vs 50.29 GB native; engine reads native projections from GGUF shards when packed file absent.
8. Every number above verified against its cited source on disk; no model/engine was loaded or built.
