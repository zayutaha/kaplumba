All shape numbers below are cross-checked against the shipped-config route trace (28,416 records), the DFlash config, and the per-tensor memory ledger. `formats` IDs are from `QuantFormat.h`.

| fact | value | label | source path:line |
|---|---|---|---|
| Target layers | 48 (`blk.0`–`blk.47`) | MEASURED | `spec/qwen38-streamed-mtp/implementation_notes.md:843-844`; `splash-memory-trim-r9/evidence/t1_breakdown.tsv` |
| Full-attention layers | 12: {3,7,11,15,19,23,27,31,35,39,43,47} (every 4th; `fullAttentionPeriod=4`, `(L+1)%4==0`) | MEASURED/DERIVED | `t1_breakdown.tsv` (tensor sets); `runtime/model/QwenHybridLayout.hpp:64,115-116`; `qwen38-streamed-mtp/implementation_notes.md:843-844` |
| GDN (linear-attention) layers | 36 (the other layers; `ssm_*`, `attn_qkv`, `attn_gate` tensors) | MEASURED/DERIVED | same as above |
| Routed experts / layer | 512 | MEASURED | `69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl:2` (all 28,416 records) |
| Shared expert | 1 per layer, index **512** in `selected` (exactly 8 occurrences per 8-row record); `shared_slices=1` | MEASURED | `routes.jsonl:2`; counted over all records |
| top_k | 10 | MEASURED | `routes.jsonl:2` |
| hidden / expert_intermediate | 2560 / 640 | MEASURED | `routes.jsonl:2`; `QwenTarget.cpp:228-229` |
| Shared-expert intermediate | 640 (1 slice × 640) | DERIVED | `routes.jsonl:2`; `runtime/model/ModelDescriptor.mm:348` |
| Expert projection shape | gate/up = 2560×640, down = 640×2560 (1,638,400 elements = 6,400 blocks of 256; Q2_0 uses 25,600 blocks of 64) | DERIVED | `routes.jsonl:2`; `runtime/metal/abi/QuantFormat.h:100-120` |
| Vocab | 248,320 | MEASURED | `~/.kaplumba/models/incoai/Qwen3.8-Flash-Next-DFlash2/config.json:52`; `qwen38-streamed-mtp/implementation_notes.md:844` |
| 460,800 B/projection | **down in Q2_0** (GGUF type 42: 18 B/64 elems → 25,600×18) | MEASURED+DERIVED | `X3-route-report.md:17-19`; `QuantFormat.h:120` |
| 524,800 B | **gate/up in IQ2_S** (fmt 12: 82 B/256 → 6,400×82) | MEASURED+DERIVED | `X3-route-report.md:14,17`; `QuantFormat.h:111` |
| 627,200 B | **gate/up in IQ3_XXS** (fmt 9: 98 B/256) | MEASURED+DERIVED | `X3-route-report.md:15,18`; `QuantFormat.h:108` |
| 704,000 B | **gate/up in IQ3_S** (fmt 7: 110 B/256) | MEASURED+DERIVED | `X3-route-report.md:16,19`; `QuantFormat.h:106` |
| 870,400 B | **gate/up in IQ4_XS** (fmt 1: 136 B/256) | MEASURED+DERIVED | `X3-route-report.md:20`; `QuantFormat.h:101` |
| 921,600 B | **down in IQ4_NL** (fmt 2: 18 B/32 → 51,200×18) | MEASURED+DERIVED | `X3-route-report.md:14-16,20`; `QuantFormat.h:102` |
| Class→layer counts | 15×IQ2_S/IQ4_NL, 14×IQ3_XXS/IQ4_NL, 9×IQ3_S/IQ4_NL, 5×IQ2_S/Q2_0, 3×IQ3_XXS/Q2_0, 1×IQ3_S/Q2_0, 1×IQ4_XS/IQ4_NL | MEASURED | `prefill-800-implementation/fable-bundle-4/evidence/X3-route-report.md:14-20` |
| Total expert bytes on SSD | 50,292,326,400 B = 73,728 projections (48×512×3); ~2.07 MB/native expert; repacked slot 2,104,554 B (~2.9% larger) | MEASURED | `69-ten-gb-no-loss/plan.md:53-57`; `implementation_notes.md:309-317`; class-table arithmetic reconciles exactly with all 512 experts |
| `formats` field (6 ints) | [gate_routed, gate_shared, up_routed, up_shared, down_routed, down_shared] format IDs; `dominant_format=12`=IQ2_S | MEASURED | `QwenTarget.cpp:228-229`; `QuantFormat.h:78-96`; `routes.jsonl:2` |
| Dense bytes by group (target; EXPM 9200M ledger, dense independent of arena) | GDN-layer mixer 1,564,291,200 B; full-attn+indexer 479,739,904 B; HC (4/layer) 688,128,000 B; shared expert 145,868,800 B; router 126,320,640 B; PLE weights 66,334,720 B; output head 533,544,960 B (incl `output.weight` Q6_K 526,438,400); target/layer images 3,089,252,352 B; total target+draft dense ≈4.146 GB | MEASURED | `splash-memory-trim-r9/implementation_notes.md:27-58`; `evidence/t1_breakdown.tsv` (per-layer regroup) |
| DFlash drafter arch | 5 layers, hidden 2560, intermediate 7680, head_dim 128, 32 Q/8 KV heads, sliding window 2048, bf16; `block_size` 8, `conv_group_size` 16, `conv_kernel_size` 2, `selector_rank` 256, `selector_top_k` 16, `target_layer_ids` [5,15,25,35,45] | MEASURED | `DFlash2/config.json:1-52` |
| Drafter size | 523,436,032 B = 0.523 GB = draft/model.bin 273,170,432 (incl 2×127,139,840 B BF16 selector codebooks) + draft layers af4g64 250,265,600 | MEASURED | `splash-memory-trim-r9/implementation_notes.md:34,49`; `t1_breakdown.tsv` |
| PLE resident weights | 66,334,720 B = ple_key BF16 52,838,400 + ple_value BF16 13,209,600 + ple_conv1d F16 163,840 + 3 norms 40,960 each | MEASURED | `t1_breakdown.tsv`; `splash-memory-trim-r9/implementation_notes.md:46` |
| PLE row cache | 25,165,776 B, host-only (`counted:false`, not in allocated_bytes) | MEASURED | `implementation_notes.md:15,51`; `t1_breakdown.tsv` |
| PLE streaming | PLE = n-gram hash: `per_layer_token_embd.weight` rows are 32-bit ids (table in its own streamed image `ple.bin`, `streamedRows`); only rows indexed by verify are read; `token_embd` also streamed (322 MiB streamed, 35 MiB resident, `token-embd/prefill` 11,173,888 B resident) | MEASURED | `runtime/model/Qwen4Exp.cpp:63-64,86,167`; `GgufImage.cpp:535-544,642`; `Qwen4Steps.cpp:96,461`; `implementation_notes.md:55` |

Notes / conflicts (keep short):
- Dense t1 ledger is EXPM 9200M (commit aa89a9a) but dense tensors are the same as the shipped 4950M config; only the 48 expert arenas differ (9,375,055,872 B there).
- `69-ten-gb-no-loss/implementation_notes.md:65,301` quotes "target_weights 9.065 / dense 9.825 GB" — a different accounting that includes the expert arena (3.6 GB dense + ~5.5–6.2 GB arena); GUESS on the reconciliation, not a contradiction.
- `formats` values 0/1/2/6/7/9/12/43 map to Q4_K/IQ4_XS/IQ4_NL/Q8_0/IQ3_S/IQ3_XXS/IQ2_S/Q2_0 (`QuantFormat.h:78-120`); `dominant_format` is constant 12 in the whole trace.
- 512 routed experts + 1 shared (index 512); the 8×512 `selected` entries per record = 8 rows × (10 routed + 1 shared).
- 460,800 fits only with Q2_0's 64-element block; the other five sizes fit 256/32-element blocks — verified by exact division, not assumed.
- Per-expert ~2.07 MB (IQ2_S/IQ3_XXS/IQ3_S gate+up + IQ4_NL/Q2_0 down) reconciles 73,728 projections to 50,292,326,400 B.
- `expert_intermediate=640` is the per-expert FFN width; shared expert uses the same 640 (1 slice).
- DFlash "603M-parameter / 81-tensor" in `splash-drafter-postmortem/evidence/postmortem.md:34` is the original .orig checkpoint; shipped size is the 523.4 MB measured above.
- NOT FOUND: a single source giving all six projection sizes with quant names together (reconstructed from X3 class table + QuantFormat.h + frag_table.txt), though the arithmetic is exact.
