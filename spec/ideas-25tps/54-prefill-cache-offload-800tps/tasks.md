# Tasks — spec/ideas-25tps/54

- [x] T1 (GPU Blit Cache Resize): Port `MetalBackend::copyBuffers` and `ExpertStore::resizePools` GPU copy from `wt-combo` into `wt-gpufloor`; verify build. Commit: splash `cce0192`.
- [x] T2 (Identity Verification of GPU Blit): Run `ident.py` on the GPU blit build with greedy check (4/4 exact md5 match) and sabotage validation (sabotaged blit copy caused all 4 prompts to diverge).
- [x] T3 (MoE Paired Work-Item Integration): Build and test `moe_expert_gguf_m32l_*` with `SPLASH_PREFILL_MOE_LIST=2` in `wt-gpufloor`. Commit: splash `cce0192`.
- [x] T4 (Identity Verification of Paired MoE): Run `ident.py` across all standard validation prompts to confirm zero quality loss (both `moe_list1` and `moe_list2` verified 4/4 exact match).
- [x] T5 (End-to-End Speed & Memory Sweep): Run 2-round interleaved ABAB benchmark on 4.7k and 7.2k prompt pastes; report TTFT, tokens/sec, and peak resident memory. (Paste5k down to 12.55 s, paste8k 20.41 s, peak footprint flat 15.42 GB).
- [x] T6 (Decode Regression Check): Run multi-turn chat benchmark to verify post-restore decode tokens/sec is preserved. (Follow-up turns 1–3 run identically fast at 6.6–6.7 s / 2.2 s / 1.99 s).
