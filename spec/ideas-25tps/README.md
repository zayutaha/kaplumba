# ideas-25tps — idea queue toward 25 tg/s sampled (chat today ~17.7)
Each subfolder is a full spec (spec/plan/tasks/notes), ready to hand to one agent. Order = increasing ambition.
| # | idea | lever | est. gain | depends on |
|---|------|-------|-----------|------------|
| 01 | gpu-step-diet | PARTIAL — kernels ~40 ms/token; dense q8_0 at 118 GB/s (43% of peak), q6k 131 GB/s (48%); MoE GB/s unknown (agent/gpu01 00ea228, 4aeb52c). Rewrite of dense q8_0/q6k to ~85% peak ≈ −6 ms/cycle (~4%); MoE kernels ~18 ms/cycle unmeasured | ~+4%+ | Sonnet-sized kernel work |
| 02 | prompt-lookup-codrafter | KILLED — on chat dumps a copied token is right ~45% vs drafter 90%; best switch policy +0.03% tau (23: 7bbe9b81). Code/summary untested | 0 | — |
| 03 | expert-aware-candidates | fewer bytes/token, exact by q | ~+10% | — |
| 05 | shadow-routing-prefetch | KILLED — routing agreement 79–88% (<85% gate early layers); token-table prefetch (11) already showed predicted prefetch gives no tg/s | 0 | — |
| 04 | self-draft-phase2 | KILLED — resident-only pass: 12–21% of routes missing per block, median MoE output error 9–17% per block over 48 blocks, 0/180 tokens fully resident (agent/selfdraft 2de97fa) | 0 | — |
| 06 | wrapper-overhead-audit | DONE — dead: wrapper costs 0.4 ms/token (b56259a4) | 0 | — |
| 07 | layer-aware-eviction | KILLED — no gain vs LRU in sim (17) | 0 | — |
| 08 | hot-core-layout | contiguous hot parts, fewer small reads | ~+15% | disk microbench gate |
| 09 | margin-aware-overprefetch | KILLED — misses do correlate with small margins (61% wrong at margin<0.01 vs 11% at ≥0.3), but extra prefetch cost +20% bytes and no tg/s (A 13.5–19.8, B 14.0–19.1; confounded by limit 8 vs 10) (agent/m09 f72eaa8) | 0 | — |
| 10 | demand-priority-reads | must-have reads jump the queue | ~+4% | latency histogram gate |
| 11 | token-table-prefetch | KILLED — precision 70–90% all layers, but ABAB off 17.1–17.6/18.8–19.9 vs on 16.1–17.3/18.6–20.9: no gain (agent/tok11 1e4cf47) | 0 | — |
| 12 | drafter-critical-path | DONE — dead: CPU tail 2.2 ms/cycle (1.5%); drafting runs inside GPU window; gap is GPU-side (agent/tail 5f59ff2, 56ab502) | 0 | — |
| 13 | wavefront-verify | KILLED — trace sim: 0.4–1.9 ms/cycle (≤2%), ceiling ~6%; reads are shared per layer so a rejected guess can't cancel them (968fd0e9) | 0 | — |
| 14 | idle-turn-prefetch | KILLED — hot pins lose 7.5 pt in sim (17) | 0 | — |
| 15 | cpu-experts-on-arrival | idle CPU cores finish straggler parts as reads land | −10–15 ms/step | CPU matvec bench gate |
| 16 | elastic-kv-budget | KILLED — +300 MB slots → +0.9 pt only (17) | 0 | — |
| 17 | cache-policy-simulator | DONE — LRU 75%, Belady 87.6% (+12.6 pt ceiling); LFU/hot-pin/layer-aware no better than LRU (9857317c) | decided | — |
| 19 | dense-kernel-bandwidth | KILLED — isolated q80 kernel already 182–240 GB/s; 118 GB/s was profiler+contention artifact. Real cost: ~168 small q80 dispatches/cycle → dispatch fusion is the lever (agent/k19 e63444e, cea71b02) | 0 | — |
| 21 | drafter-sampler-alignment | KILLED — engine already applies temp/top-k/top-p to q; presence-on-draft exists (SPLASH_DRAFT_MATCH_PENALTIES) and measured negative online; aligned-q offline +0.6% tau; dynamic block/bonus-seed ≤+0.1% (4c54bb5a) | 0 | — |
| 20 | missing-33ms | DONE — per-cycle (100 ms): kernels 38.3, SSD read wait 50.0, signal idle 3.5, encode 1.3, other host 7.5. No hidden bucket; launch plumbing ≈5 ms (5%). No CPU copy (staging→arena is a GPU kernel) (agent/gap20 7ae1bf3) | ~5% max | — |
| 22 | cache-size-curve | DONE — +2.3 GB → 81% hit (~+14%), +4.7 → 86% (~+28%), +7 → 90% (~+41%); projections (7fc6953e) | n/a | — |
| 23 | prompt-lookup-offline | DONE — kills 02 (7bbe9b81) | n/a | — |
| 18 | ane-drafter | guesser on the Neural Engine, parallel to GPU | ~+6% | latency+agreement gate |
Dead (do not re-propose): deeper lookahead chain, reader count, zstd, KQuant, drafter fine-tune x4, Markov expert
predictor (79% recall only at 128 candidates, spec/splash-expert-cache-99-research), unconditional tree verify,
free-rider branches (+1–5%), page-cache double-copy (engine already uses F_NOCACHE, ExpertStore.cpp:270).
Self-draft phase-1 status: residency ~82% (aggregate); probe needs a Sonnet-sized build (wt-selfdraft ae6bcf6, baad25e).
Flagship measurement: spec/splash-self-draft-resident (phase 1).

## Sweep r40/26 (2026-11-14), offline sim results (spec 27)
- Verify truncation: production already caps sampled verify at 4 rows (SPLASH_VERIFY_ADAPTIVE_SAMPLED=1, kSampledMaxRows=4); trace S3 shows 0% further gain. DEAD (already in).
- Speculative admission isolation: -3 to -13.5% (later-row experts get reused). DEAD.
- Draft-guided retention: oracle ceiling +3.5%. DEAD.
- Long-context/attention overlap (26 h3): <=1.2%. DEAD. Provisional lookahead (26 h2): = current 1-layer lookahead. DEAD.
- Live: 10 demand-priority reads (needs model), 28 per-layer slots (sim running), cache-aware candidate rescoring (needs model, exactness requires accept test on rescored q), 15, 08.
- 28 per-layer slots: held-out +2.2% est (gate 5% FAIL); small, free, exact; keep as stackable minor (83cd8de2).
