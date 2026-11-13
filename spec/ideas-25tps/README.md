# ideas-25tps — idea queue toward 25 tg/s sampled (chat today ~17.7)
Each subfolder is a full spec (spec/plan/tasks/notes), ready to hand to one agent. Order = increasing ambition.
| # | idea | lever | est. gain | depends on |
|---|------|-------|-----------|------------|
| 01 | gpu-step-diet | PARTIAL — kernels ~40 ms/token; dense q8_0 at 118 GB/s (43% of peak), q6k 131 GB/s (48%); MoE GB/s unknown (agent/gpu01 00ea228, 4aeb52c). Rewrite of dense q8_0/q6k to ~85% peak ≈ −6 ms/cycle (~4%); MoE kernels ~18 ms/cycle unmeasured | ~+4%+ | Sonnet-sized kernel work |
| 02 | prompt-lookup-codrafter | free 2nd drafter for copy spans | +15% on code/summaries | — |
| 03 | expert-aware-candidates | fewer bytes/token, exact by q | ~+10% | — |
| 05 | shadow-routing-prefetch | kill 73% unrequested stalls | ~+30% | self-draft phase-1 routing number |
| 04 | self-draft-phase2 | tau 2.7→5+, stall collapse | 25+ | self-draft phase-1 KEEP |
| 06 | wrapper-overhead-audit | DONE — dead: wrapper costs 0.4 ms/token (b56259a4) | 0 | — |
| 07 | layer-aware-eviction | smarter cache victims, free knowledge | ~+5% | — |
| 08 | hot-core-layout | contiguous hot parts, fewer small reads | ~+15% | disk microbench gate |
| 09 | margin-aware-overprefetch | fetch a 9th part only when unsure | ~+8% | — |
| 10 | demand-priority-reads | must-have reads jump the queue | ~+4% | latency histogram gate |
| 11 | token-table-prefetch | word→parts table fires all drafted tokens' reads at step start | ~+10% | — |
| 12 | drafter-critical-path | DONE — dead: CPU tail 2.2 ms/cycle (1.5%); drafting runs inside GPU window; gap is GPU-side (agent/tail 5f59ff2, 56ab502) | 0 | — |
| 13 | wavefront-verify | abort guesses 3–4 when guess 2 fails, cancel reads | ~+10–15% (hard) | trace sim gate |
| 14 | idle-turn-prefetch | reload hot parts while the user types | +10% first 200 tokens | — |
| 15 | cpu-experts-on-arrival | idle CPU cores finish straggler parts as reads land | −10–15 ms/step | CPU matvec bench gate |
| 16 | elastic-kv-budget | lend unused conversation memory to the part cache, same footprint | ~+5% early context | ≥300 MB idle gate |
| 17 | cache-policy-simulator | Belady ceiling for the cache; go/kill 07/14/16 | decides 3 ideas | one logging run |
| 18 | ane-drafter | guesser on the Neural Engine, parallel to GPU | ~+6% | latency+agreement gate |
Dead (do not re-propose): deeper lookahead chain, reader count, zstd, KQuant, drafter fine-tune x4, Markov expert
predictor (79% recall only at 128 candidates, spec/splash-expert-cache-99-research), unconditional tree verify,
free-rider branches (+1–5%), page-cache double-copy (engine already uses F_NOCACHE, ExpertStore.cpp:270).
Self-draft phase-1 status: residency ~82% (aggregate); probe needs a Sonnet-sized build (wt-selfdraft ae6bcf6, baad25e).
Flagship measurement: spec/splash-self-draft-resident (phase 1).
