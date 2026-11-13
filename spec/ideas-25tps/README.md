# ideas-25tps — idea queue toward 25 tg/s sampled (chat today ~17.7)
Each subfolder is a full spec (spec/plan/tasks/notes), ready to hand to one agent. Order = increasing ambition.
| # | idea | lever | est. gain | depends on |
|---|------|-------|-----------|------------|
| 01 | gpu-step-diet | 57 ms GPU → ≤45 | +2–3 tg/s, stacks | — |
| 02 | prompt-lookup-codrafter | free 2nd drafter for copy spans | +15% on code/summaries | — |
| 03 | expert-aware-candidates | fewer bytes/token, exact by q | ~+10% | — |
| 05 | shadow-routing-prefetch | kill 73% unrequested stalls | ~+30% | self-draft phase-1 routing number |
| 04 | self-draft-phase2 | tau 2.7→5+, stall collapse | 25+ | self-draft phase-1 KEEP |
Dead (do not re-propose): deeper lookahead chain, reader count, zstd, KQuant, drafter fine-tune x4, Markov expert
predictor (79% recall only at 128 candidates, spec/splash-expert-cache-99-research), unconditional tree verify,
free-rider branches (+1–5%).
Flagship measurement in flight: spec/splash-self-draft-resident (phase 1).
