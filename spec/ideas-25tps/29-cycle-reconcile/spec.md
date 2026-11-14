# 29 Reconcile the cycle: where does decode wall time actually go?
## Goal
Numbers disagree: spec 20 per-cycle median 100 ms and tau ~2.5 imply ~25 tg/s, but chat measures 17.7 (today's box ~14.9). opencode redteam read logs as ~147 ms/cycle with 40-47 ms unexplained. Produce ONE consistent accounting for a production-config sampled run: total decode wall time = sum over cycles of (each named phase) + time between cycles, and tokens = sum of committed tokens per cycle.
## Restrictions
Measurement only: no behaviour change, no production binary/script edits, flags default off. One model process at a time (engine lock, exit 75 = wait with one blocking command). No memory/quant change.
## Requirements
R1 Run production config (splash-chat env/args) sampled, >=1024 generated tokens, 2 runs.
R2 Per cycle log: wall start/end (monotonic), committed tokens, verify rows, drafter time, target verify time, SSD wait, GPU busy, host gaps, bytes read. Use existing trace flags (spec 20 / gap20 BLK/CMD stamps, agent/gap20) where they exist; add only minimal env-gated stamps otherwise.
R3 Reconcile: (a) tokens/decode-wall-time equals measured tg/s within 2%; (b) mean cycle ms x cycles + inter-cycle ms = decode wall within 2%; (c) report mean AND median cycle ms, mean tau, and the distribution (p10/p50/p90). Explain any median-vs-mean or prompt difference vs spec 20's 100 ms.
R4 Name every phase >=2 ms/cycle, including drafter, sampling/accept, server/tokenizer, anything outside the engine cycle.
## Acceptance
evidence/reconcile.md with the table where the columns sum to wall time and tokens, plus the raw per-cycle TSV.
## Open questions
none
