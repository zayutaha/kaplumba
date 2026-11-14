# 30 Verify-rows sweep: is the adaptive budget starving tau?
## Goal
Spec 29 measured production: tau 1.88, only 2.16 verify rows/cycle (1.16 drafts), 123 ms cycle, 15.2 tg/s. Online acceptance 90/61/35% means 3 drafts would give tau ~2.6. Find the verify-row setting that maximises sampled tg/s. Settings only, no code.
## Restrictions
Env/arg changes only; exact speculative sampling unchanged; no memory change; do not change production scripts (report a recommendation). One model process at a time.
## Requirements
R1 Arms: production (auto, SAMPLED_MAX_ROWS default 4); auto with SPLASH_VERIFY_SAMPLED_MAX_ROWS=3,5,6,8; --verify-rows all; fixed2; fixed3 (check main.mm:158 / NativeArguments.cpp for meanings). Record also SPLASH_VERIFY_PRIOR variants (fixed_high) on auto.
R2 Per arm: tg/s (client), tau, verify rows/cycle, cycle ms, demand MB/cycle (use spec 29 harness/stamps, agent/rc29).
R3 Same prompt, >=1024 sampled tokens, production sampling. Screen each arm once, then ABAB x3 best vs production.
R4 Explain why auto picks ~2.16 rows (VerifyBudget cost model inputs).
## Acceptance
evidence/sweep.md table + ABAB medians/spread; recommendation.
## Open questions
none
