# Tasks
- [x] T1 screen arms: 9 arms, one run each (`evidence/sweep.md` T1). fixed2/fixed3 not reachable through the server (choices auto/all). Committed with T2-T4 in one commit (one harness session).
- [x] T2 ABAB x3 best non-prod (fixed_high) vs production: median prod 14.19, fixed_high 14.42 (+1.6%, within spread). `evidence/sweep.md` T2.
- [x] T3 explain auto choice: `evidence/sweep.md` T3 (Runtime.cpp:2634-2670, sampling.metal:1532-1610, VerifyBudget.cpp kSeed/kSampledPrior).
- [x] T4 sweep.md + recommendation: keep production `--verify-rows auto`; no settings change.
