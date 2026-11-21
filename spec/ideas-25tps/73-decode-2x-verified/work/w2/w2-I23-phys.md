verdict: KILL

killing fact (if KILL): The claimed multiplication has the WRONG SIGN. Shipped config has SPLASH_VERIFY_ADAPTIVE_SAMPLED=1 but NOT SPLASH_VERIFY_SEQUENTIAL_SAMPLED (~/.kaplumba/bin/splash-chat:37), so rows come from argmax_R E(R)/cost(R) with cost(R)=a+bR (sampling.metal:1595-1601; VerifyBudget.cpp:203). Adding row R+1 requires E(R+1)/E(R) > cost(R+1)/cost(R) = 1 + b/(a+bR); d/da[b/(a+bR)] < 0, so cutting a by 1.5 ms makes the extra-row condition HARDER — chosen rows stay or FALL, τ cannot rise. The sequential path agrees: threshold=(cost(2L)−cost(L))/cost(L)=bL/(a+bL) rises when a falls (VerifyBudget.cpp:142-148), and a higher threshold stops sequentialRows earlier (VerifyBudget.cpp:130-138) → fewer rows. — VerifyBudget.cpp:142-148,203; sampling.metal:1566,1595-1601; splash-chat:37

recomputed gain (physics angle): DERIVED from FACTS.md:12,15,28-29,48,131-133,142; model/frame.py:7,9,15:
  BASE: 168.2 ms/cycle, τ=2.055, 12.19 tok/s; B=472.6×2.055=971 MB/cycle; frame wall = G 32.73 + B(1−f)/R = 32.73 + 971×0.699/4.84 = 173.0 ms → 11.88 model (BASE check, frame.py).
  Additive upper bound, granting the full 1.5 ms/cycle at fixed τ: 168.2→166.7 ms ⇒ 12.19×168.2/166.7 = 12.30 tok/s = +0.11; frame G−1.5 gives 11.88→11.98 (+0.104). Required gain is 24.4−12.19 = 12.21 tok/s, so this is ≤0.9% of the gap.
  τ feedback, quantified: 15 GB ledger gives b≈(237−112)/(8−2.28)=21.7 ms/row, a≈112−2.28×21.7=62.5 ms (FACTS.md:28-29; GUESS at 10.7 GB — per-bucket ledger NOT FOUND, FACTS.md:48). For a∈{62.5,100,120}, b∈{21.7,20,30}, −1.5 ms moves threshold only +0.84…+1.81% (e.g. a=120,b=30: 0.2000→0.2020). Worked argmax with the shipped sampled prior (VerifyBudget.hpp:92; slope 0.7, intercepts 0,−2,−3,−3.5) at q=(0.9,0.7,0.6): E=(1,1.823,1.985,1.995); values E/R stay maximised at 2 rows for a=120→118.5, 100→98.5, 62.5→61.0. Δτ = 0, not a multiplier.
  If a row were added anyway it costs ≈22–30 ms/cycle, ≫1.5 ms saved: live all-rows 237 vs 112 ms, 9.02 vs 14.63 tok/s (FACTS.md:28-29,119) — net wall goes UP.
  In the only stack that approaches 24.4 (h=1, R=6.69, −12.4% ⇒ 23.12 tok/s, FACTS.md:142), io=140 ms > G=32.73 ms, so G never sets wall_cycle (frame.py:15): ∂tok/s/∂G at h=1 is exactly 0 — the 1.5 ms is worth 0 on the GO path.

what would prove it offline (if SURVIVES/UNSURE): — (KILL: sign reversed, and the additive part is <1% of the required gain). If overruled, replay VerifyBudget.cpp:169-204 fit + sampling.metal:1595-1601 argmax on splash-exactness-recheck/evidence/auto/cycles.jsonl twice, second with −1.5 ms/cycle; require Δτ>0 (the sign proof predicts Δτ≤0).

notes:
- Its only input cut is itself parked: monolithic decode graph ≈1.5 ms/cycle (~1%), 5.73 ms withdrawn, reopen only at ≥4 ms/cycle (work/w0/w0-F8b-c.md:21); the "changed condition" here does not reopen it.
- Verify-width sweep already killed "more rows" (FACTS.md:29,119); the claimed changed condition (cost-table intercept moves) actually pushes rows DOWN, so it cannot rehabilitate that kill.
- Exactness is NOT the kill: choosing a prefix is a stopping time of draft-only info (VerifyBudget.hpp:44-46), so this idea is exact but far too small.
- h=1 overlap and host-time cuts are substitutive, not additive: hiding fixed work under reads erases this gain (work/w1/w1-L27-inte.md:9, FACTS.md:133), so it contributes 0 to the R6 stack.
- a,b values are illustrative GUESS; the sign proof needs only b>0 — it is independent of the missing 10.7 GB per-bucket ledger.
