Results of your two tests:
1. Block-verify replay (your estimator, paired draws, sabotage gives exactly 0):
   - K=2..4 on joined cycles: +0.04..+0.06%.
   - Independent-position chains: +0.12..+0.55%.
   Killed. The engine q is top-k/top-p filtered and sharp, so ratios rarely exceed 1.
2. Idle-warm opportunity. 3-turn chat, 400 tokens per turn, per-segment tok/s:
   - turn 1: 0-50 tok 11.3; 50-100 14.2; then 14.0-14.9.
   - turn 2: 0-50 11.0; then 13.1-15.0.
   - turn 3: 0-50 13.2; then 14.2-16.3.
   Even a perfect warm of the first 50 tokens is <= ~4% of a 400-token reply. Below the bar.

So the steady state itself (~14.5) is the problem: ~148 ms SSD wait per 190 ms cycle.
One last round, <=400 words. Is there any exact, no-extra-RAM idea left that changes the steady-state SSD bytes per token by >=15%? Or should we conclude the box is SSD-bound at ~14-15 tok/s and say so?
If you have one, give the arithmetic and a <=15 min kill test. Otherwise give the hard bound: tok/s at 0 SSD wait, and tok/s if SSD bandwidth is fully saturated with no idle gaps.
