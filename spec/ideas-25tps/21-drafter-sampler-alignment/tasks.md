# tasks
- [x] T1 confirm dumps contain what is needed (ft4 heldout_dump: top-32 target p per decode record; draft_reference: 16 candidates, raw unary logits, stored q) and load the evaluator. Edge table not dumped (limit). Done in tools/analyze.py.
- [x] T2 experiment (a) aligned q: acceptance/tau with bootstrap SE. Result: tau(R=4) 2.4697 -> 2.4841, paired +0.0143 ± 0.0011.
- [x] T3 experiment (b) theta sweep. Monotone decline; no gain at any theta.
- [x] T4 experiment (c) bonus-seed estimate. Upper bound +0.0026 tau.
- [x] T5 report.md with recommendation (KILL) and engine facts; commit.
