# Tasks — spec 83
- [x] T1 build (92 s, 1223->1175 tensors) + offline byte verify OK + sabotage (1 flipped byte -> VERIFY FAILED 1, restored -> OK)
- [x] T2 ABAB live (driver.log): sampled tg A 11.27, 11.35 vs B 11.48, 11.17; greedy A 11.75 vs B 11.93 — no gain beyond spread. Greedy text: B == A run G_A_1 on all 4 turns; A vs A itself differs on turns 3-4 (pre-existing run-to-run nondeterminism), sampled differs run to run. Footprint equal (10.69-10.72 GB).
- [x] T3 DISCARD: no speedup -> fused file deleted, original kept.
