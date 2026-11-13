# implementation notes

## 2026-11-14 (offline, heldout dump)
- Tool: `tools/analyze.py` (run with `/usr/bin/python3`; numpy lives in the user site, so do not use `-I`). Output `tools/results.json`. ~1 min.
- Stored draft q is not a function of the dumped raw logits (only ~34% of rows match a nucleus over raw_l at T=0.7/top-p 0.8). Cause: engine score = unary + chain edge (`metal/kernels/decode/sampling.metal:1355-1400`); edge table not dumped. Aligned arm therefore uses log-shift of stored q.
- Identity check: empty-context aligned q equals stored q (max diff 8e-8). Re-truncation with top-p was rejected: it changed the stored support (max diff 0.2).
- Theta sweep is monotone; fixed-shape verify means no compute saving (`metal/abi/ExecutionGeometry.h:5-7`).
- Sabotage check not run: the measured changes are from the presence shift; the identity check covers the no-penalty path only.
