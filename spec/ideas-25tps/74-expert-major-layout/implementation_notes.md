# Implementation notes — spec 74

- 2026-11-21 created by the coordinator from spec 73 PLAN-BEST-EXACT Stage 1.
  - User confirmed: Python tool OK, in-place OK.
  - History: `SPLASH_PACKED_MERGE=1` on the tensor-major file was slower (11.95/11.52 vs control; 69 notes:335-340).
  - The 69 rebuild tool loops tensor, then expert (`69…/bench/rebuild_packed_experts.py:47-52`).
