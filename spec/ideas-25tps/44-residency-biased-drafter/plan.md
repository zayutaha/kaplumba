# Plan
- Read draft_select_dflash (sampling.metal:1463-1640) and the host code that dispatches it; find where candidate token
  ids are known before the softmax.
- Residency source: ExpertStore/SlotRecycler expose residency for the scheduler; snapshot once per cycle into a 3 KiB
  shared MTLBuffer (counts as ≤64 KiB allowance).
- Predicted experts per candidate: TokenExpertTable::predict(layer, token) (TokenExpertTable.hpp:73). Precompute on
  host for the 16×P candidates after top16 selection, or move a compact table to GPU (110 KB → over allowance: host).
  Note ordering: candidates are produced on GPU; if host precompute needs a sync that costs >1 ms/cycle, measure and
  consider computing r(c) on GPU from a small resident-bitmap + table slice.
- Bias: scores[i] += β·r(c_i)·T (so q̃ ∝ q·exp(β r)). Renormalize in the existing path.
- Harness: spec 43 bench/mt.py; unique port 18997; own worktree ~/.kaplumba/dev/wt-qtilde, own build dir.
- Mapping: R0→T0, R1→T1, R2→T2-T3, R3→T4, R4→T5.
- Risk: footprint guard "sample stale" bug (spec 43 fixing); if it trips, rerun, do not disable the guard.
