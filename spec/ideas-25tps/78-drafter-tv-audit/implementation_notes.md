# Implementation notes — spec 78
- 2026-11-22 created from spec 77 report stage 1; user goal α≥0.95.
- Coordinator re-ran `bench/audit.py`; it reproduces α1 today 0.7132, support ceiling 0.9599, and the shuffle sabotage 0.005.
- Key numbers: support ceilings (q = p on today's 16 candidates) are 0.960 / 0.913 / 0.934 / 0.938 for positions 1-4.
  Calibration gains +0.002, i.e. none. The gap is content, and only training closes it.
- Coordinator note: the support ceiling is for TODAY's candidate list. A better drafter picks better candidates.
  The post-filter p has ≤20 tokens (top-k 20, top-p 0.8), so with p's own top-16 the support cap is ~1.0. The 16
  limit is therefore not a hard wall.
