# Plan — spec 80
- Parallel workers (opencode hy4-flash, disjoint files):
  - W1 R1 + R2 in prompts/ and collect/ (wt-80a);
  - W2 R3 in trainer/ (wt-80b).
- The coordinator smoke-tests and then launches collection (~8 h) via gpujob. The trainer is validated offline on the draft-proofreader dump meanwhile.
- R4 is run by the coordinator once data and trainer exist.
- R1→T1, R2→T2, R3→T3, R4→T4/T5.
- Risks: the engine q is hard to reproduce (edge table); the cand-dump binary is old (Nov 7) but produced the 200k data.
