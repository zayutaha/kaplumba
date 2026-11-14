# 27 Offline sim: row-aware ideas (verify truncation, speculative admission, draft-guided retention)
## Goal
Measure, offline with the spec-17 simulator and its routes trace, three ideas from the r40/26 sweeps:
A. Verify-row truncation: drop draft rows >= k (k=2..7) from the verify block -> MB/cycle saved vs tokens lost (use acceptance 90/61/35/... per position; for missing positions assume 15/7/3%).
B. Speculative admission isolation: experts touched ONLY by rows >= j (j=2,3,4) are served but not admitted to the LRU (or admitted at LRU tail). Hit rate and MB/cycle vs plain LRU.
C. Draft-guided retention: at eviction, prefer to keep experts that the NEXT cycle's rows will use (oracle upper bound = next-cycle only lookahead, i.e. 1-cycle Belady), plus a realistic proxy with 70% precision noise.
## Restrictions
Offline only. No model load, no build of engine, no benchmark (drafter training running). Ruby (no Python in project tools). Do not modify spec 17 files; copy sim17.rb into tools/.
## Requirements
R1 Each of A/B/C reported as hit%, MB/cycle, and estimated MB per committed token, in evidence/results.tsv, plus baseline LRU reproducing 75.0%.
R2 Sabotage check per AGENTS.md §3 for each new policy path.
R3 Convert to tg/s estimate: cycle = 50 ms SSD * (MB/cycle ratio) + 50 ms other; tg/s = tau/cycle, base 17.7.
## Acceptance
results.tsv + implementation_notes.md with commands, numbers, sabotage outcomes, and a verdict per idea (gate: >= +5% est tg/s).
## Open questions
RESOLVED in T1: row 0 = pending token, rows 1..7 = drafts (see implementation_notes.md). Still open: whether the live kernel loads rows >= verify_rows (trace shows verify_rows=[3] in 467/468 cycles).
