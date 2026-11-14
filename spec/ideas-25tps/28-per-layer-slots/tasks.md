# Tasks
- [x] T1 stack-distance per layer + baseline — tools/sim28.rb, evidence/t1-stack-distance.txt; baseline 0.7499 / 1127.4 MB matches spec 17; sabotage (off-by-one) gives 0.7530 and fails the check. Commit: see git log "spec/ideas-25tps/28 T1"
- [x] T2 greedy allocation, split eval — held-out hit 74.64% -> 75.71% (-4.2% MB/cycle), replay cross-check matches; evidence/t2-run.txt
- [x] T3 sabotage — inverted held-out hit 57.37% (< uniform 74.64%) PASS; replay-cap sabotage flips match=false; evidence/t3-run.txt
- [x] T4 tg/s + verdict — est +2.2% tg/s held-out (MB ratio 0.9577), gate +5% FAIL; evidence/results.tsv, t4-run.txt
