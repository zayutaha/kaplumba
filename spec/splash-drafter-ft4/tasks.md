# tasks (ft4)
- [x] T2 collect: held-out 35 conv / 111 req; train 53 conv / 103,722 decode records. Commit 98e96134.
- [~] T1 baseline: offline tau(R=4)=2.676 SE 0.040 DONE (98e96134). Online ABAB x3 baseline NOT run (GPU busy; not needed after KILL).
- [~] T3 loss: surrogate (ft4) and engine-selector surrogate (ft4b) written and tested (acc_loss_test.py). Zero-training penalty check NOT run (dump lacks pre-penalty logits unverified; Q3 stays open).
- [x] T4 LoRA r=32 training, attempt 1 and 2: both early-stopped at 1000, best = step 0 (-0.1%). KILL (kill rule a). Commits 98e96134, 97637cb1.
- [x] T5 verdict: KILL, online eval and greedy identity not run (only run if kept). evidence/result.md.
