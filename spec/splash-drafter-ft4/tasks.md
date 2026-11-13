# tasks (ft4)
- [~] T2 collect: held-out (35 conv, 111 req) + train (60 conv, 100k tok). Running: ft4/collect_ft4.sh (bg job baoh1sqsb). Commit hash: pending.
- [ ] T1 baseline offline tau(R=4) on heldout_dump (bootstrap SE) + online ABAB x3 on heldout10 (60 prompts)
- [ ] T3 zero-training penalty check + new loss (sabotage-test the loss)
- [ ] T4 LoRA r=32 train, held-out tau every 250 steps, stop 2000
- [ ] T5 online eval if keep; evidence/result.md; commit
