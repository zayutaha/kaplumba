# tasks
- [x] T1 backup original drafter (sha256 match, d6723f2a...3186f) at ~/.kaplumba/models/incoai/Qwen3.8-Flash-Next-DFlash2.orig — commit: see git log
- [x] T2 data split + loader check (tiny overfit sanity: 60 steps lr 1e-4 on one sample, loss 0.301 -> 0.089; split.json 10% val requests) — commit: see git log
- [ ] T3 full training run (background) with checkpoints/early stop
- [ ] T4 offline eval
- [ ] T5 online ABAB eval on held-out
- [ ] T6 result.md, commit
