# Tasks — engine-per-layer-slots

- [x] T1: Implement `expertSlotsByLayer()` and block isolation slot table routing in `ExpertStore.cpp`. (commit `f9a6381` in `wt-stack`)
- [x] T2: Compile `build/splash` and verify unit/argument checks (sabotage checks with 2 slots, out-of-range slots, and budget overflow all passed with diagnosable errors).
- [x] T3: Verify exactness (greedy output matches baseline byte-for-byte: `Bit-identical match: True` on 400 tokens).
- [ ] T4: Benchmark interleaved ABAB x3 (uniform 93 vs per-layer slots), report tg/s and MB/token.
- [ ] T5: Deploy updated binary to `~/.kaplumba/bin/stack/splash` and wire into `splash-chat`.
