# Tasks — engine-per-layer-slots

- [ ] T1: Implement `expertSlotsByLayer()` and block isolation slot table routing in `ExpertStore.cpp`.
- [ ] T2: Compile `build/splash` and verify unit/argument checks (sabotage check with invalid counts).
- [ ] T3: Verify exactness (greedy output matches baseline byte-for-byte).
- [ ] T4: Benchmark interleaved ABAB x3 (uniform 93 vs per-layer slots), report tg/s and MB/token.
- [ ] T5: Deploy updated binary to `~/.kaplumba/bin/stack/splash` and wire into `splash-chat`.
