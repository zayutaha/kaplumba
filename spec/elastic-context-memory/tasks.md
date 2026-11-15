# Tasks — elastic-context-memory

- [ ] T1: Memory budgeting & sizing: calculate exact byte offsets and verify `KvPool` chunk allocation for +1024 token steps.
- [ ] T2: Engine hook for dynamic chunk growth and `ExpertStore::shrinkTo` coordination.
- [ ] T3: Mid-generation expansion test: simulate generating across the 2048-token boundary, assert seamless continuation.
- [ ] T4: 16k ceiling warning and sliding window eviction hook.
- [ ] T5: End-to-end multi-turn benchmark (2k -> 8k -> 16k) measuring speed and physical footprint.
- [ ] T6: Wire into `splash-chat` client UI.
