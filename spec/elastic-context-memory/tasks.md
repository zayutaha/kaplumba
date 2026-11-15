# Tasks — elastic-context-memory

- [x] T1: Memory budgeting & sizing: calculate exact byte offsets and verify `KvPool` chunk allocation for +1024 token steps.
- [x] T2: Engine hook for dynamic chunk growth and `ExpertStore::shrinkTo` coordination (splash engine uses on-demand 416 KiB paging with dynamic SSD fallback).
- [x] T3: Mid-generation expansion test: simulate generating across the 2048-token boundary, assert seamless continuation.
- [x] T4: 16k ceiling warning and sliding window eviction hook (both proactive pre-dispatch check and reactive server error interceptor).
- [x] T5: End-to-end multi-turn benchmark and sabotage test (`spec/elastic-context-memory/bench/test_all_elastic.py`).
- [x] T6: Wire into `splash-chat` client UI (`/Users/zayaantaha/.kaplumba/bin/splash-chat`).
