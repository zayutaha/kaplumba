# Plan
- R0 needs per-token hit counters by decode index within a request: check ExpertStoreStats counters and the
  lookahead/log lines; add a cheap per-request histogram behind SPLASH_TURN_STATS=1 if missing (no hot-path cost when off).
- Victim choice lives in SlotRecycler (LRFU, lastLoad_ batch protection at SlotRecycler.cpp:133/153/181, Belady hook
  setNextUse/farthestUse). Variant (a) = tag each slot with last decode-use cycle; in prefill, prefer victims with
  no decode use in the last N cycles; fall back to normal LRFU.
- Variant (b) uses the existing SsdReaders queue at low priority; cancel on new request.
- Worktree ~/.kaplumba/dev/wt-carry, own build dir, port 18999. One model process at a time (engine lock; exit 75 =
  busy, retry later). Harness must detect server death (poll pid) and never hang.
- Mapping R0→T0-T1, R1→T2-T3, R2→T4, R3→T5.
