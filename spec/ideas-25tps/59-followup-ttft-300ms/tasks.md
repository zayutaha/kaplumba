# Spec 59 tasks

- [ ] T0 Switch splash-chat to the spec 58 build. Back up `~/.kaplumba/bin/stack/` to
  `~/.kaplumba/bin/stack.bak-20261115/`, copy `wt-58-int/build-t6/{splash,*.metallib,*.config}` in. Test: one short
  chat turn through gpujob (via the T1 harness with the stack binary), output tokens match the build-t6 reference.
- [ ] T1 Harness `bench/ttft.py` (R1). Test: runs warm 40/100/200 and one pause rep on the reference build; prints a
  baseline table; sanity: TTFT of turn 1 matches the server log within 50 ms.
- [ ] T2 `SPLASH_TTFT_TRACE=1` phase breakdown (R2). Test: phases sum to TTFT within 5%; flag off = byte-identical
  output and no log lines. Deliver a breakdown table for warm 40/200 and pause 200. STOP and report.
- [ ] T3+ Fixes, one per task, added by the coordinator after T2.
- [ ] Tfinal Identity x3 + sabotage, ABAB x5, acceptance table; switch splash-chat to the accepted build.
