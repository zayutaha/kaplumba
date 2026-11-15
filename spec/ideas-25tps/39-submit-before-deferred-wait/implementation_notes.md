# implementation notes — 39
## 2026-11-15 implementer
- Worktree ~/.kaplumba/dev/wt-earlysub, branch agent/earlysub from agent/stack f9a6381. agent/stack lacks the SSD trace, so cherry-picked 7255791 afccb88 6c43173 (trace) first (now e1eac50 46c5ab2 e0457c3), then R1 = 42c5158. Build: `make -j8`.
- R1 design (runtime/model/ExpertStore.cpp, stage()): flag SPLASH_EARLY_SPEC_SUBMIT=1. The early.want block became lambda submitEarly(detach). Flag on and deferred waits exist: it runs right after the demand batch starts, BEFORE the deferred in-flight wait loop. The old read-ahead is detached into a local `Ahead old` (batch, reads, counted, deep) so the deferred loop (now via `src`, countAheadIn) keeps its pieces; old is retired (retireBatch) after the loop. Old depth>=2 flags are cleared at detach (deepInFlight decremented early, like retireAhead before the plan).
- Needed for safety: read tasks in startAheadLocked previously indexed member `ahead.reads` at task start; now capture a shared copy (`owned`), so moving `ahead` aside cannot redirect an admitted-not-started task. Applies with flag off too (tiny copy per batch).
- Staging safety: old unfinished groups (routed or not) are marked taken[] in stage() before the demand submit, so the new batch never writes their places.
- Harness: bench/ = spec 34 abab.py + spec 36 ssd_run/ident retargeted to wt-earlysub, PORT 18983. GOTCHA: spec 38 harness uses 18971 (my first ident attempt used it, saw their server, got connection reset; killed my own pids by number). macOS sed needs `-i ''`.
## Coordinator review checklist (code-checked against 42c5158, not yet stress-tested)
1. Closures: startAheadLocked tasks capture `owned` shared copy of Reads; no member ahead.reads indexing remains. OK.
2. taken[]: stage()'s first loop sets taken for every group not ended (routed-deferred and unrouted in-flight); ended ones are finished reads. Marking happens before the demand submit, so before submitEarly. OK by reading.
3. deepInFlight: detach clears old.deep flags and decrements once each; countAheadIn on old then sees flag 0, no second decrement. OK.
4. Retry `again`: loop uses src->reads.pieces, countAheadIn(*src), and ssdReadSucceeded(*batch,..) where batch is the old batch object (shared_ptr moved, same object). OK.
5. retireBatch(old) runs after the deferred loop and calls readers->stop(old.batch), which waits for in-flight pieces. OK.
Coverage caveat: taken[] sabotage not run; identity (greedy 2x256) + ABAB are the only runtime checks. Port 18983 (not 18971).
- 19:07 first ABAB base run died: 'fatal: model process footprint guard tripped: sample stale' at start (server started 18:52, EOF 19:07, load ~4, agy sims at nice 19); abab.py hung with no server 52 min (killed pid 26534). Evidence abab-failed-guard*. Restarted. Guard not disabled.

## Verdict 2026-11-15 (coordinator)
ABAB 3x3: base median 15.23 (15.19-15.55), early median 15.15 (14.87-15.41) = -0.5%, ranges overlap. Memory flat (steady 14.476 GB both). KILL; not deployed. Branch agent/earlysub 42c5158 kept for reference.
