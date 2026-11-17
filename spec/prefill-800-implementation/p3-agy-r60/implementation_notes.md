# P3 implementation notes

## P3.2 finding (pre-size prefill arena): what the stall is, written before any code

Source: branch agent/prefill-800-p3b base deaa890 (worktree ~/.kaplumba/dev/wt-800-p3b). Log lines are from
spec/ideas-25tps/58-prefill-800-exact/evidence/t21b/ident/r1/server.log (excerpt: evidence/p3.2/stall-excerpt-t21b-r1.log).

- The "[lend] pools resized" line is printed by `ExpertStore::resizePools`, runtime/model/ExpertStore.cpp:4626 (log at :4728).
  It is only reached through `ExpertStore::lendSlots` (:4745, called from `Runtime::sizePrefill`,
  runtime/model/Runtime.cpp:652-690) and `ExpertStore::restoreLentSlots` (:4795, called from `Runtime::restoreLentSlots`,
  Runtime.cpp:694).
- Cost mechanism: resizePools allocates a NEW shared Metal buffer for every streaming pool and copies every KEPT slot's
  planes (`copies` / `gpuCopies`, ExpertStore.cpp ~4680-4700). The copy is proportional to the whole arena that is kept,
  not to the bytes removed: 6.95 GB shrink = ~257 ms, 8.77 GB grow = ~283 ms. Any resize costs roughly a full-arena copy,
  so a small lend is as expensive as a large one. Experts in dropped slots are evicted (`dropped=519` and `dropped=1132`
  in the log), so the decode cache loses them.
- Critical path, two places, both inside TTFT:
  1. SHRINK: `Runtime::prefillAsync` (Runtime.cpp:3655 `shrinkExpertArena`, :3671 `sizePrefill`) runs before the first
     prefill pass. This is the 240-285 ms the spec names (log line 84 for a 523-token prompt, before "Done").
  2. RESTORE: `Runtime::decodeAsync` calls `restoreLentSlots()` first (Runtime.cpp:3986). Log line 88 (`arena=8765718528
     dropped=0 ms=283.1`) comes after the 523-token prefill and before "Done ... TTFT 6.1s". The first token is emitted in
     the first decode batch (server/metrics.py:274-276 "generation precedes TTFT"), so this restore is also on the TTFT
     path. The spec and agy plan do not name this second ~283 ms stall. Not yet measured from a timeline; from the
     ordering in the log plus the code only.
- Already overlapped: the PLE streamed-row prefetch (Runtime.cpp:3659-3666, spec 58 T2) starts before the shrink copy, so
  only the remainder is exposed. This is the ~140 ms PLE drain agy mentioned.
- Lines 17 and 21 come before the first "Started" request line (log line 27), so they are not on a user request TTFT.

### Can pre-sizing remove it under the spec's constraints? Arithmetic says no.

Constraints: memory may rise by at most +300 MB for this task (Amendment 2 total +500 MB); no expert eviction that slows
decode (task rule); exact output.
- The shrink exists to create memory for the prefill scratch and the staging. From the log:
  - 523-token prompt: scratch 725.7 MB vs planned 515.5 MB (needs +210 MB); staging 80 -> 320 places costs +660.6 MB.
  - 4788-token prompt: scratch 2008 MB vs planned 515.5 MB (needs +1492 MB).
- Pre-sizing at load or idle must take that memory from somewhere. Either (a) it is new memory: the cap is +300 MB, so it
  covers at most the 523-token case and not paste5k/paste8k, or (b) it is taken from the expert arena: that evicts
  cached experts and is the decode loss the task forbids. Taking it from the arena at load is the same copy moved, not
  removed.
- Even with an unlimited cap, a shrink still costs a full-arena copy, and the restore costs one more. Pre-sizing only
  removes the stall if the scratch is never resized in the request, which needs the whole extra memory up front.
- Moving the RESTORE off TTFT (e.g. after the first token) does not avoid the decode loss: the first decode steps would
  run on a shrunk cache. Moving it to idle is not possible inside one request.

Status: P3.2 as specified (pre-size behind SPLASH_PREFILL_PRESIZE=1, memory <= +300 MB, decode not lower) is infeasible by
arithmetic. No code written. Decision needed from the user: (1) accept a decode cost or a larger memory cap, or (2) drop P3.2.
