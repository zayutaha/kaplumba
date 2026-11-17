# Spec 59 plan

## Baseline build
Branch `agent/followup-ttft-59` from `agent/prefill-58-int` (681fb7b), worktree `~/.kaplumba/dev/wt-59-fb`.
Reference binary: `~/.kaplumba/dev/wt-58-int/build-t6/splash` (+ metallibs). Builds in the worktree use
`make -j8 BUILD=build-59 build-59/splash build-59/splash.metallib` via gpujob (see spec 58 implementation_notes.md:559).

## Data flow of a follow-up (to be confirmed by T2)
```
Enter -> HTTP POST (server/) -> chat template -> tokenize -> longest cached prefix / kept lane (KEEP_LANE)
      -> [wait for IDLE_REPLAY / background work?] -> prefill new tokens (48 layers, experts from SSD)
      -> sample first token -> [drafter catch-up?] -> SSE flush -> splash-chat prints
```
Suspects for the ~2 s: blocking on idle replay or lane bookkeeping; expert SSD reads for the union of experts the new
tokens route to (top-10 of 512 per token per layer); drafter (DFlash) prefill before first emit; prefill chunk setup
sized for 2048-row chunks; SSE buffering until a full step completes.

## Touchpoints
- Harness: `spec/ideas-25tps/59-followup-ttft-300ms/bench/ttft.py` (adapt `58-prefill-800-exact/bench/run.py`).
- Trace: engine source under `runtime/` and `server/` in the worktree, behind `SPLASH_TTFT_TRACE=1`.
- Fixes: decided after T2 from the measured breakdown; tasks.md is amended before each fix.

## Risks
- Prefetching experts or doing work earlier can raise memory: every fix is ABAB-checked for footprint.
- Emitting the first token before drafter state is ready must not change later tokens (identity gate covers this).
- Idle pauses in the bench are slow (10 min each): run pause reps last, few of them.

## Requirement -> task
R1 -> T1. R2 -> T2. R3 -> T3+ (added after T2). R4 -> T0, Tfinal.
