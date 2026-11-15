# implementation notes — 35

## T1 code read (wt-stack commit 7255791, runtime/model/ExpertStore.cpp; copy at ~/.kaplumba/scratch/r35/ExpertStore_7255791.cpp)
- agy's claim "ahead reads submitted late, ExpertStore.cpp ~1903" is NOT the current shape. Early-ahead exists:
  - `load()` (3025) sets `early.want/rows/nextBlock` at 3170 when SPLASH_EXPERT_EARLY_AHEAD=1, decode, predicted, last round.
  - `stage(b)` (1783): demand batch for b is submitted (B,D, line 1907), THEN the next block's speculative batch is planned
    and started (`early.want` block, 1929-1954, B,S via startAheadLocked line 2710), THEN demand `finish` (1959, W,D).
  - So the prediction for b+1 is submitted in the same host call as stage(b)'s demand submit, ~0.1 ms later (see T2 residual).
- The yield spin agy cites is at 1831 (non-deferred path) and 1916 (deferred path). Base config has
  SPLASH_EXPERT_DEFER_AHEAD_WAIT=1 (stack_ab BASE_ENV, per splash-ssd-fill-gaps notes), so the active wait is 1916:
  it sits BETWEEN B,D(b) submit and B,S(b+1) submit and is NOT traced (no W event on that path).
- `correct_but_late`: ExpertStore.cpp:1396-1397 `++use.correctButLatePredictions` when `sourceAvailability(index, expert).predicted && !ready`.
- Prediction availability: the early-router scores for b+1 are read on the host in `load(b)` (3025, `predictionScores` read at ~3040).
  The host time between `load(b)` entry and B,D(b) submit (route(b) work) is NOT traced. There is no timestamp for prediction availability.
- Trace fields present (SsdTrace.hpp header): kind,cls,block,bytes,t0,t1. Absent: expert id per read, per-read "consumed by a route"
  flag, prediction-available time, load() entry time, traced deferred (in-flight) waits.
- Verdict of T1 read: fields needed for an (a) decision (prediction-available time) and a (b) decision (per-read expert id + consumed) are missing.
  Lead-time and queue/service questions ARE answerable at batch level (T2).
