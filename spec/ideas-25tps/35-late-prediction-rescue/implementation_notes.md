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

## T2 lead-time histogram (offline; trace = splash-ssd-fill-gaps/evidence/t2-base/trace.csv.gz, 513,081 rows, 66.6 s decode window)
Script: ~/.kaplumba/scratch/r35/lead.py (copy evidence/lead.py.txt), run `python3 -I lead.py trace-t2-base.csv 66.6`. Output: evidence/lead-t2-base.out.
Counts in window: B,S 24,012 (spec batches), B,D 29,022 = W,D 29,022 (demand stages), R,S 188,775, R,D 128,842. Cycles = 605 (= B,D count per block 0).
Window check: same 66.6 s and cycle count as summary.txt/gap_report.txt. Ring drops: none expected (about 2.8k records per 500 ms drain vs 262,144 slots); not verified against a drop counter.

Definitions (block-level; the trace has no expert id):
- lead = D_stage(b).t0 - S_batch(b).submit, the time a speculative batch has before stage(b) starts and could consume it.
- late read = R,S.t1 > D_stage(b).t0. Attribution: each R,S read goes to the latest B,S of the same block with submit <= read start.

A. Lead (B,S submit -> demand stage of the same block), n=24,012:
   p10 0.59 ms, p50 1.24 ms, p90 3.95 ms, mean 1.93 ms.
   0-1 ms 43.9% of batches (31.6% of bytes); 1-2 ms 27.1% (26.3%); 2-4 ms 19.1% (25.2%); 4-8 ms 6.7% (12.4%); 8-16 ms 3.1% (4.5%); >=16 ms 0.0%.
B. Spec reads finishing after their consume time: 62,152 of 188,769 reads (32.9%), 34.5% of spec bytes.
   Overrun of late reads: p50 0.26 ms, p90 0.53 ms.
   Spec read queue (submit->start) p50 0.55 ms, p90 3.51 ms; service p50 0.63 ms, p90 1.22 ms.
C. Demand batch (last-finishing read): queue p50 0.13 ms, service p50 1.08 ms, makespan p50 1.28 ms. Queue share of last-read latency 37.9%.
   W,D finish wait mean 0.69 ms, p50 0.04, p90 1.92 ms. Per cycle 33.1 ms (matches gap_report 33.1).
D. B,D(b) -> B,S(b+1) gap, which contains the untraced deferred wait: p50 0.459 ms, p90 0.619 ms, mean 0.522 ms.
E. W,D(b).end -> B,D(b+1).start (GPU compute of layer b plus host): p50 0.743 ms, mean 1.113 ms.
F. Per-batch last-read overrun past the consume time: 18,423 of 24,012 batches (76.7%) have one; sum = 14.7 ms/cycle.
   This is an UPPER BOUND on host stall from late speculative reads: the host only waits for pieces of routed experts,
   and the useful share of spec bytes is 68% (summary.txt: 88.0 GB used of 128.9 GB spec).
   Planning residual (D gap minus that stage's overrun): p50 0.094 ms, mean 0.199 ms. So most of D is stall, little is planning.
G. Spec batch makespan (last read end - submit): p50 1.37 ms, p90 3.92 ms. Last spec read: queue p50 0.71 ms, service p50 0.63 ms
   (queue = 65.6% of its latency). Last read finishes after the consume time in 76.7% of batches (on time 23.3%), overrun p50 0.41 ms, p90 0.60 ms.

Reading: the late speculative reads are not late because they were submitted late. They are submitted about 0.1 ms after the
host can act on the prediction (residual), and their lead (p50 1.24 ms) is shorter than their own makespan (p50 1.37 ms), mostly
because they queue (66% of the last read's latency is queue). The device is already at its ceiling (ssd-fill-gaps: 4.26 GB/s in waits).

Correct-but-late count in this run (summary.txt): 37,624 of 86,985 demand loads = 43.3%. The "27% / 23,630 of 88,906" figure in spec.md is the older
rootcause run (splash-ssd-stall-rootcause implementation_notes.md:12).

## T3 lever, ms/cycle estimate, verdict
Numbers (all from T2 unless marked): 39.7 spec batches/cycle (24,012 / 605); 76.7% of batches have a late last read; useful spec share 68% (summary.txt).
Lever (a), submit earlier. The host learns the prediction at load(b) entry (3025). Submit happens ~0.09 ms after demand submit (T2 residual p50).
  The host work between load(b) entry and B,D(b) is NOT traced, so the earliest-possible gain is unknown.
  Ceiling (EST, arithmetic): gain = sum over batches of min(delta, overrun). With delta = 0.1 ms: ~3.0 ms/cycle (all overrun routed)
  or ~2.1 ms/cycle with the 68% useful weighting. Break-even for the 5 ms/cycle bar: delta >= 0.16 ms (upper) or >= 0.24 ms (weighted).
  Whether route(b) host time reaches 0.24 ms is UNMEASURED. Current evidence: below the bar.
Lever (b), prioritize speculative reads. Last spec read latency is 66% queue. Demand already has priority (SsdReaders.cpp:203, 603-615).
  Ordering among speculative reads needs expert ids, which the trace lacks, so it cannot be scored.
  Upper bound on the stall it could remove: 14.7 ms/cycle (~10 ms/cycle weighted, EST). Prior A/B in splash-ssd-fill-gaps:
  AHEAD_READERS=8 gave -4.6% (killed), so extra speculative concurrency is not free. Not scored: no go.
Lever (c), nothing. Device is at its ceiling inside waits (ssd-fill-gaps: 4.26 GB/s), and late reads are queue-bound. Consistent with the data.

Missing trace fields (needed to close (a) and (b); stop here per spec):
  1. A 'P' event at load() entry (ExpertStore.cpp:3025) and after the predictionScores read, to get prediction-available time.
  2. Per-read expert id and a "consumed by a route" flag (readPiece 1709, stage() 1795-1960), to score ordering (b) and per-expert lateness.
  3. A traced W event for the deferred in-flight wait (ExpertStore.cpp:1916). It is untraced today, so the stall is only bounded by D (T2).

VERDICT: KILL for this spec as scoped (no lever shows >= 5 ms/cycle on current evidence).
  (a) EST <= ~3 ms/cycle unless route(b) host time >= 0.24 ms (unmeasured). (b) unscored. (c) no lever.
  Re-open only after the three trace fields above exist; then rerun lead.py (per-expert version) on a new traced run.
  No model runs, no builds, no engine edits (per spec and user extras). The agy claim (submit late at ~1903) is wrong: early-ahead already ships.
