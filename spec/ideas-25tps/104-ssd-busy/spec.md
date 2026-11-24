# spec 104 — how busy is the SSD during chat decode? (agy, measure only)

## Goal
Codex (spec 103 r5) says decode is SSD-bound at ~14-15 tok/s. 20 tok/s is possible only if the SSD reads non-stop
(paper ceiling 18.4-20.7 tok/s at 637 MB/cycle and 4.25-4.78 GB/s). MEASURE on the deployed config how much of each
decode cycle the SSD is actually reading, how fast it reads when it does, and why it sits idle otherwise. This decides
whether 20 tok/s is reachable on this Mac at all.

## Restrictions
- Measure only: no speed levers are implemented here.
- Exact output.
- No footprint increase.
- No new hardware ideas.
- No drafter changes.
- No Python in engine code.
- Engine instrumentation goes behind a SPLASH_* flag, default off; it must not change timing materially when off.
- Model runs ONLY via spec/ideas-25tps/bench_common/gpujob.py, one at a time.
- Short runs only: quick harness, ≤ 3 turns × 400 tokens.
- No git commits; the coordinator commits.

## Requirements
R1 Per decode cycle (≥ 300 cycles, steady state, skip the first 50 tokens of each turn), MEASURE:
   - wall ms;
   - emitted tokens;
   - SSD bytes read (demand vs prefetch);
   - SSD busy time = union of intervals with ≥ 1 SSD read in flight;
   - the busy fraction = busy time / wall;
   - achieved GB/s while busy.
   Reads served from the page cache don't count as SSD; reuse spec 98's split method (wt-98-split, l2_split) and state its error.
R2 Cross-check the total bytes and GB/s against an OS-level counter: `iostat -d -w 1` on the internal disk during the same run.
   Explain any gap above 10%.
R3 Classify every SSD idle gap > 0.5 ms by its cause:
   (a) waiting on GPU compute (the router for the next layer has not produced expert ids yet);
   (b) all needed reads already issued and complete, nothing to read;
   (c) queue/thread latency (ids known but read not yet issued);
   (d) other.
   Give total ms per cycle for each.
R4 DERIVED ceilings, with arithmetic:
   - tok/s if the (c) gaps were removed;
   - tok/s if (a)+(c) were fully overlapped;
   - tok/s if the SSD ran at its measured peak GB/s for the whole cycle;
   - the measured peak sequential and expert-pattern read GB/s on this box (re-use spec 85 numbers if valid).
R5 Verdict, one of:
   - SATURATED: busy fraction ≥ 85%. 20 tok/s is not reachable without cutting bytes.
   - ROOM: busy fraction ≤ 70%. Rank ≤ 3 exact, no-memory-increase levers that close the largest gap class, each with a ≤ 15-min test.
   - In between: say which.
R6 Label every number MEASURED / DERIVED / GUESS. Report: out104/report.md, 5-line summary at the top.

## Acceptance
The coordinator reads report.md. The R1 numbers come from a real run. The R2 cross-check is done. The verdict follows from the numbers.

## Open questions
None.
