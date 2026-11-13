# splash-overlap-audit report (research only, no runs, no edits to wt-stack)

Engine read: ~/.kaplumba/dev/wt-stack, branch agent/stack (HEAD 61474c7). Evidence: spec/splash-ssd-stall-rootcause/evidence/*, spec/splash-lookahead-partial/implementation_notes.md, spec/splash-deep-lookahead-default/implementation_notes.md, spec/splash-25tps-research-r2/report.md.

## 0. Baseline numbers (from counters, not per-read timestamps)

    cycle 123 ms = [ GPU + CPU work 57 ms ][ wait for demand experts 66 ms ]
    tok/s chat sampled 17.7 (raw 14.2 greedy-stack run), tau 2.68, 48 layers/cycle
    demand loads 88,906; correct-but-late 23,630 (27%); demand bytes 109 MB/token; spec bytes 149 MB/token, 54% unused
    effective SSD 3.66 GB/s; measured ceiling 4.4-4.6 GB/s (ssdbench, current experts.bin)

Source: spec/splash-ssd-stall-rootcause/evidence/report.md:14-18, c1-stack-summary.txt.

## 1. Timeline of one layer (inferred from the counters above, not a trace)

    today (per layer, ~2.4 ms average):
    issue ~5.6 demand reads (0.7 MB each)   [ GPU: resident tiles of layer L ]
                                             ...wait ~1.4 ms for slowest read...   [ compute missing tiles ][ next layer ]

    goal:
    [ layer L compute ][ layer L+1 reads already done ][ layer L+1 compute ] ...  (no 1.4 ms gap)

No per-read trace exists. Trace flag not built (ssd-stall notes, "T2 not started"). To produce one: see section 5.

## Q1. Is the GPU idle during the SSD wait?

Answer: partly, and not measured directly.
- The 57 ms + 66 ms split is additive in the counters, so the 66 ms wait is not hidden under the 57 ms of GPU/CPU work in aggregate.
- Overlap does exist inside a layer: ResidentSplitOverlap (runtime/ops/MoE.hpp:112, 147-150) reads missing experts "while the GPU computes the resident expert tiles". Once the resident tiles finish, the GPU waits for the slowest missing read, so during that tail the GPU is idle or near-idle. Inferred, not timed.
- The one-layer lookahead chain puts extra GPU work on the critical path: about +25 ms/cycle GPU before reuse, reduced by SPLASH_LOOKAHEAD_REUSE_DOWN (spec/splash-lookahead-partial/implementation_notes.md:12, 14). So the idle GPU time is partly spent on chain work, which is why the two costs do not hide each other.
- UNKNOWN: GPU busy % during the 66 ms wait. Requires the timing run in section 5.

## Q2. At each stall, were the missing reads already in flight, or not yet issued?

Answer: both, roughly 1 : 3 by count. This is not split by time.
- 27% of demand loads (23,630 / 88,906) were predicted correctly but arrived late (spec/splash-ssd-stall-rootcause/evidence/report.md:28). These were issued, but not finished when needed (latency or queue bound).
- 73% of demand loads were not predicted, so they were not issued before the layer needed them (scheduling bound).
- The reader queue is shared by demand and speculative tasks: demand queue 0.84 ms vs speculative queue 1.45 ms (report.md:29). Head-of-line blocking is NOT proven (separate counters only).
- Reader count changes service time (0.67/1.09/1.54 ms at 4/8/16 readers) but not wait per layer (1.39/1.39/1.43 ms). Aggregate rate sets the wait, not per-read latency (report.md:34-36). So the in-flight reads are limited by bandwidth share, not by reader count.
- UNKNOWN: how many of the 27% were in flight at the stall moment vs issued too late. Needs per-read issue/complete timestamps.

## Q3. What structurally blocks issuing reads for layers L+1..L+k while L computes?

Concrete blockers in wt-stack:
1. Prediction needs GPU work. Depth-1 prediction needs layer L's provisional output pushed through layer L+1's front half on the GPU (runtime/model/ExpertLookahead.hpp:3-8; Qwen4ExpTarget.cpp:406). Depth d needs d chained passes, each adding GPU time on the critical path (ExpertLookahead.hpp:23-27). Depth >1 is measured slower (dead item).
2. Issue point is not ready. The chain output is not ready at the early-issue point, so the host must poll (spec/splash-lookahead-partial/implementation_notes.md:14: WAIT_US=1 "nowait" 13.79 vs 14.91 with wait). Default wait is 4000 us (spec/splash-deep-lookahead-default/implementation_notes.md:10). This is a per-layer serialization point.
3. Slot rings are fixed. Depth d prediction for block b lives in slot b % (MAX_DEPTH+1) (runtime/model/ExpertStore.cpp:1014). Deeper prediction needs more live slots, which costs memory (not allowed: memory must not rise).
4. In-flight caps. SPLASH_LOOKAHEAD_DEEP_INFLIGHT=16 caps depth>1 reads; PREFETCH_LIMIT=6 is not binding (about 3 experts named per step, spec/splash-lookahead-partial notes:14). So the caps are not the binding limit today; the binding limits are 1 and 2.
5. Shared reader queue with speculative reads (report.md:29). Unproven, see Q2.

## 4. Free-rider design (extra verify candidates that cost no extra reads)

Where candidates come from: the draft selector keeps SPLASH_DRAFT_CANDIDATES=16 per proposal position (runtime/metal/abi/ExecutionGeometry.h:46), with SPLASH_DRAFT_PROPOSAL_TOKENS=7 (ExecutionGeometry.h:6). Verify lanes are built from these in Qwen4ExpTarget.cpp:316-318.

Where routing is known per layer: the verify pass's router runs inside each layer (MoE addRoutes, MoE.hpp ~ line 437-450). For layer L+1 the provisional routes are known one layer ahead (chain). Exact routes for a candidate are known only after that layer's router, which is too late to issue reads for that layer.

Residency check: ExpertStore slot table marks resident slots (MoE.hpp:122, bit 31 = resident) and in-flight claims are tracked per SlotRef (ExpertStore.cpp, RoutedJob, "claimed" flag). A candidate is admissible if every (layer, expert) it routes to is resident or claimed. Cost: one host read of the slot table per candidate per layer, or a GPU-side flag. The check happens before the verify graph is built, so it needs candidate routes before verify, which means the chain's provisional routes. Risk: admission is decided on provisional routes, so an admitted candidate can still need a read if provisional and exact routes disagree (precision of the chain is measured in spec/splash-lookahead-partial logs).

Expected tau gain (pos acceptance 90/61/35%, baseline tau 1+0.90+0.90*0.61+0.90*0.61*0.35 = 2.64 vs measured 2.68):
- Extra candidate only helps when the first candidate at a position misses: P(miss at pos 1) = 0.10.
- Gain per position ~ P(miss) * q2 * f * ~1.6 tokens, where q2 = acceptance of the second candidate given a miss, f = fraction admitted by the residency check.
- Central (q2 0.3, f 0.6): +0.03 tau (+1%). Optimistic (q2 0.5, f 0.8): +0.06 tau (+2.4%). Best case over 2 positions: about +5%.

Cycle cost: extra verify rows add GPU work only (wait unchanged, since admitted candidates read nothing). Assume +1 to +3 ms of the 57 ms GPU part.

Estimate:
- central: tau 2.71, cycle 125 ms: 2.71/0.125 = 21.7 raw vs baseline 21.8 raw. Net ~0%.
- best: tau 2.81, cycle 124 ms: 22.7 raw (+4%), ~18.4 measured (baseline 17.7).
- Measured = raw x 0.81 (spec/splash-25tps-research-r2/report.md:6-8 factor).

Verdict: free-rider alone does not move tg/s meaningfully (best case about +4%). It cannot reach 25 tg/s. It only matters if the wait term drops, which is the open question (Q2 in-flight vs not-issued).

Risks: (a) admission on provisional routes, (b) more verify rows raise GPU work on the critical path, (c) the 0.81 raw-to-measured factor is not explained, (d) memory: candidate slots must not add scratch.

## 5. Recommended single measurement (NOT RUN)

Goal: split the 66 ms wait into "read was in flight" vs "read not issued" per demand load, and record GPU idle time during the wait. This decides whether full overlap is reachable (if most stalls are not-issued, deeper scheduling could help; if in flight but slow, the lever is bandwidth/bytes).

Needs a small code change in a separate worktree (not done here): per demand load, record issued-before-layer-start flag, and time from issue to complete. Then one run:

    cd ~/.kaplumba/dev/wt-stack   # or a new worktree with its own CARGO/make build dir
    python -I spec/splash-ssd-stall-rootcause/bench/ssd_run.py c 1 ~/.kaplumba/scratch/overlap-audit-out

Uses the existing harness (spec/splash-ssd-stall-rootcause/bench/ssd_run.py, arm c, 1 rep). Model-loading run: must go through the engine lock, one process only (AGENTS.md section 10).

Decision rule: if not-issued share of the 66 ms is above 50%, scheduling (earlier issue, not deeper chain) is the lever. If in-flight share dominates, bytes per token (free-rider cuts none) or bandwidth is the lever.

## Open questions (not resolved here)
- GPU busy % during the wait: unmeasured.
- In-flight vs not-issued at the stall moment: unmeasured.
- The 0.81 raw-to-measured factor: unexplained.
- Head-of-line blocking from speculative reads: unproven.
