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

## P3.2 feasibility check (2026-11-17)

Step 0 baseline: `make -j8 BUILD=build-p3b build-p3b/splash build-p3b/splash.metallib` completed through gpujob on the unchanged `deaa890` tree. Diagnostic evidence is `spec/ideas-25tps/58-prefill-800-exact/evidence/p3.2/diagnostic/DIAG_1/server.log` and `result.json` (cold paste5k, 4,699 input tokens; then cached follow-up turns). For paste5k, prefill started at 37268045.755 ms, shrink ended at 37268045.767 ms, and prefill finished at 37280099.797 ms. Runtime marked the first token at 37280099.842 ms. Restore began at 37280100.073 ms and ended at 37280408.445 ms (308.372 ms); the first decode batch began at 37280408.451 ms. The harness measured 12.07 s TTFT. Thus restore is before the first decode batch and inside the externally measured TTFT, although the internal first-token selection marker precedes restore by 0.231 ms. The first decode batch follows restore by 0.006 ms. The cached follow-up (input 549, cached 510; 39 new tokens) had no lend/restore copy and measured 2.18 s TTFT.

Step 1 feasibility: confirmed the arena is plane-major. For each pool, its three projections each have three contiguous plane regions, with each plane laid out as all slots at `slot * planeBytes`. Shrinking slot count from S to K leaves nine disjoint tail ranges (`[region + K*planeBytes, region + S*planeBytes)`) per pool, not one contiguous range. `PrefillArena` in `runtime/model/RuntimeArenas.hpp` currently allocates one contiguous base buffer and creates tensor views from that base; a scratch tensor cannot span those separate holes through its current interface. Supporting the holes requires changing `PrefillArena` to bind scratch across multiple `(buffer, offset)` ranges, or changing the expert kernel ABI/layout to slot-major. Both require files outside this task's allowed set. Therefore implementation is BLOCKED at step 1; no in-place lending, sabotage, or performance tests were run. Diagnostic code in `Runtime.cpp` is gated by `SPLASH_EXPERT_GROW_LOG`.

## P3.1 T21b + T21b2 CPU column split (2026-11-17, coordinator-verified)

Source: worktree ~/.kaplumba/dev/wt-800-p3a, branch agent/prefill-800-p3a, commit 5d37493. Build dir build-p3a.
Integration: the T21b chain is 7 commits, not 3: cherry-picked e129f40 4921e61 f8d0291 fb5cdf6 8c24c10 089295b 8619e52
(now aa6495c ee5b66e f159ff2 9c7cb60 c507039 8369300 466276f on the branch), then the T21b2 WIP patch
(/private/tmp/.../scratchpad/t21b2.patch, git apply --3way). Flag SPLASH_PREFILL_CPU_SPLIT stays default off.
Evidence: spec/ideas-25tps/58-prefill-800-exact/evidence/p3.1/ (summary.txt, identity/, sabotage/, abab/, footprint*/).
gpujob logs: ~/.kaplumba/gpujobs/logs/1794922074927-2898-p3a.log (ABAB), 1794921930304-1917-p3a.log (sabotage),
1794922085878-2991-p3a.log (followup), 1794921444933-92030-p3a.log (identity x3 split ON).

Identity (6 prompts x 3 split-ON runs): equal to the reference (build-800, deaa890) in every run. PASS.
Sabotage (split ON, one element late): QKV, GATE, ATTNQ, OUTPUT each change mid and paste5k md5. PASS. OUTPUT is one kind
that hits both ssm_out and attn_output together; the two hooks are not separately sabotaged.
ABAB x5 TTFT (s), paired medians, computed by the coordinator from the RUN lines of the ABAB log:
  paste5k OFF-ON per rep 0.52 0.59 0.49 0.62 0.72, median 0.59 s, ON faster 5/5 (gate >= 4/5: PASS)
  paste8k OFF-ON per rep 0.43 0.39 -0.08 0.45 0.60, median 0.43 s, ON faster 4/5 (gate >= 4/5: PASS)
  paste5k REF-ON median 0.53 s; paste8k REF-ON median 0.31 s (ON vs deaa890 build-800)
  OFF-REF (flag off, same tree vs deaa890): paste5k median +0.10 s, paste8k +0.08 s. The per-rep spread (-0.10..+0.16)
  is wider than the median, so this is NOT established. It must be re-measured before default-on, because the flag-off
  path is the default and "no overhead margin" applies.
Footprint: /usr/bin/time -l did NOT yield a report (the launcher kills the wrapped process at teardown; Codex tried 4 ways).
  Substitute: the live `footprint -p` sampler during the ABAB runs (run.py fp_peak_GB, decimal GB):
  ON max 15.159 / median 15.101; OFF max 15.190 / median 15.161; REF max 15.187 / median 15.146.
  ON is not higher than OFF or REF. The delta is therefore measured with a different method than the spec requires: open item.
Followup (turns 1-3): text md5 identical across REF and ON; TTFT ON within noise of REF/OFF.
Tests: T19b (44 formats, 0 mismatch), T19c (random + real tensors, 0 mismatch), T21a bitwise and sabotage PASS. T21a's
historical wait-overhead criterion FAILED (1.99/2.24 ms median vs < 0.5 ms; that criterion was already failing in spec 58).
Verdict (coordinator): ACCEPT as default-off code. Default-on NOT approved. Open before default-on: (a) footprint with
/usr/bin/time -l or an equivalent phys_footprint measurement; (b) re-measure OFF vs deaa890 (+0.08..0.10 s median) with more reps.
Note: the commit was made under the coordinator's attribution; the committed P3.2 section of this file is excluded.

## P3.2 implementation plan (before code)

- `runtime/model/ExpertStore.hpp/.cpp`: add an explicitly selected in-place lend/restore path. Keep each streaming arena allocation and its plane-major layout; return its nine tail `(MetalBuffer, offset, bytes)` ranges, move tail-resident experts into currently free head slots by copying only their three projection planes (drop only when no free head slot exists), mark tail slots unavailable, then make them empty on restore without resizing/copying arenas. Leave the existing lend/restore path intact for short prompts and flag-off.
- `runtime/model/RuntimeArenas.hpp`: add a `PrefillArena` binding mode that accepts those ranges, allocates each existing `PrefillTensor` as a contiguous view within one range (including chunk views), and reports a clear capacity error if any tensor cannot fit. Preserve the current owned-buffer constructor and layout.
- `runtime/model/Runtime.cpp`: for a first prefill command only, compute new rows as input tokens minus cached tokens; select in-place only for `SPLASH_LEND_INPLACE=1` and more than 1000 new rows. In that mode bind the `PrefillArena` over the lent tail ranges and skip arena shrink/restore copies; all other commands use the existing flow. Emit the requested once-per-command path log, and retain the step-0 timestamps behind `SPLASH_EXPERT_GROW_LOG`.
- Verify all current scratch consumers continue to receive one ordinary `MetalBuffer` per tensor; no kernel ABI or layout changes. Build and run the requested identity, sabotage, timing, decode, and footprint checks through `gpujob`; append evidence and the final measured implementation record to the main-repo notes.

## P3.2 IMPLEMENTATION (2026-11-17) — BLOCKED

Plan recorded before edits: add an in-place expert-tail lend/restore API in `ExpertStore`, bind each `PrefillTensor` into a single plane-tail range in `PrefillArena`, and select that path only for `SPLASH_LEND_INPLACE=1` with more than 1000 new tokens in `Runtime`. A trial implementation also added recycler relocation and range plumbing, but it was removed after the real-shape feasibility check failed. No engine source changes remain; the step-0 diagnostic timestamp code from the branch is retained.

Blocker, reproduced during paste5k engine bootstrap: each `PrefillTensor` is consumed through one contiguous `MetalBuffer`, and separate plane-tail holes cannot be combined into one tensor view. `PrefillTensor` maximum size was 199,229,440 bytes; the largest possible single plane tail while retaining each pool's minimum slot floor was 84,377,600 bytes. The path therefore cannot bind the arena. The observed error was: `in-place expert tails cannot provide a contiguous prefill tensor range: need 199229440 bytes, largest possible plane tail 84377600 bytes at the pool's minimum slot floor`. An earlier binding probe also failed on tensor 4 (`Captured`, 52,428,800 bytes); with a 2x lend, the largest actual range was 29,491,200 bytes. Combining holes would require changing the per-tensor buffer contract or kernel consumers, outside the binding design. Dropping below the existing floor would discard additional decode cache, so the required decode-throughput condition would no longer be established.

The required build passed through `gpujob` (jobs `1794933862532-44681-p3b`, `1794933944360-49311-p3b`, `1794934231650-52272-p3b`, `1794934458199-55257-p3b`, `1794934692623-57610-p3b`). The real-shape harness probes ran through `gpujob` and failed during engine bootstrap before any prompt TTFT was produced; see `spec/ideas-25tps/58-prefill-800-exact/evidence/p3.2/implementation/`. No identity, sabotage, short-prompt, ABAB, decode-throughput, or footprint runs were performed because the in-place path cannot construct its scratch arena. The prior step-0 paste5k timeline remains the baseline: prefill start 37268045.755 ms; shrink end 37268045.767 ms; prefill end 37280099.797 ms; first token 37280099.842 ms; restore 37280100.073–37280408.445 ms (308.372 ms); first decode batch 37280408.451 ms; harness TTFT 12.07 s. There is no flag-on TTFT timeline because the flagged engine failed at bootstrap.

Verdict: BLOCKED. No sabotage message or performance claim is applicable. Tracked source diff after removing the trial code: 0 files / 0 insertions / 0 deletions (the branch's pre-existing timestamp diagnostics remain). The untracked `CX-P32*`, `cx-p32*`, and `WORKER-RULES.md` files in the worktree were left untouched.

## P3.2 v3 (2026-11-17)

### Step 1 — copy cost measurement, before functional changes

Measured on the cold paste5k run and its cached follow-up with `SPLASH_EXPERT_GROW_LOG=1`, using build-p3b. Evidence: `spec/ideas-25tps/58-prefill-800-exact/evidence/p3.2/v3/step1b/A_1/server.log` and `result.json`; paste5k input 4,699 tokens, TTFT 12.04 s. The resize phase emitted 48 pool allocations and 48 blits for each direction. Across pools, the 7.06 GB shrink allocation calls took 148.813 ms total, blit encoding 2.004 ms, and GPU wait/completion 102.376 ms; `resizePools` reported 255.6 ms. The 8.77 GB grow allocation calls took 170.968 ms total, blit encoding 0.790 ms, GPU wait/completion 101.940 ms; `resizePools` reported 280.8 ms. No CPU `parallelCopy` path ran. The measured split therefore attributes about 149/171 ms to allocation calls and about 102 ms to completed GPU copies, with negligible encode time. The completion interval is the GPU blit wait, which also performs the destination writes/first touch; there is no separate zero-fill phase in this path. `allocateBuffer` timing includes whatever work the Metal allocator performs. This is a one-run measurement, not a performance acceptance result. The follow-up requests had 39 new prompt tokens and did not meet the >1000-new-token gate.

The restore cannot be moved off the TTFT path by simply making the current call asynchronous: `resizePools` allocates the replacement buffers, copies into them, and then immediately rewrites the store's arena and slot bindings; `MetalBackend::copyBuffers` is synchronous and exposes no completion ticket. A safe async version needs a pending arena transaction that keeps the old arena authoritative until a blit completion is observed, then swaps bindings only at a decode-step boundary. No such transaction or slot-read fence exists in this API. The measured allocation share also triggers step 3: preallocating the grow arena during prefill would overlap the roughly 1.35 GB paste5k scratch allocation, so it must be measured against the +300 MB cap before any acceptance claim. These implementation and memory questions were not resolved in this change.

No functional engine change was made. Exactness x3, sabotage, six-prompt identity x3, ABAB x5, decode throughput, footprint comparison, and flag-on timestamp checks were not run. Therefore there is no sabotage failure message and no flag-on TTFT or paired performance result; the baseline paste5k TTFT was 12.04 s. The short cached follow-up measured TTFT 2.23 s, but was below the new-token gate. Verdict: BLOCKED, with no acceptance claim. The instrumentation build passed through gpujob. Diagnostic source diff at this stopping point: two files, `runtime/model/ExpertStore.cpp` and `runtime/metal/MetalBackend.mm`; no in-place lend, slot layout, ABI, RuntimeArenas, or CPU split changes. Evidence is under `spec/ideas-25tps/58-prefill-800-exact/evidence/p3.2/v3/step1b/`.
