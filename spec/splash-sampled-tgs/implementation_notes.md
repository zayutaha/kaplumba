# Implementation notes — splash-sampled-tgs

## Harness (2026-11-06)

- `bench/probe3.py` is `~/.kaplumba/scratch/bogus0/probe2.py` plus a sampled request. Extra JSON keys:
  `_SAMPLING` = nothink|think|greedy, `_SEED` (default 42), `_BIN` (default `~/.kaplumba/bin/splash-engine`,
  a clean build of wt-packed 943a1eb; `splash.metallib` must sit next to the binary).
- Run: `~/.kaplumba/scratch/bogus0/samp_run.sh <tag> '<extra json pairs>' 1024`.
- User report: chat CLI, nothink preset, 199-token paragraph → 7.7 tok/s; greedy prose bench → ~15 tok/s.

## Gotcha: `~/.kaplumba/bin` needs `host-step.metallib` (2026-11-06)

The snapshot engine at `~/.kaplumba/bin/splash-engine` loads `splash.metallib` **and** `host-step.metallib`
from its own directory. The first CLI setup copied only `splash.metallib`. The engine then logs
"Metal host steps run without keeping the GPU awake (unable to read metallib …host-step.metallib…)" and runs
without the awake GPU spin. **The user's 7.7 tok/s chat measurement ran in that degraded state.** It was
fixed at 04:12 by copying `~/.kaplumba/dev/wt-chat/build/host-step.metallib`. The first sampled baseline
(sN_1) was aborted for the same reason.

## Sampled verify path (code read, Haiku)

The full report is at `~/.kaplumba/scratch/research/sampled-verify.md`. Key point: a sampled batch disables
adaptive verify rows, so all 8 rows are verified. fixedN still caps them. The draft's q ignores top_k, top_p,
min_p and penalties.

## T1.3a — sampled verify rows A/B (2026-11-06, 04:13–04:40)

Engine: `~/.kaplumba/bin/splash-engine` (wt-chat 943a1eb, with all three engine files present). 16 GB config,
LRFU, packed experts. Nothink preset, seed 42, PROSE prompt, 1,024 tokens, interleaved A 3 2 A 3 2.

| arm | tg/s | MB/tok | drafted | accepted | tok/cycle | hit | hash |
|---|---|---|---|---|---|---|---|
| auto (sampled → all 8 rows) | 8.91, 8.52 | 480, 482 | 3095 | 581 | 2.3 | .798 | 20acacdb7097 ×2 |
| fixed3 | 12.48, 13.01 | 299, 297 | 1052 | 497 | 1.9 | .807 | c555ae6358e9 ×2 |
| fixed2 | **13.44, 13.36** | 281, 281 | 613 | 410 | 1.7 | .797 | 1e2e744df6f4 ×2 |

- Seeded sampled output is deterministic per config: identical hashes across interleaved repeats.
- Verifying all 8 rows costs +70% expert bytes per token for +0.4–0.6 tok/cycle. That is a net loss on an
  SSD-bound box. fixed2 wins: +53% over auto.
- Exactness: verifying a prefix of the draft block is standard speculative sampling, so the output
  distribution is unchanged.
- `splash-chat` was switched to `--verify-rows fixed2`.

## T1.4b — draft q matches sampler (fb369fe, SPLASH_DRAFT_MATCH_SAMPLER=1) A/B (2026-11-06)

Binary `~/.kaplumba/bin/cand/` (fb369fe = f68d28a growth retry + draft filter). Nothink preset, seed 42, 1,024 tokens, ×2 interleaved.

| arm | tg/s | tok/cycle | drafted/accepted | MB/tok | hash |
|---|---|---|---|---|---|
| fixed2, flag off | 13.54, 13.37 | 1.7 | 613/410 | 281 | 1e2e744df6f4 (= old binary s2 → flag-off identical) |
| fixed2 + match | 13.44, 13.76 | 1.7 | 619/404 | 278 | 96b1babdabe7 ×2 |
| fixed3 + match | **13.62, 13.72** | 2.1 | 974/536 | 289 | de4aa4b81b87 ×2 |
| fixed1 (target only) | 11.10 | 1.0 | 0 | 296 | 5d38d53b78af |

Matching lifts fixed3 acceptance (497/1052 → 536/974; 1.9 → 2.1 tok/cycle). At fixed2 it makes no difference.

## Sampled cycle breakdown (Haiku; evidence/sampled-cycle-breakdown.md)

fixed2: 125 ms/cycle, GPU compute ~6.8 ms, host-wait window ~79 ms, ~39 ms unattributed (spin past host-step
windows, ~0.8 ms × 48 steps). SSD 3.76 GB/s (82% of 4.6). Per cycle: demand 198 MB, ahead 272 MB, of which 146 MB
unused (31% of all bytes). 28% of misses are correct-but-late predictions. Perfect-overlap ceiling 16.4 tok/s at 281 MB/tok.

## T1.4c — adaptive verify rows for sampled batches (42aefd4) and growth retry live (2026-11-06)

Binary `~/.kaplumba/bin/cand2/` (42aefd4). All arms use SPLASH_DRAFT_MATCH_SAMPLER=1. Nothink, seed 42, 1,024 tokens.

| arm | tg/s | tok/cycle | drafted/accepted | MB/tok | hash |
|---|---|---|---|---|---|
| fixed3 | 13.12, 13.77 | 2.1 | 974/536 | 287–289 | de4aa4b81b87 ×2 |
| auto + SPLASH_VERIFY_ADAPTIVE_SAMPLED=1 | **14.24, 14.90** | 2.0–2.1 | 614/452, 635/463 | 262, 251 | differs per run (timing-fitted rows) |
| fixed3 + grow 10.6e9 | engine failure | | | | |
| adaptive + grow 10.6e9 | engine failure | | | | |

- The adaptive row count depends on measured cycle cost, so seeded hashes vary between runs. Each row choice
  verifies a prefix of the draft block, so the output distribution is unchanged.
- Growth retry (f68d28a) works: refused at prompt completion, admitted at decode step 16. Then the reallocation
  of the new arena (after release) and the fallback restore were both refused with HostPressure, and the engine
  stopped with "unable to restore the expert arena: host memory reserve protected". **Fatal bug.** Fix is in
  progress (Sonnet): the reallocation and restore are admitted as in-service memory after the net-growth policy check.
- `splash-chat` now uses `~/.kaplumba/bin/best/` (42aefd4), MATCH_SAMPLER=1, ADAPTIVE_SAMPLED=1, `--verify-rows auto`.

## Adaptive replicates + prefetch-limit sweep (cand2 42aefd4, match + adaptive)

| arm | tg/s | MB/tok | hit |
|---|---|---|---|
| prefetch limit 10 (default) | 14.77, 14.65 (plus earlier 14.24, 14.90 → 4-run median 14.71, range 14.24–14.90) | 249, 250 | .81 |
| limit 6 | 14.57, 14.37 | 251, 262 | .80 |
| limit 3 | 14.58, 14.78 | 240, 232 | .81 |

Lowering the prefetch limit saves bytes but loses timeliness, for a net change within noise. Keep 10.

## T1.5 — decode arena growth live, with crash fix 52ef145 (cand3)

Match + adaptive. Growth: SPLASH_EXPERT_DECODE_BYTES=10600000000, SPLASH_HOST_SPARE_RESERVE_BYTES=256M.

| arm | tg/s | hit | MB/tok | arena / slots | peak / decode current |
|---|---|---|---|---|---|
| control | 15.20, 14.93 | .813, .815 | 246, 248 | 9.375e9 / 4,464 | 16.996e9 / 15.0e9 |
| grow | 15.59, 14.64 | .828, .803 | 228, 252 | 10,281,467,904 / 4,896 (102/block) | 16,995,942,400 / 15,914,188,800 |

- Growth is refused at prompt completion, retried and admitted at decode step 16, and reallocated with in-service
  admission. No crash. Peak is unchanged.
- Net effect is noise-level, because the rebuild discards every resident expert (cold refill at step 16).
  Next: non-destructive growth (Sonnet).
- Adaptive control median over 6 runs (cand2 + cand3): 14.24, 14.65, 14.77, 14.90, 14.93, 15.20 → **14.84**.

## MoEShift comparison (evidence/moeshift-vs-splash.md)

On the same box, MoEShift reports Flash Next IQ3_XXS at 10.44 tok/s: no speculation, 3.3 GB expert cache, q8 KV.
Splash sampled is at ~14.8. None of its remaining ideas is large.

## R6 — multi-turn baseline (mt_base1, cand3 52ef145, match + adaptive, 6 turns × ≤400 tokens)

| turn | input | cached | TTFT s | prefill GB | prefill hit | out | tg/s |
|---|---|---|---|---|---|---|---|
| 1 | 25 | 0 | 2.9 | 6.3 | .58 | 400 | 11.26 |
| 2 | 453 | 0 | 31.3 | 71.6 | .71 | 400 | 12.98 |
| 3 | 876 | 416 | 31.7 | 74.3 | .71 | 400 | 14.03 |
| 4 | 1,300 | 864 | 31.3 | 71.6 | .71 | 67 | 12.38 |
| 5 | 1,396 | 1,280 | 10.0 | 24.3 | .64 | 199 | 13.49 |
| 6 | 1,620 | 1,376 | 18.9 | 45.1 | .67 | 147 | 12.48 |

The token-weighted tg/s is 12.72. Each follow-up re-prefills the previous assistant reply, because the cached count
stops at the previous prompt boundary. Prefill costs ~200 MB of expert reads per token. (The first turns.json had
an input/cached parse bug for comma numbers; the table uses the server log.)

## Prefill path (evidence/prefill-ttft.md)

- Prefill runs 7-row commands: `prefillGroupRows = (minSlots − 32)/8` with 93 slots → 7 (`Runtime.cpp:3716`).
  Every command is a 48-layer serial SSD round trip, so the SSD is busy ~55% of prefill time (≈4.4 GB/s
  while reading, 2.44 GB/s on average).
- Prefix reuse is token-exact over 32-token blocks, and "cached" = deepest matched block with a GDN state. The
  server re-tokenizes the rendered history. The template `content|trim`s assistant turns. The generated-history
  state is disposable.
- The SSD floor for follow-up TTFT is ~0.35 s for 5 new rows and ~1.25 s for 20 (cache hit ~60%). <500 ms
  needs exact-end resume plus typed-ahead prefill.
- Fix 1 (in progress, Sonnet, worktree `~/.kaplumba/dev/wt-turns`, branch `agent/multiturn-reuse`): splice
  remembered token IDs so reuse continues through the previous reply.

## SSD reader depth sweep (cand3, match + adaptive): inconclusive, contaminated

| readers/ahead | run 1 | run 2 |
|---|---|---|
| 8/4 | 14.44 | 12.41 (swap +276 MB) |
| 12/6 | 13.71 | 11.39 |
| 16/8 | 12.60 (swap +561 MB) | 13.29 |

These runs overlapped Sonnet `make` builds and Metal kernel tests in wt-packed (CPU and memory load), and the
spread (11.4–14.4) is far larger than the clean adaptive spread (14.24–15.20). The prefill research also
found reader count null for TTFT (z_driver.log: 10.6/10.8/10.6 s at 16/12/8). Keep 8/4. **Rule from here:**
deciding A/Bs run only while no build or test is running.

## Memory breakdown (evidence/memory-trim.md, za_1 status)

Decode resident 15.00e9 B: experts 9.375e9 (4,464 slots), non-expert target ~4.18e9, draft 0.52e9, decode arena
0.29e9 (8 rows × 4 lanes), one lane state 0.28e9, GDN state 0.12e9, expert staging 0.22e9, KV 0.11e9 (8K), PLE 25 MB.
Prefill peak 16.99e9 = decode resident + **shared prefill arena 1,988,165,632 B, sized for 2,048 rows while
streamed-expert prefill commands are capped at 6 rows**: prefillGroupRows = floor((93−32)/10).
- Trim 1 (Sonnet, in progress): size the prefill arena to the slot-limited rows, freeing ~1.9 GB of peak.
  Use it for a lower footprint and/or a permanently larger expert arena (112 slots/pool → 8 rows/command)
  without grow/shrink.
- Smaller trims: prefill group chunks 4→1 (~0.3 GB at peak); disk tier off (113 MB real); decode arena lanes 4→1 (~0.2 GB).

## T1.5b — non-destructive growth (9ae1b22, cand4), match + adaptive, interleaved ×2

| arm | tg/s | hit | MB/tok |
|---|---|---|---|
| control | 14.99, 14.28 | .811, .811 | 248, 255 |
| grow 10.6e9 (resident-keeping) | **15.43, 14.93** | .825, .820 | 236, 243 |

Growth wins both pairs (+3–4.5%), with peak unchanged and decode current 15.9e9. `splash-chat` was switched to
9ae1b22 with growth enabled.

## R9 — memory direction (user, 2026-11-06)

The user rejected the decode growth trade (+0.9 GB decode for +4%). `splash-chat` is back to no growth (9ae1b22 binary,
growth env off). Active work:
- Prefill arena right-sizing (−~1.9 GB peak) in wt-packed.
- Draft presence-penalty matching (zero memory, acceptance↑) in wt-draftpen.
- Multi-turn reuse (TTFT) in wt-turns.

## Prefill arena sized to slot-limited rows (09fad4a, cand5): exact, peak −1.47 GB

| binary | greedy 1,024 hash | sampled fixed3+match hash | peak bytes | decode current |
|---|---|---|---|---|
| cand4 (9ae1b22) | c49a9d692434 | — | 16,989,650,944 | 15,001,485,312 |
| cand5 (09fad4a) | c49a9d692434 | de4aa4b81b87 (= earlier cand/cand2) | **15,517,007,872** | 15,001,485,312 |

The arena holds 128 rows per chunk instead of 2,048. The draft context buffers stay at 2,048. Output is
bit-identical. The tok/s in these runs (6.4–14.2) was contaminated by concurrent agent builds, so this is not a
speed result. `splash-chat` now uses 09fad4a.

## Multi-turn reuse status

- 0a4c32e (wt-turns): the server splices the exact processed token IDs into the next prompt. Offline it
  reproduces the log exactly.
- An engine end-of-reply state can't be captured during decode: a composite state needs the 2,048-row draft
  context window, which only prefill builds (QwenState.cpp:628-649).
- Chosen design: idle-time hidden replay with progressive publication, cancelled when a request arrives
  (SPLASH_IDLE_REPLAY, Sonnet in progress).

## Draft presence-penalty match (c9bff04, merged e550af7, cand6): negative, keep off

Fixed3 + match sampler, 1,024 tokens, ×2 interleaved (Haiku-run).

| arm | tg/s | drafted/accepted | acc ratio | tok/cycle | MB/tok | peak / current |
|---|---|---|---|---|---|---|
| penalties off | 13.76, 13.78 | 974/536 | .550 | 2.1 | 290 | 15.52e9 / 15.00e9 |
| SPLASH_DRAFT_MATCH_PENALTIES=1 | 13.34, 13.50 | 1015/516 | .508 | 2.0 | 293 | same |

Off-arm hash de4aa4b81b87 ×2 (the merge is exact). Penalizing the draft's 16 candidates lowers acceptance. Zero memory.

## Decode cycle trace (evidence/cycle-gap-trace.md; SPLASH_DECODE_TRACE, cand6, 254 steady cycles)

Per cycle: wall 121.7 ms; GPU compute 7.8; SSD host work 72.1; pickup 1.8 + resume 3.1; **GPU spin outside the host
window 37.6 ms (~0.8 ms × ~47 host steps)**. Wall p10/p50/p90 = 76/111/174 ms. Next: host-step GPU `idle` vs
`awake` A/B (Haiku). If the spin is structural, batch or merge the host steps.

## Host-step GPU awake vs idle (cand6, match + adaptive, ×3 interleaved, Haiku-run)

awake median 14.74 tok/s (13.93–14.96), 252 MB/tok; idle median 13.61 (13.59–13.64), 263 MB/tok. Awake wins by
more than the spread. The 37.6 ms of spin is not removable by idling. Memory 15.52e9 / 15.00e9 in both arms.

## Multi-turn merge

`agent/multiturn-reuse` (0a4c32e server splice + 9a5fe16 idle replay) merged into packed-experts as 9e70f8a, cand7.
Haiku is running the multi-turn validation: splice only, idle replay with 45 s think time, idle replay with 15 s.

## Multi-turn validation of cand7 (9e70f8a), Haiku-run: idle replay never started

Token-weighted tg/s:
- splice only: 14.11
- idle replay, 45 s think: 14.17
- idle replay, 15 s think: 14.62
- reference (old build): 12.72

TTFT for turns 2–4 is still 28–31 s. `cached` never covers the previous reply. Memory is 15.52e9 / 15.00e9.

Cause: /status idle_replays=0 in every run. The engine is permanently "Memory: growth paused" (growth_allowed false,
host_headroom 0, host_spare 2.12 GB vs the 2 GiB host spare reserve; other apps hold RAM), and the replay only
starts when `!growthPaused()` (Engine.cpp:311). Fix in progress (Sonnet): start regardless and stop quietly on a
refused allocation. The checkpoint interval becomes configurable.

## Expert predictor (evidence/predictor-depth.md)

- Depth k=1: the next layer's router is applied to this layer's MoE input. The limit is per layer per step and counts
  only non-resident experts.
- Early mode issues L+1 reads after L's demand batch. There is one ahead batch at a time, bounded by staging places.
- Single SSD pool: demand is sorted first, but in-flight 1 MiB speculative pieces are not preempted. halt() cancels
  only queued pieces.
- Ceiling context: perfect prefetch + Belady at 16 GB = 24.68 tok/s greedy (93d5a86f). Sampled acceptance is lower,
  so **25 sampled at ≤16 GB is above the measured clairvoyant ceiling.** Remaining levers are bounded by it.
- Next cheap tests: SPLASH_AHEAD_READERS 2 vs 4. Then cancel in-flight stale speculative pieces.

## 2026-11-06 keep finished lane (SPLASH_KEEP_LANE=1, default off) — wt-packed, branch agent/packed-experts

Goal: follow-up-turn TTFT ~28 s -> 2-3 s (stretch 1 s) by resuming from the live decode state instead of re-prefilling the reply.
User waiver (2026-11-06): bit-identity vs cold prefill is WAIVED for this feature (decode vs prefill GDN kernels differ in fp32 rounding).
Acceptance: greedy multi-turn token identity flag on vs off (rare single near-tie flips OK) + max abs diff of turn-2 first-token logits. No skipped work, no quantization.

### Design (what was built)
- Engine::finish (runtime/engine/Engine.cpp): when `keepEligible` (flag, not idle replay, not cancelled, Resident KV, no images, not score, publishedTokens>0, cache request re-keyable) the request is NOT released. `keepFinishedLane`: `model_.keepLane(id)` ends the model request but leaves the lane buffers where release puts them (the pool), untouched; the Cache request (`cache_.endRequest` NOT called) keeps its KV pages and published chain under the old id. `keptLane_ = {committed token ids = exactTokens[0,publishedTokens), salt, cache request id, cell position}`. Refused (logged "Kept lane: not kept") when model target != engine publishedTokens or position 0; then ordinary release.
- Cell position P = lengths.targetTokens - pendingRows. After a decode step the current GDN cell stands BEFORE the step's retained rows (<=8) which wait on the tape (swapDecodeParity, QwenState.cpp), so we do not fold the tape: P is the step start and rows [P, committed) are simply prefilled again with the suffix (<=8 extra rows). No new kernel, no tape dependency. KV rows [P,committed) are rewritten in the lane's own pages (same tokens).
- QwenStateStorage (runtime/model/QwenState.{hpp,cpp}): `keepLane` records weak_ptrs of {current cell, other cell, ring, window} + `pool_->epoch` then releases normally (buffers go to the pool = no added memory, +0 bytes). `acquire()` (every activation and state reservation) bumps `pool_->epoch` when it takes pooled buffers; reclaim (releaseOneIdle) frees them so the weak_ptrs expire. `keptPosition()` is 0 unless epoch unchanged and all four still alive => pressure/other use invalidates the kept lane with no extra hook. `activateKept(lane,id)` erases those buffers from the pool, makes the kept cell gdn[0] (parity 0), pendingRows 0, lengths {P,P,0,P} = same as a restore with restoreDraftState=false.
- Runtime::keepLane / beginKept / keptLaneHeld / dropKeptLane (Model.hpp virtuals with no-op defaults; TestExecutor implements them). Lanes with resultInvalid, images or verifyMaskInFlight are not kept.
- Cache::rekeyRequest(from,to) (unordered_map node extract; fails on Spill mode or pending restores) hands the KV pages + chain to the new request id with no allocation. Page-table binding is per request id so the lane's GPU page table is rewritten in full.
- Engine::admit: if a lane is kept and the request is not a resume, `continuesKeptLane` (same salt, no images, prompt matches kept tokens for >= max(P, floor32(committed)) tokens, i.e. all published blocks plus the cell's rows; the unpublished tail may differ, which covers the server trimming trailing reply whitespace tokens) -> `adoptKeptLane`: beginKept (no allocation) -> rekey -> `completeAdmission(..., keptBoundary=P)` with plan `planDraftContext(P, promptEnd, {})`, restoresDraftState=false, first capture span resetDraftState=true. Any other admission releases the kept lane first (released.mismatch / other for a resume).
- No composite state is planned for an adopted turn (a state needs a complete 2048-row draft window, which this lane lacks; validateLengths would throw). Consequence: that turn publishes no prompt-end state; if the kept lane is later released, the conversation falls back to its last older state (cold-ish). Next turn keeps the lane again so the chain continues.
- Draft context: NOT rebuilt from the rings (decode never writes the window, QwenState.hpp:66-68). The draft starts empty at P and gets only the suffix rows (~35-60 tokens + <=8 re-prefilled) as context for that turn: lower draft acceptance for the first cycles of that turn, no effect on output (verify-gated). Documented cost, measure it.
- Releases: mismatch (another prompt), pressure (reclaimMemory with critical or targetBytes>0; reclaimForState/Kv; reuse-while-paused paths; or the model lost the buffers), other (clean stop via flushRestorePoints, start that could not take it, resume admissions, replaced by a new keep). Idle replay: the replay candidate is not queued when a lane was kept (redundant when it hits); if the kept lane is released later, no replay fallback exists for that turn.
- Status counters (cache object, after idle_replay_cancels): kept_lanes, kept_lane_resumes, kept_lane_resumed_tokens, kept_lane_released{mismatch,pressure,other}. Log lines "Kept lane: resuming request N at P of L tokens" / "not kept (...)" on stderr.
- Env: SPLASH_KEEP_LANE=1 (runtime/main.mm). Server (server/tokenization.py _splice, backend.py remember): unchanged and sufficient. It splices prompt ids + ALL generated ids (incl. the final EOS / <|im_end|> id the streamer saw) then encodes the rest; the engine's committed ids exclude a terminal token that never entered the target, so the follow-up prompt just carries it after the committed prefix (suffix starts with it). If the template trims trailing whitespace tokens (cut < len(ids)) the prompt diverges only in the unpublished tail past P, which continuesKeptLane tolerates. If the tail trim reaches into published blocks or the cell rows the lane is released as mismatch (counter shows it).

### Risks / unverified (no model run by me)
- First prefill chunk of an adopted request starts at an UNALIGNED position P (every other chunk starts page-aligned). Kernels take logicalPosition generally (verify chunks run unaligned) but the prefill attention/store path was not exercised unaligned before. Tester: watch for garbage/ NaN failure on turn 2.
- Prefill from P rewrites KV rows in already-published blocks when P < floor32(committed) (same tokens, decode-rounded -> prefill-rounded values). Accepted under the waiver; no other reader exists (single user).
- The kept cell comes from the decode kernels; the suffix prefill continues it with prefill kernels (the waived fp32 divergence).
- QwenStateStorage keep/activate has no unit test (needs Metal buffers; no storage-level test exists in the repo); covered end-to-end only by the tester's logit-drift/identity run.

### Tests (dev/tests/engine/engine_test.cpp, TestExecutor fake keepLane/beginKept)
testKeptLaneResumesFromTheReplyEnd, ...ToleratesADivergentUnpublishedTail (incl. cell inside published block), ...IsReleasedByAMismatch (3 variants: diverges in prompt, prefix only, other salt), ...GoesToMemoryPressure (targeted directive, untargeted pass leaves it, model-lost buffers), ...IsReleasedAtCleanStopAndWhenOff (clean stop, flag off, model keeps nothing).
Sabotage checks (each applied, test rebuilt, then reverted; failure modes seen):
- continuesKeptLane always true -> "a difference inside a published block resumed the kept lane"
- no mismatch release in admit -> same test fails (released.mismatch != 1)
- no governor release in reclaimMemory -> "a governor directive did not release the kept lane and its KV"
- no model-held check in adopt -> "no lane is kept" (fake beginKept throws)
- no release at clean stop -> "a clean stop kept the lane"
- published blocks not required in the match (cell-only) -> "a difference inside a published block resumed the kept lane" (needed a cell-inside-block fixture, lag 8, to see it: with lag 3 the cell was above the block and the sabotage passed first time)
- rekey replaced by endRequest+beginRequest -> "a page does not hold its block's rows" (only after the fixture set model.kv=&storage; without it the sabotage passed first time)

### Commands
Build: `make build/splash`. Tests: `make test-engine-cpu` (engine suite binary: build/engine-tests/engine). Staged: ~/.kaplumba/bin/cand10/{splash-engine,splash.metallib,host-step.metallib}.
Incident: one `make build/splash` ran at ~08:4x while a samp_run pf_gate06_r1/pf_p256 sweep run was in flight (pgrep was non-empty; I did not wait) -- treat that sweep row as contaminated.
