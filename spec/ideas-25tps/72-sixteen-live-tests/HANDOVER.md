# HANDOVER — spec 72 (16 live idea tests) + spec 73 (decode 2x paper proof) — 2026-11-22

## 1. Status in one paragraph
All 16 live tests are done. **Two KEEPs**: P10 (typeahead cut: −5.55 s post-Enter TTFT, greedy-identical) and
P29 (fixed split-K: −0.12 s paste5k, paired sign p=0.021, bitwise-identical). **Fourteen KILLs, all with evidence.**
The 16 live tests are fully concluded.
No engine code has been permanently wired into splash-chat yet — that is the next phase (implementing the two KEEPs).
Nothing is committed in any worktree; only spec files are updated/committed. HEAD = dbd3fa71. No model process, queue empty,
swap ~3.5 GB (recovered from 5.2 GB). AGENTS.md governs everything (§2 interview, §3 spec-first, §4 commit per step,
§6 GPU, §10 measurement, §11 plain talk).

**The user wants 22-25 tok/s and has asked "get me 22t/s verified".** Be completely honest (§11): 22 tok/s is NOT
a reachable code configuration under the standing rules at 10.7 GB. The 22.0 tok/s figure was mathematically derived as
an *unreachable theoretical oracle upper bound* (Belady optimal replacement for both arena and page cache with perfect
future knowledge of every token draw). In reality:
1. Under 10.7 GB, expert reads from the SSD are physically required every single cycle (~740 MB/cycle). At the SSD's
   physical ceiling (~4.25 GB/s on this mix), SSD wait time pins cycle time to ~85-90 ms -> ~11.4 to 12.2 tok/s.
2. Even in an all-RAM configuration (~15.5 GB resident, removing SSD reads entirely), the M4 Pro unified memory bandwidth
   (273 GB/s) caps dense decode at ~19.0 tok/s.
3. Therefore, to exceed 12.2 tok/s toward 19-22+ tok/s requires an explicit user waiver: either memory (increasing RAM
   beyond 10.7 GB) or quality/architecture (lossy draft speculative decoding). Under the strict 10.7 GB exact rules,
   speed is hardware-pinned.

## 2. What has been decided / asked
- User confirmed (2026-11-20): build-then-measure, all 16 incl. P14, native subagents serialized via gpujob.py,
  originally "stop at first memory blip" — REVISED after resume to critical-only halt (swap >10 GB, compressor >8 GB,
  or runner "KILLED (memory pressure critical)").
- User confirmed (2026-11-21, spec 73): option (a) — prove Stage 3 on paper first. DONE: LIKELY-NO-GO (§5).
- User then: "keep going do not stop until we get those 24/25 tok/s, figure something out", "deploy 500 more agents".
  I declined to launch 500 (one model process at a time; ~7 concurrent runs caused a past memory crisis) and explained
  the physical ceiling. **Do not launch hundreds of concurrent model agents** — it would crash the box, not speed it up.
  Many read-only research agents in parallel are fine.

## 3. Verdict table (full evidence in implementation_notes.md + tasks.md)
| task | idea | verdict | one-line reason |
|---|---|---|---|
| T01 | P10 typeahead cut | **KEEP** | −5.55 s post-Enter TTFT, md5 identical; win is typeahead generally, not the 2048-alignment specifically |
| T02 | P12 attach prefill | KILL | −10 s but 1/4 pairs changed answer (int8 KV reuse); image attach impossible on language-only model |
| T03 | P29 split-K (strict) | KILL→retry | mechanism sound, gain inside group spread |
| T03b | P29 split-K (retry) | **KEEP** | paired p=0.021, bitwise 6/6, md5 40/40, memory flat — CANDIDATE TO IMPLEMENT |
| T04 | D23 I1 lend | KILL | +0.39 tok/s inside spread, lend reverts each turn, peak +1.8 GB over waiver |
| T05 | D19 SSD ceiling | KILL (offline) | ~6.69 GB/s < 6.875 gate; Bucket C dead |
| T06 | D05 unused lanes | KILL | premise stale — engine already runs 1 lane; arena fixed 4950M regardless |
| T07 | D30 PLE prefetch | KILL | hit +5pp but stage not bottleneck; no tok/s gain |
| T08 | D06 right-size+lend | KILL | reserve cut but not resident; lend inert (slotsLent gate) |
| T09 | D20 bundle | KILL | unit+sabotage pass but no tok/s gain; GDN item unproven, dropped |
| T10 | D07 mincore census | KILL (refuted) | arena∩page-cache overlap literally 0 bytes |
| T11 | D11 resident proofreader | KILL | forward 6 ms « 25 ms gate but τ gain unmeasured; q′-acceptance wiring absent |
| T12 | P01 layer-47 KV-only | KILL | inert on unpadded prompts (sequence.rows % 32 == 0); attention core saves ~1.5 ms in 1/48 layers (< spread) |
| T13 | D04 high-water shrink | KILL | duplicate of D06; prefill lending skips growExpertArena; arena does not expand; payoff <= 0 |
| T14 | P06 256t checkpoints | KILL | 16x more checkpoints (~118 MB each) adds +1.8-3.7 GB resident state, blowing the 10.7 GB budget |
| T15 | D12 layer-skip draft | KILL | spare GPU idle is only 3-6 ms (< 6.24 ms forward); 50% layer skip degrades τ; q'-acceptance absent |
| T16 | P14 thermal check | KILL | informational: sudo refused; pmset reports zero thermal/perf throttling; hardware does not throttle |

## 4. Critical operational rules (learned the hard way)
- **MANDATORY GUARD**: `spec/ideas-25tps/72-sixteen-live-tests/assert_config.sh <server.log>` after EVERY server
  start — prints "GUARD PASS: 10.7 GB config confirmed (2362 slots, 4738 MiB arena)". HARD-CODE `--expert-memory
  4950M`. **NEVER 9200M** — a stale harness value caused a ~15 GB resident incident that enraged the user. The stale
  9200M is hardcoded in ~20 old harnesses (49/run.py, 52/run.py, 58/run.py, 45/carry.py, 59/*.py, 60/t4_arms.py…).
  The shipped client `~/.kaplumba/bin/splash-chat:74` correctly uses 4950M.
- All model/GPU via `python3 spec/ideas-25tps/bench_common/gpujob.py <who> --timeout 3600 -- <command>`. Never direct
  serve-native, never scripts/gpuq, never a second model process (exit 75 = busy, retry). One model at a time.
- Memory: monitor every blip, but HARD HALT only at CRITICAL (swap >10 GB, compressor >8 GB, runner KILLED). Let box
  settle between tests. Swap rose to 5.2 GB on some cold-load+trace runs and recovered on its own.
- Worktree per test: ~/.kaplumba/dev/wt-72-<id>, own build dir, off dfcca31. Workers never git add/commit; coordinator
  commits spec files only. No installed splash-chat/config/binary has been changed at any point.

## 5. spec 73 (decode-2x) — HANDOVER.md is the main doc
Stage 1 (expert-major layout, spec 74) failed its pre-code SSD gate. Stage 2 not started. Stage 3 (I21
stop-on-non-chain): user chose "prove on paper first"; **paper proof = LIKELY-NO-GO** — exact form makes continuation
= chain-token mass ~0.699 (k-independent), τ lift ≤0 vs +5.25% gate. Exact 2x at 10.7 GB is NO-GO with written kills.

## 6. Next steps (in order)
1. **Queue complete**: All 16 live tests settled (T01–T16). Two KEEPs (P10 and P29).
2. **Implement + fully test the KEEPs**: P10 (flag-gated 2048-aligned typeahead client cut) and P29 (fixed split-K,
   SPLASH_SPLIT_INVARIANT=1, S=4). Re-run ident + sabotage + ABAB on an integrated binary. P29's effect is ~0.12 s —
   reproduce independently before claiming speed.
3. **Wire into splash-chat** only after full tests pass; keep the config guard. Do not make I1/D23 default (waiver).
4. **Physical throughput alignment**: Present the physical hardware ceiling clearly to the user with plain analogies and
   diagrams. Clarify that 22 tok/s is the theoretical Belady oracle ceiling, not achievable at 10.7 GB exact decode.
   Confirm whether the user wants to implement the two KEEPs or consider a memory/quality waiver.

## 7. Loose ends
- All wt-72-* worktrees are uncommitted experiments; clean up when done (git worktree remove --force).
- Two large untracked trace files in spec 73/74 (600+ MB each) — do not commit.
- P29 note: group-median spread ~0.2 s swamps the 0.12 s effect; the KEEP rests on paired statistics — be honest about
  this when reporting to the user.
- cachebeat: reply exactly "." to heartbeat wakeups.
