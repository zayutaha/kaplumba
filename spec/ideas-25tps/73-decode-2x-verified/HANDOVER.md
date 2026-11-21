# HANDOVER — specs 73 (decode 2x, verified) + 74 (expert-major layout) — 2026-11-21 ~13:30

Read this first, then `PLAN-BEST-EXACT.md`, `FACTS.md`, and `../74-expert-major-layout/implementation_notes.md`.
AGENTS.md governs everything (§2 interview, §3 spec-first, §4 commit per step, §6 GPU, §10 measurement, §11 plain
talk to the user).

## 1. Status in one paragraph
**Nothing is running and nothing on disk has changed.** The model file, engine and launcher are all untouched.
Last commit: `149b824a`. There are no tmux hy4k keepers, no keeperwatch guard and no model process. The only process
left is an idle gpurunner daemon, which is fine.

Exact 2x at 10.7 GB is **NO-GO**, with written kill evidence (§3).

The user chose "keep every rule, build the best exact gain". Stage 1 (expert-major layout, spec 74) then **failed its
pre-code SSD gate** and was stopped before any repack.

**RESOLVED 2026-11-21: user chose (a) — prove Stage 3 on paper first.** A read-only exactness proof for I21
(stop-on-non-chain multi-candidate verify) is being run; no GPU/model. The spec-72 live-test queue also continues in
parallel (no GPU conflict: only one model process at a time, all through gpujob.py). Do not build Stage 3 engine code
until the paper proof passes.

**Original open question (superseded): between:**
- (a) prove Stage 3 on paper first (recommended);
- (b) Stage 1 plus an engine read-order change: best case ~+5%, inside the noise, ~2 h of disk work;
- (c) stop; exact gains at 10.7 GB are used up. Memory options: +1 GB ≈ +9% with today's policy, +5 GB ≈ 19 tok/s.

Do not build anything until they answer.

## 2. Goal and user decisions (chronological, all 2026-11-21)
- Goal: a VERIFIED plan to double sampled multi-turn decode, 12.2 → ≥24.4 tok/s, at the 10.7 GB splash-chat config
  (`--expert-memory 4950M`, 2362 slots), with no quality loss. Then Sonnet implements it.
- Exact means greedy token-identical plus distribution-exact sampling, and no quant or format change.
- Memory: total ≤10.7 GB, and wired memory, Cached Files and swap must not rise. No drafter retraining.
  Multi-candidate verify is allowed. An SSD layout change is allowed only with an offline proof.
- Directive: "keep deploying agents and iterating until a verified plan". Ask about a rule-bend only after every exact
  path is dead.
- User asked for "19 at least". I showed the rule-bend options and they chose **"Exact, 10.7 GB, best possible"**.
- They then asked for more agents to "perfectly guess" next-use (R4c, R5); all of that is dead (§3).
- Confirmed PLAN-BEST-EXACT:
  - start Stage 1;
  - the repack tool may be Python (offline tooling);
  - in-place repack is OK (38 GiB free < 51 GB file).

## 3. Why 2x is impossible at 10.7 GB (evidence paths under `work/`)
| claim | number | source |
|---|---|---|
| SSD already near its real ceiling | 4.13–4.25 GB/s busy vs 4.5–4.8 max; busy 87–88% of wall | FACTS §P0/§SSD-corrected; `../74…/evidence/gate0/trace/split_fast6.txt` |
| Joint oracle (arena AND page cache both Belady, today's capacities) | 361.7 MB/cycle → **22.0 tok/s** < 24.4 | `r3/r3-b.md:52` |
| Removing the 10.7 ms seam idle is not possible by exact reads | exact-feasible 0.17 ms | `r2/r2-b.md` |
| Page-cache admission control | oracle −11%, realisable 0 | `r3/r3-a1.md`, `r3-a2.md` |
| msync-steered page-cache replacement (msync MS_INVALIDATE works without root, 30 µs/MB) | realisable 0 | `r3/r3-c.md`, `r4/r4-a1.md`, `r4-a2.md` |
| Six next-use predictor families F1–F6 | all 0 or negative (ρ≈0; the plan has ρ 0.94 but only a 1.5 ms lead) | `r4/r4-c1..c6.md` |
| Horizon oracle: perfect knowledge of the next H cycles | H=1 14.5, H=2 15.6, H=8 20.3 tok/s; every measured short-range signal is below break-even | `r5/r5-a2.md` |
| Pool rebalancing | 0 (320-slot engine floor) | `r2/r2-a.md` |
| Memory reshuffle into slots | ≈0 | `r2/r2-c.md` |
| Round-1 idea waves (23 ideas, 69 kill verdicts) | all killed except I13/I21 partial | `w1c/IDEAS.md`, `w2/` |
| Lossless recoding | ≈0.7% ceiling; also barred by the spec | w2 I16 |

Calibrated simulator: `c1/c1-a/csim.py` reproduces P0 within 0.35% with effective page-cache C = 2.5 GB.
- Reference points: LRU 739.5, page-cache Belady 451.1, joint Belady 361.7 MB/cycle.
- Every later helper reproduced these as gates.
- P0 ledger: `tok/s = 2.4295·1000/(MB/4.25 + 25.3)`.

## 4. The best exact plan (`PLAN-BEST-EXACT.md`, forecast `r4/r4-b.md`) and its current state
| stage | lever | forecast tok/s | state |
|---|---|---|---|
| S1 | expert-major layout of experts.bin | 12.88–13.12 (from 12.19) | **STOPPED at gate T1b** |
| S2 | arena victim prefers page-cache-resident experts (`GlobalSlotPool.hpp:306-340`) | 0 … +0.96 (a bound; live replacement history ≈0) | not started; gate on a ≥43 MB/cycle byte cut first |
| S3 | I21 stop-on-non-chain multi-candidate verify (`sampling.metal:1655-1672`) | 0 … +0.91 (DERIVED from estimate cells) | not started; exactness proof FIRST (accept rule vs brute-force enumeration + same-seed sampled regression) |

Why S1 died (`../74…/implementation_notes.md`, T1b section):
- T1b on the real file: NEAR/FAR 1.061, but NEAR1 (3 back-to-back preads)/FAR 0.999 and FARU ≈ FAR.
- So adjacency helps only when an expert's 3 projections are in flight together.
- The engine emits pieces projection-major (`ExpertStore.cpp:1828-1852` `emitPacked(z,…)`, consumed in order by the
  reader pool at `:3148`), so gate_k and up_k are ~10 tasks apart. The layout alone is therefore expected to give ≈0.
- A k-major emission order would be an engine change worth ≤+5% tok/s, inside the noise.

## 5. Live baseline (spec 74 T0, `../74…/evidence/gate0/`, commit 058aa5e0)
- BASE run medians 11.38 / 10.12 / 11.49 → **11.38** (the earlier 12.19 was an older binary).
- Per-turn: turn 3 is always high (12.6–13.6) and turn 4 always low (9.6–10.4). Compare per turn with the same seeds.
- Run-median spread is 1.37 tok/s, so a gain under ~1 tok/s needs many reps or A-B-A.
- GREEDY_1 text is the token-identity reference.
- fp_steady 10.70 GB, file cache 4.2–4.3 GB. Swap sat at 1.97 GB before we started (another app).
- SSD, P0 convention `--fast-gbps 6`: 746.6 MB/cycle, 4.13 GB/s busy, idle 25.6 ms (seam 11.0).
  **Never mix in the default threshold of 12**: it gives 4.85 GB/s / 879 MB.

## 6. Tooling (all under this dir unless noted)
- **Helpers (research, math only):** opencode `hy4-flash-free` in "keeper mode".
  - `bin/mkdispatch.py --wave <w> --tasks work/<w>-tasks.jsonl --batch N [--part=-x]` writes `work/<w>/DISPATCH*.md`
    and `DONE*.md`.
  - `bin/keeper.sh start <tmux-session> <wave> [part]` starts a TUI that delegates to subagents.
  - `bin/keeperwatch.sh` is the guard. Env `KEEPERS="sess:wave:part:capMB …"`, `KEEPER_RSS_MB`. It kills a keeper
    over its cap and stops everything on pressure ≥4 or swap +2 GB. It **auto-restarts any keeper whose DONE file
    lacks `WAVE COMPLETE`**: stop the guard (or write WAVE COMPLETE) before killing a keeper.
  - Helpers obey `WORKER-RULES.md`; §8 says never pull big files into context, which once caused a +6 GB blow-up.
- **Implementer:** a Sonnet subagent (the user's goal names Sonnet). Workers never commit; the coordinator verifies
  (re-runs the tests plus its own sabotage) and commits.
- **Model runs:** only via `../bench_common/gpujob.py`, one at a time, with `../72-sixteen-live-tests/assert_config.sh`
  on every server.log.
  - `sh ../74-expert-major-layout/bench/live.sh <label>` runs BASE×3 + GREEDY×1 + TRACE×1 at the guarded config, then
    `bench/ssd_split.py` (add `--fast-gbps 6`!).
  - Run it only on an idle box: no keepers, no SSD bench.
- **Repack tool (spec 74, ready, never run on the real file):**
  - Files: `../74…/bench/repack_expert_major.py` (modes hash, forward, reverse, verify; `--dry-run`, `--reapply`;
    per-block journal ≤1.384 GB; per-block atomic idx rewrite; pads the file +2,048 B in forward, truncates in
    reverse).
  - Tests: `S74_TMP=<scratch> python3 -W ignore test_repack.py` → 17 OK. The worker ran 11 sabotages and I ran one
    more; all were caught.
  - Engine must NOT run during a repack: `WeightSource::checkUnchanged` trips on size/mtime.
- **SSD bench:** `../74…/bench/p1b_bench.py` (arms FAR / NEAR / FARU / NEAR1 / SABOTAGE, mincore residency check).

## 7. Loose ends
- Untracked, large, do NOT commit:
  - `../74…/evidence/gate0/trace/trace.slots.jsonl` (608 MB);
  - `evidence/p0/trace.slots.jsonl` (600 MB).
  - Delete both or keep them for re-analysis; every report cites them.
- Unfinished cross-checks, none needed for the verdict: C1 c1-b/c1-c/c1-d (c1-a was reproduced by r2-d, r3-b,
  r4-c2 and r5-a2 gates); r5-a1 was stopped at 12:50.
- `tasks.md` T14–T16 are open, and spec 74 tasks.md has T3–T5 marked not run.
- spec 73 `spec.md` R7 wants a GO or exhaustive kills. Kills are exhaustive for 2x; best-exact is what is left.
- Memory: `~/.claude/projects/-Users-zayaantaha-coding-kaplumba/memory/decode-2x-hy4-goal.md` is updated to this
  state.

## 8. Standing constraints (do not violate)
- No new or external hardware, ever.
- No mlock, no file-backed Metal arena, no Cached Files growth, no KV quant, no quality loss.
- No Python in engine/product code. Offline tooling is OK for this spec, per the user.
- One model process at a time. Never touch the user's opencode session (pid 37385).
- No private user details in external requests.
- The user follows at overview level: plain words, short, ASCII diagrams, and lead with the meaning (faster or
  slower, by how much, what's next).
- cachebeat: reply exactly "." to `[cachebeat]` idle heartbeats.
