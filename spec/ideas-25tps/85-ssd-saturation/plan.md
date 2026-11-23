# Spec 85 — Plan

## Baseline

- Deployed engine `~/.kaplumba/bin/stack/splash` (sha1 prefix `f6f2c240f1da`) = build of
  `~/.kaplumba/dev/wt-77-draft` branch `agent/84-max-exact` @ `9315894`, build dir `build-wt77`.
- Launcher env: `~/.kaplumba/bin/splash-chat` `ENGINE_ENV` (8 SSD readers, 4 ahead readers,
  `READ_AHEAD=bounded:4`, `PREFETCH_LIMIT=4`, LRFU 512, `WEIGHT_NOCACHE=0`, read cache on).
- Spec 84 tg4 median 12.11 tok/s; last chat log: `[lookahead] used=7642 late=9 wait=226.3 us/use
  MB/token=839.9 unused=8306.7 MB`.

## Worktree

- New worktree `~/.kaplumba/dev/wt-85-ssd`, branch `agent/85-ssd` from `9315894`, build dir
  `build-wt85` (`make BUILD=build-wt85`). Own `WORKER-RULES.md`. Output in `./out/`.

## Data flow (current, to be confirmed by T1)

```text
verify cycle k:  [route L0][read misses L0][compute L0] ... [route L47][read misses L47][compute L47]
ahead readers:        prefetch L+1..L+4 guesses (bounded:4) ──► many never used (unused MB)
SSD:             [burst][idle][burst][idle] ... gap between cycles (draft + sample) ... [burst]
```

Hypotheses to test in T1 (ranked by prior evidence, not assumed):
1. Inter-cycle gap: SSD idle while draft runs and while the verify budget is chosen.
2. Per-layer serialisation: demand reads for layer L issued only after L's router runs; queue depth
   falls to ~0 between layers.
3. Wasted prefetch: ~8.3 GB unused crowds out demand reads (bus/queue contention, `late`).
4. Read size/alignment: per-expert 1.4 MiB preads split into small requests or not coalesced.

## Files (wt-85-ssd)

- `runtime/model/ExpertStore.cpp` — lookahead/prefetch/demand read issue, stats.
- `runtime/model/WeightSource.cpp` — pread path, `F_RDAHEAD`, reader pool.
- `runtime/model/Runtime.cpp` — cycle boundary, draft/verify ordering.
- Tracing: new `SPLASH_SSD_TRACE=1` (default off) writing per-read timestamps (issue, start, end,
  bytes, kind demand/ahead, used?) to a JSONL in the job's out dir.

## Sequencing

T1 (trace + ceilings, diagnosis only) → user/coordinator review of cause ranking → T2.. fix tasks
written from T1's ranking → T3 measure → T4 identity → T5 ship. One agy job per task.

## Risks

- Tracing overhead distorts timing: trace must be off for speed runs; check trace-on vs off tok/s.
- Decode speed noise (3.7–6.4 spread seen historically): ABAB ≥ 5, medians.
- Extra prefetch to fill idle time can raise `late` (spec 84 M14): judge only on tok/s.
- Page-cache effects (`WEIGHT_NOCACHE=0`): drop caches policy must be identical across arms.

## Requirement → task

| Req | Tasks |
|-----|-------|
| R1 | T1 |
| R2 | T2 (defined after T1) |
| R3, R4 | T3 |
| R5 | T4 |
| R6 | T3 |
| R7 | T5 |

## Amendment 2026-11-23 (after T1r, `research/t1r-report.md`)

T1r found the SSD busy 87% at 4.25 GB/s (best measured 4.78); 18 tok/s needs SSD saturation + ~12% fewer
bytes + τ gain stacked. Fix tasks, each behind its own default-off flag, run by agy one after another in this
worktree (each job snapshots its diff to `out/<task>.patch`; coordinator commits per task from the patches):

- T2a `SPLASH_L0_SPEC_OFF=1`: drop block-0 unscored speculative reads (7.7 MB/cycle, 96% wasted;
  `ExpertStore.cpp:3211`). Also A/B deployed metallib vs build-wt85 metallib (data-quality flag 1).
- T2b `SPLASH_KMAJOR_EMIT=1`: issue each expert's gate/up/down reads adjacently (NEAR pattern, +6% rate in
  microbench) instead of tensor-major order.
- T2c Overlap check + fix: measure from one existing-format trace whether GPU/host time overlaps SSD-busy
  windows (resolves T1r §1 contradiction); if a serial gap ≥ 5 ms/cycle exists that exact reads can fill,
  implement `SPLASH_INBLOCK_FILL=1`.
- T2d I21 multi-candidate verify — only after T2a–c land; separate spec if large.

Mapping: R2 → T2a–T2d; R3/R4/R6 → each T2x's ABAB; R5 → each T2x's identity check.
