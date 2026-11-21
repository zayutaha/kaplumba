# 73 plan

## Arithmetic that frames the search (to be re-verified in W0)
- tok/s = τ / T_cycle. Today: 12.19 tok/s, τ≈1.95, so T≈160 ms. Target 24.4 → T≤80 ms at today's τ.
- Spec-69 arena sweep (same binary family): MB/token 255→452 moved tok/s 15.45→9.7. A linear fit gives
  wall/token ≈ a + b·MB with a≈15 ms and b≈0.19 ms/MB (≈5.2 GB/s effective, little overlap).
  With that fit, 24.4 tok/s (41 ms/token) needs ≤~134 MB/token, versus 452 today.
  With perfect overlap at 6.7 GB/s (72 T05 ceiling) it needs ≤~275 MB/token.
  **So 2x needs bytes/token ÷1.6–3.4 at the same RAM, plus better overlap, or higher τ at sub-linear bytes.**
  W0 must re-derive these numbers for the 12.19 config (page-cache flags on), not the 9.7 config.
- Levers, in that frame: (1) hits from the same RAM (replacement policy, moving memory into the arena, lossless
  compaction of cached experts); (2) τ per byte (multi-candidate/tree verify, expert-aware tree shape, sibling-row
  expert overlap); (3) overlap (SSD idle gaps, per-arrival compute, queue order); (4) fixed ms (GPU kernels,
  drafter, host); (5) bytes per miss (lossless recoding on SSD, layout).

## Pipeline (waves). Each wave's outputs are coordinator-verified before the next wave starts.
| wave | helpers | mode | input | output |
|---|---|---|---|---|
| W0 facts | 10 questions × 3 redundant | read (+F4 math) | engine source, specs, evidence | `work/w0/*.md` → coordinator → `FACTS.md` |
| W0b model | 3 redundant | math | FACTS.md | `model/speed_model.py` + calibration table (R2) |
| W1 ideas | ~45 lenses × ~5 stances (~225) | read | FACTS.md, LENSES.md | `work/w1/*.md` (≤3 idea records each) |
| W1b dedup | coordinator + 6 helpers by lens group | read | w1 records | `IDEAS.md` (unique ideas, IDs I001…) |
| W2 kill | 3 per unique idea | read | IDEAS.md | `work/w2/*.md` → coordinator → survivors |
| W3 proof | 1–2 per survivor, ≤4 concurrent | math (sandboxed) | survivors, saved traces | `work/w3/<id>/` scripts + results + sabotage |
| W4 stack | coordinator + 3 redundant | math | proven survivors | forecast band, `PLAN-2X.md` |
| W5 build | Sonnet subagents, one stage each | worktree | sub-spec per stage | flagged code, live A/B (one model process) |

Stances used in W1 (one per helper, same lens): `archaeologist` (half-built or unused mechanisms in the engine),
`physicist` (bounds from FACTS arithmetic), `literature` (exact MoE-offload / speculative-decoding methods
2023-2026 and reference engines), `contrarian` (attack the frame: what must be true for 24.4), `integrator`
(combinations and interactions with existing features).

## Tooling
- `bin/hy4pool.py`: runs a JSONL job list with separate read and math concurrency caps. RAM gate before every
  launch, read from `top` PhysMem with units handled (AGENTS §10.3):
  - launch: unused ≥3 GiB (read) or ≥5 GiB (math), swap ≤ start+2 GiB, compressor ≤6 GiB;
  - critical: unused <1.5 GiB or swap > start+4 GiB → kill math jobs, pause.
  Per-job timeout, kill the process group, one retry on an empty report. The report is the text between
  `=== REPORT <id> ===` and `=== END <id> ===` in stdout, saved to `work/<wave>/<id>.md`; the full log goes to `.log`.
- Read mode: `opencode run -m opencode/hy4-flash-free --agent plan` through the shared opencode service, cwd = repo.
  The plan agent cannot write files (checked 2026-11-21). One session costs ~25 MB in the service (measured,
  6 concurrent).
- Math mode: `sandbox-exec -f bin/math.sb opencode run --standalone --auto --agent build`. The profile denies writes
  under `~/coding` and `~/.kaplumba` except the job's own `work/w*/<id>/` directory, and denies exec of
  splash/serve-native/splash-chat/kaplumba/make/cmake/cargo. Checked 2026-11-21: writes inside allowed, outside
  "Operation not permitted", splash-chat and make rc=126.
  Because the profile denies writes under ~/.kaplumba, `gpujob.py` cannot enqueue a model job from a helper.
- Prompts only point to `WORKER-RULES.md` plus one assignment section (AGENTS §6: the spec is the instructions).
- **Keeper mode (added 2026-11-21, user request, after the hy4 rolling quota stopped hy4pool):** one opencode TUI
  in tmux session `hy4k`, under the same `math.sb` sandbox (JOBDIR = `work/`), `--standalone --auto`, model via
  `OPENCODE_CONFIG=bin/opencode-hy4.json`. The coordinator types one line pointing at `work/<wave>/DISPATCH.md`.
  The hy4 keeper launches one `general` subagent per task (parallel batches), each writes `work/<wave>/<id>.md`,
  and the keeper writes `work/<wave>/DONE.md`. Smoke test `work/ktest`: 3/3 correct in 37 s. On throttle errors the
  keeper sleeps and retries (up to 3 tries) and marks FAILED. A fresh keeper session per wave keeps context small.

## Data the helpers may use (W0 F9 confirms formats)
- `69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl` (82 MB; per cycle×block routes, rows, verify_rows, top_k=10,
  512 experts, hidden 2560, expert_intermediate 640) at the 10.7 GB config.
- `~/.kaplumba/data/draft-proofreader/` (spec 68; drafter candidates + target probabilities, 3154 cycles).
- `splash-exactness-recheck/evidence/*/cycles.jsonl`, spec 70 T1 SSD trace (partial), spec 69 /status deltas.
- Engine source (read-only): `~/.kaplumba/dev/splash-exact` and `~/.kaplumba/dev/wt-59-t4i` (the shipped binary's
  tree). Model file `~/.kaplumba/models/splash-iq3*`: SAMPLED reads only (≤2 GB per job) for entropy/layout stats;
  never a full 51 GB scan.

## Touchpoints (planning phase)
New files only, under `spec/ideas-25tps/73-decode-2x-verified/`. No engine, harness or installed-binary change.
W5 touchpoints are named per stage in PLAN-2X.md.

## Risks and fallbacks
- hy4-flash hallucination → ≥3 redundant helpers per fact; every number needs `path:line` or a script output;
  the coordinator spot-checks every number that enters FACTS, IDEAS survivors or PLAN.
- A forecast that does not happen live (the history: prefetch "works mechanically, no tok/s") → R2 calibration on
  past nulls, plus the W5 pilot gate (<70% of forecast → stop).
- RAM pressure from many sessions or math scripts → hy4pool gates; math ≤4 concurrent; scripts stream data.
- Service overload (many sessions in one opencode service) → watch service RSS. If >3 GB, halve read concurrency.
- Honest negative → R7 path: best exact plan plus one named rule-bend, back to the user.

## Requirement → task map
R1→T02–T04; R2→T05; R3→T06–T07; R4→T08–T09; R5→T10–T11; R6→T12; R7→T13; R8→T14+ (one per stage).
