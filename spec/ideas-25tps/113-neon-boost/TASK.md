# Spec 113 — splash-iq3 decode boost: 12 GB slots + Row-0 head-start (implement + test)

Read `BRIEF.md` in this folder first (model, rules, measured costs, everything already tried). Also read
`~/coding/kaplumba/AGENTS.md` (testing + sabotage rules) and `~/.kaplumba/jobs/qwen38-30tps/REPORT.md` +
`~/.kaplumba/jobs/qwen38-30tps/continuation/STATUS.md` (today's working dev-engine recipe and gotchas).

Origin: discussed with Gemini Neon. Its honest ceiling for this box is ~1.12–1.18x; 1.3x is not expected.
Do not inflate. A measured +10% that is real beats a projected +30%.

## Hard rules (from BRIEF, restated)
- Greedy output byte-identical to target-only greedy (`SPLASH_DECODE_MODE=target-only-greedy` is the reference).
  Identity test on/off for every change, plus a sabotage that makes the identity test fail (record its message).
- Prose only, ≥768 tokens, prompts: story, explanatory_essay, argument (+1 held-out prompt). No repetitive text.
- Baseline steady phys_footprint ≤ 12.0 GB (12,884,901,888 bytes) measured with `footprint -p PID -f bytes`;
  peak may exceed by context growth only. 0 swap growth. Do not count page cache as free.
- ONE model process at a time. Stop Studio before, ALWAYS restore Studio (Inkling) after, even on failure
  (`~/.kaplumba/jobs/qwen38-30tps/opus/spec/qwen38-sc117/bench/studio_ctl.sh`). Kill only your own process group.
- Do not modify `~/.kaplumba/dev/wt-rebuild`, Studio selections, `~/.kaplumba/bin/*`, or model files.

## Setup (S0)
- Job dir: `~/.kaplumba/jobs/qwen38-iq3-boost/` (create). Progress log: `STATUS.md` there, one line per step with time.
- Engine: copy `~/.kaplumba/jobs/qwen38-30tps/continuation/eng/src` to `JOB/eng` (rsync, exclude `build/`), `git init`
  + commit as baseline so every change is a diff. Build: `make -j10 build/splash` (≈40 s).
- Model dir: make your own selection dir `JOB/model/` mirroring `.resolved/7dd3f727…` (config.json, model.json,
  tokenizer, draft symlinks) but with `target/` symlinked to `~/.kaplumba/models/.qwen38-sc117/IQ3_S/*.gguf`.
- Harness: copy and retarget `~/.kaplumba/jobs/qwen38-30tps/opus/spec/qwen38-sc117/{bench,wrappers}` (sc117_bench.py,
  devprobe.sh, dev.sh, analyze_dev.py, studio_ctl.sh) into `JOB/bench`. Engine env = the ENGINE_ENV block of
  `~/.kaplumba/bin/splash-chat` with: SPLASH_DRAFT_CODEBOOK_INT8=0, SPLASH_EXPERT_PACKED=`~/.kaplumba/models/.qwen38-sc117/packed/experts`,
  `--kv-format int8`, `--verify-rows auto`, greedy (temperature 0), thinking off, max_tokens 768.
- S0 smoke: load, generate 64 tokens, record footprint. Then baseline B0 at `--expert-memory 4540M`.

## T1 — Spend the 12 GB budget on expert slots (config only)
1. Find the largest `--expert-memory` (and proportionally scaled `SPLASH_EXPERT_SLOTS_BY_LAYOUT`, base
   `586,275,694,155,319,80,80` at 4540M) whose steady phys_footprint ≤ 12.0 GB after a 768-token answer. Binary search
   with short runs; report bytes for each tried value.
2. ABAB: B0 (4540M) vs B12 (winner), ≥3 interleaved rounds × 3 prose prompts. Report every rate, medians, spread,
   kept-hit and MB/token from `analyze_dev.py`. Identity: B12 greedy texts == B0 texts (cache size must not change
   output; if it does, STOP and report — that would be an engine bug).

## T2 — Row-0 head-start (engine change, flag `SPLASH_ROW0_HEADSTART=K`, default off)
Idea: at the start of each cycle the anchor/bonus token (row 0) is already verified. While the drafter runs for the
new block, run a **discard-only shadow pass for row 0 alone through layers 0..K-1**: real attention reading the
existing KV (write nothing to the real KV/state; use scratch), real router → exact top-10 experts per layer, and
issue those expert reads as Demand class into the normal slot cache (waiting for them before computing the next
shadow layer). Its outputs are thrown away; the normal batched verify then runs unchanged and finds those
experts resident. Because only cache contents change, output is identical by construction.
1. Kill test first (no engine change): from a traced run (`SPLASH_EXPERT_SLOT_TRACE`, `SPLASH_GPU_OP_TIMES` or the
   existing counters) measure (a) drafter wall ms per cycle, (b) SSD bytes in flight during the drafter window,
   (c) row-0 miss bytes for layers 0..3 per cycle. Kill if the drafter window < 4 ms or row-0 misses in layers 0..3 <
   15 MB/cycle or the SSD is already busy during drafting. Write the numbers either way.
2. If it survives: implement minimal version (K configurable, start K=2). Find where the cycle begins drafting
   (Runtime.cpp / Qwen4Steps / ExpertStore lookahead path) and where the 1-layer partial-sum lookahead issues
   reads — reuse that read path. Must not run when the anchor row is not yet final (e.g. sampled rejection
   resampling) — then skip, never guess.
3. Tests: unit test where possible; greedy identity HEADSTART=0 vs K for all prompts (byte-identical); sabotage:
   make the shadow pass write to the real KV (or perturb one real KV value) → identity must FAIL; revert.
4. ABAB: B12 vs B12+HEADSTART (K=2 and one other K), ≥3 rounds. Keep only if median gain > spread.

## Deliverables
- `JOB/REPORT.md`: bottom line first (tok/s before → after, footprint, identity), tables with every rate,
  kill-test numbers, what was kept/killed and why. Label numbers MEASURED / DERIVED.
- Engine diff committed in `JOB/eng` git; harness in `JOB/bench`; copy REPORT.md into this spec folder as
  `implementation_notes.md`.
- Leave Studio restored (Inkling active, health OK), no stray model processes.
