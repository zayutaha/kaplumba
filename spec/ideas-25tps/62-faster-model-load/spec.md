# Spec 62: faster model load (launch -> first answer)

## Goal
Cut the time from launching splash-chat to the first visible token of the first answer, both after a reboot (cold
page cache) and on relaunch (warm), as far as possible under the rules. Today a warm load is ~16 s before any prompt
processing (spec 59 notes), cold is longer (unmeasured).

## User answers (2026-11-17)
- Metric: launch -> first answer (load + first message), first visible token incl. thinking.
- Situations: both cold (after reboot / caches dropped) and warm (relaunch).
- Target: as fast as possible (no fixed number).
- Idle memory while splash-chat is closed: may rise "a little", up to ~500 MB resident.

## Restrictions
- Answers bitwise identical. No quantisation change. Running memory not higher. No new hardware. No Python in engine.
- All model/GPU runs via spec/ideas-25tps/bench_common/gpujob.py. Simulating "cold" must not need a reboot: use
  `purge` (or equivalent) inside a gpujob job only if it doesn't need sudo; otherwise measure first-launch-after-idle.

## Requirements
- R1 Load ledger: launch -> server ready -> first token, broken into phases (process start, Python server import,
  model mmap/read, Metal pipeline compile / metallib load, expert arena alloc/fill, warmup, first prefill), cold and
  warm, via an env-flagged trace (default off).
- R2 Up to 5 ideas ranked by saving (e.g. Metal binary archive / pipeline cache, lazy or background expert fill,
  parallel weight reads, faster server start, a small idle helper within 500 MB), each with exactness + memory notes.
- R3 Implement accepted ideas behind flags; gate: identity x3, launch->first-token ABAB x5 warm (and cold if
  measurable), running memory not higher, idle memory ≤ +500 MB.

## Acceptance
Measured launch->first-token reduction cold and warm, all gates passed, wired into splash-chat.

## Open questions
- How to reproduce "cold" without a reboot (purge needs sudo?).
