# Implementation notes: hardware decode feasibility

## 2026-10-21 — Confirmed scope and drafting audit

- User: draft specification only, then verify whether implementation is worth
  doing; do not implement. Explicit answer: at least 5% faster, retaining the
  final 15.8 tok/s target. Verification uses existing tooling/sources; no new
  code or prototypes and no production edits.
- Initial HEAD: `c021b0f04a5b14d76833b6c26dba4facdba52998`. Exact K4 default
  commit: `62e336cf`. Existing release SHA-256 from the preceding build:
  `ed975284ffece868574c6ca6232b8816810df27291c09043a1b9e7892501cb77`;
  execution must recheck this rather than assume it.
- Read root `AGENTS.md`. No nested AGENTS files were found by the repository
  discovery command outside excluded scratch/reference/target trees.
- Existing dirty paths: server api/assets/worker Rust formatting, `scratch/`,
  and three prefill-research evidence/result files. Do not stage them.
- Read `spec/4bpw-decode-15_8/{spec.md,tasks.md,implementation_notes.md}`,
  its F3 raw Gate/Down/KV counters and native-capture source, and
  `spec/decode-boost-30pct/evidence/t93-tooling/README.md`.
- Current source: `linear_repacked.metal:5396` is the exact K4 PSO. Its K/FP
  ordering and MCG materialization are the baseline, not variables to relax.
  `linear.rs:2753` selects it before generic shortcuts; `:2484` trace logs only
  distinct names, not shape/call counts. A route helper result alone cannot
  prove actual model execution.
- Important observer effect: `model.rs:5545–5558` makes decode profiling force
  synchronization and disable deferred sparse input behavior. `GpuProfile`
  (`:1026`) inserts command-buffer stamps. Profile sums/gaps cannot be subtracted
  from normal decode as promised savings. `generate.rs:1314–1330` uses generated
  token count minus one over decode duration; retain actual-forward accounting.
- Existing F3 exact-K4 synthetic captures: instruction limiter 77–89%, occupancy
  34–40%, 48 temporary/24 uniform registers, no reported spilled bytes. Gate
  instruction utilization is only 25.60% versus limiter 89.01%; integer/complex
  utilization 57.11% versus limiter 74.77%. This supports testing competing
  explanations, not declaring pure integer saturation or a free occupancy gain.
- Existing negative evidence: F0 compiled bit/rounding failures; F1 partitions
  no gain; F4 shuffles neutral/slower; F5 64-bit loads slower; F7 private storage
  noisy and memory costly; F8 packed MCG slower; F9 LUT slower. F2 transform
  reuse's prior full-model median improvement was about 0.36%, below 5%.
  F11/F12 forced 7–8 tok/s comparisons do not qualify current-default speed.
- Historical arithmetic, independently recomputed: B=13.363 => 74.833495 ms;
  1.05*B=14.03115 => saving 3.563500 ms; 15.8 => 63.291139 ms, saving
  11.542356 ms. The 16,052,649,984 B useful-weight pass is not physical DRAM
  transaction telemetry. Do not convert GiB/s counters to decimal GB/s by label.

## Primary sources checked during drafting

- [Apple GPU performance workflow](https://developer.apple.com/documentation/xcode/optimizing-gpu-performance):
  separates overlapping execution/shader profiling from isolated detailed
  command counters. This motivates unprofiled performance acceptance.
- [Apple counter statistics](https://developer.apple.com/documentation/xcode/analyzing-apple-gpu-performance-using-counter-statistics):
  detailed counters collect commands without overlap; a captured projection is
  not the application critical path.
- [Apple memory-bandwidth measurement](https://developer.apple.com/documentation/xcode/measuring-the-gpus-use-of-memory-bandwidth):
  counters expose GPU reads/writes; scope and native exported units must still be
  inspected. The documentation Markdown was also read through its official
  `.md` URL because the browser renderer required JavaScript.
- [Apple profiling tools talk](https://developer.apple.com/videos/play/tech-talks/111374/):
  source cost annotations, SIMD execution history, heat maps and occupancy
  management provide mechanisms to investigate. Availability/usefulness on this
  exact installed toolchain must be verified; do not assume native disassembly.

## Verification starting conditions

- `scripts/gpuq status`: no live GPU holder (stale PID 58814 gone), queue zero,
  0.4 GiB top-unused, 8.0 GiB system-active pages, 1654 MiB global swap. These are
  current verification observations, not new model-speed evidence. A normal
  full-model comparison is not attempted under this reported availability.
- `/usr/bin/gpudebug --help`: version 1.0 and native replay/session commands
  present. `xcrun xctrace version`: 27.1 (27A9275). `xcode-select -p`:
  `/Applications/Xcode.app/Contents/Developer`. `/usr/bin/gpucapture` exists.
- `/tmp/kaplumba-4bpw-158-research` no longer exists. Historical temporary
  binaries/traces cannot be cited as currently runnable. Archived research
  sources are present in the parent spec; rebuilding one unchanged is allowed
  for verification, outside the repository. No new source is authorized.
- No test suite or benchmark has been run for this draft yet. No new coverage
  or speed claim is made. Subsequent checks and their limits must be appended.

## T0 drafting audit

- Four required files written in specification/plan/tasks/notes order. Checked
  cited repository paths, historical arithmetic, and mapping of R1–R10 to tasks.
  Existing-code checks are authorized; new-prototype and production tasks remain
  unimplemented. This documentation check makes no runtime coverage claim.
- Use the `caveman-commit` skill only for concise commit-message composition;
  repository AGENTS.md supplies the authorization/requirement to commit steps.
