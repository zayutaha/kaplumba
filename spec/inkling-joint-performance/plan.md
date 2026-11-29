# Plan

## Architecture and data flow

Measure the existing Studio-to-Splash contract. Follow the unchanged weights from local source files through resident file and anonymous pages, GPU expert kernels and sampled verify. Attribute each allocation and copy once. Derive the minimum byte traffic and critical-path time for candidate designs, then choose the highest-information falsification experiment.

## Touchpoints

- `spec/inkling-performance-100tps/` holds baseline benchmarks and reusable harnesses.
- `spec/inkling-prefill-profile/`, `spec/inkling-m64-prefill-probe/`, `spec/inkling-expert-offload-sweep/` and `spec/inkling-memory-trim/` hold measured profiles, exactness probes, and failed memory/speed combinations.
- Splash source at `~/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-profile-src` is read-only during T1. Inspect source for expert geometry, decode verify, prefill dispatch, file backing and memory accounting. Read kernel references before any later kernel change.
- T1 output is `feasibility.md` in this folder. Later code-touching tasks will identify precise source files and interface changes before implementation.

## Sequence and risks

T1 has no inference dependency. A Luna worker surveys and quantifies bounds. The coordinator independently checks the report, scopes T2 from the strongest testable candidate, and implements or delegates isolated steps only after recording the test and failure thresholds. T-final runs the full joint gate. Avoid work that simply repeats smaller fixed expert arenas or relocates counted RAM into the OS file cache. Benchmark changes directly with the one-model lock and standard memory guard. A ceiling for one memory path is insufficient to establish infeasibility for all paths.

## Mapping

| Requirement | Tasks |
| --- | --- |
| 1 speed | T1 budgets, T2 probes, T-final |
| 2 active stack memory | T1 measurement design, T2 probes, T-final |
| 3 exactness | T1 gate design, T2 probes, T-final |
| 4 isolated Luna and Studio integration | T1, T2, T-final |
