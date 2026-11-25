# Spec 110 Implementation Notes — Projection-Split MoE Overlap (Gate/Up Before Down)

## 1. Baseline Reference (`stack-s109`, Spec 109)
- `stack-s109`: `12.88 tok/s` median (`tg4` greedy, spread `0.38`), `peak_fp 10.566 GiB`, `0.0 MB` swap growth, 4/4 bit-identical greedy MD5.
- Remaining `/status` decode timing breakdown on `B109_OPT`:
  - `decode.total_gpu_ms = ~40,848 ms`, `host_wait = ~28,987 ms` (`~129 ms/cycle`), **non-overlapped GPU = `~11,861 ms` (`53.0 ms/cycle`)**.
  - Physical `iostat disk0`: `3,251.7 MB/s` median (`3,908.5 MB/s` max), `223.2 GB` read over 512 tokens.

## 2. Progress Log
- **2026-11-25**: Spec, plan, tasks, initial notes created.
