# Spec 110 Implementation Notes — Projection-Split MoE Overlap (Gate/Up Before Down)

## 1. Baseline Reference (`stack-s109`, Spec 109)
- `stack-s109`: `12.88 tok/s` median (`tg4` greedy, spread `0.38`), `peak_fp 10.566 GiB`, `0.0 MB` swap growth, 4/4 bit-identical greedy MD5.
- Remaining `/status` decode timing breakdown on `B109_OPT`:
  - `decode.total_gpu_ms = ~40,848 ms`, `host_wait = ~28,987 ms` (`~129 ms/cycle`), **non-overlapped GPU = `~11,861 ms` (`53.0 ms/cycle`)**.
  - Physical `iostat disk0`: `3,251.7 MB/s` median (`3,908.5 MB/s` max), `223.2 GB` read over 512 tokens.

## 2. Progress Log
- **2026-11-25**: Spec, plan, tasks, initial notes created.
- **2026-11-25 (T2–T4, `wt-110-proj-overlap` `e9f7a3e`)**:
  - Added `MoE::addRoutedMissingGateUp` and `MoE::addRoutedDown` (`runtime/ops/MoE.{hpp,cpp}`) + `SPLASH_PROJ_OVERLAP=1` in `runtime/model/ExpertStore.cpp` (zero Metal kernel changes, zero extra Metal pages).
  - Sabotage test on `stageDown` (`threadgroups[5] = 0`): failed cleanly (`expert_store_test: 120 projection overlap failures`). Reverted cleanly.
  - Verified PASS with `MTL_SHADER_VALIDATION=1`: `expert-store --proj-overlap`, `expert-store --proj-overlap-lookahead`, `expert-store --decode-pipeline`, `moe-hybrid`, `moe-resident-trace off/on`, `metal-backend`, `ssd-readers`, `model-loading`. Pre-existing HEAD `gguf-moe` fails on `missing Metal function: moe_expert_gguf_sg` (`splash.metallib` pruned register tile). Release build `build-110/{splash,splash.metallib,host-step.metallib}` clean with `-Werror`.
- **2026-11-25 (T5–T6, `gpujob.py spec110`, `evidence/run110_results.json`)**:
  - **Phase 1 Greedy Identity (`4/4` bit-identical MD5 across `stack-s109` `BASE`, `B110_OFF`, `B110_OPT`):**
    - `short`: `bac214fdd07c8300b9e19d3bb5ec935a` (MATCH)
    - `chat4`: `3edfadedd9089d20d2053c6e7b726343` (MATCH)
    - `mid`: `bafd7322c6e97d25b6299b5d6fe8920b` (MATCH)
    - `paste5k`: `bafd7322c6e97d25b6299b5d6fe8920b` (MATCH)
    - Sabotage assertion caught (`bac214fdd07c8300b9e19d3bb5ec935a` vs `894778f05a175687a244fb2a38087992`).
  - **Phase 2 Interleaved 3-Rep `tg4`:**
    - `BASE` (`stack-s109`): rep medians `[12.635, 12.980, 12.660]` → **`12.66 tok/s`** (spread `0.35`), TTFT `3135.2 ms`, `peak_fp 10.584 GiB`, `cur_fp 9.698 GiB`, swap `+0.0 MB`, `iostat` rep 1 `3,315.0 MB/s` med (`3,918.1 MB/s` max), `decode.total_gpu_ms` medians `40,710.8 ms`, `total_host_spin_gpu_ms` `38,880.8 ms`.
    - `B110_OPT` (`SPLASH_PROJ_OVERLAP=1`): rep medians `[12.935, 13.185, 13.065]` → **`13.07 tok/s` (`+3.24%`)**, spread `0.25`, TTFT `3080.8 ms` (`-54.4 ms`), `peak_fp 10.594 GiB` (`+10.0 MiB <= 10.70 GiB`), `cur_fp 9.720 GiB` (`+22.6 MiB`), swap `+0.0 MB`, `iostat` rep 1 `3,311.1 MB/s` med (`3,978.2 MB/s` max), `decode.total_gpu_ms` median `40,361.8 ms`, `total_host_spin_gpu_ms` `37,004.0 ms` (`-1.88 s`). Every paired rep beat `BASE` (`+2.37%`, `+1.58%`, `+3.20%`).
  - **Memory Diagnostic (`fp_diag110`):** Verified identical Metal allocation region count (`4734 == 4734`); `+23,592,960 B` (`+22.50 MiB`) `cur` delta resides entirely inside `IOAccelerator (graphics)` dirty pages from ~2x simultaneous Metal command-buffer pools per decode step (`10,944 -> 21,984` host steps across 48 layers).
  - **Deployment:** Packaged `~/.kaplumba/bin/stack-s110/` and updated `~/.kaplumba/bin/splash-chat` (`BIN` → `stack-s110`, `"SPLASH_PROJ_OVERLAP": "1"`). Worktrees `wt-109-ple-trim` and `wt-110-proj-overlap` cleaned up cleanly.
