# Implementation Notes: `kv-48k-peak-trim`

## Pre-implementation Findings (2026-12-07)

- Host environment: macOS 26.4 arm64, M4 Pro (24 GiB RAM), `30 GiB` free on `/`.
- `xcrun metal` is absent; build `splash` and engine test binaries in `~/.kaplumba/work/kv-opt-lossless` with `-o build/splash.metallib -o build/host-step.metallib` (do not edit `.metal` shaders).
- Baseline checks passed prior to edits:
  - `./build/engine-tests/engine`: `491 passed, 0 failed`
  - `./build/engine-tests/engine-cache`: `engine cache tests passed`
  - `./build/engine-tests/prefill-scratch ./build/splash.metallib`: `8 passed, 0 failed`
- Clarified prefill scratch behavior on `a56c590`:
  - `Engine::releaseIdleWeights` (`Engine.cpp:2420`) calls `model_.releasePrefillScratchIfIdle(now)` unconditionally regardless of `--idle-release off`.
  - However, `kCompactCachedPrefillRows = 128` (`QwenTarget.hpp:38`) causes any cached follow-up > 128 tokens to fall back to the full `4 × 2048` prefill arena (`1,150,091,264` bytes / `1,096.8 MiB`), spiking `peak_bytes`.
- Clarified 48k peak telemetry (`:9321/status`):
  - Active 48k session peaked at `15,969,288,192` bytes (`14.87 GiB` / `15.97 GB`), settling at `13,268,795,392` (`kv = 2,183,135,232`, `full_pages = 106`, `pinned_blocks = 549`, `disk = 4.294G / 4.295G`, `denied_reservations = 3,477`).
  - Idle session with normal KV had `current_bytes = 12,059,099,136` (`kv = 968,884,224`, `full_pages = 34`, `pinned_blocks = 156`, `state.entries = 5`).
  - Note: `accounts.fixed.current_bytes` (`3,232,514,048`) includes `untrackedReserveBytes_` (`805,306,368` = pipeline + runtime overhead reserve) inside `MemoryGovernor::chargedBytes()`. Actual idle `allocated_bytes` (`12.04 GB`) minus experts (`8.59 GB`), KV (`1.00 GB`), and states (`0.067 GB`) is `2.383 GB`, confirming `shared_prefill` (`1.15 GB`) already releases when idle!
