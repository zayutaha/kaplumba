# Specification: Lossless Memory Trim Without Expert Eviction (`kv-q8-rolling-trim`)

## Goal

Shed **~1.0–1.5 GB** of additional physical memory across idle, normal decode, and long-context (19k–90k) prefill in Splash Studio (`splash` + `studio-model-manager` with `q8`/`int8` KV default) **without reducing the ~8.10 GB (`2,567` resident slots) routed-expert cache arena**, with **zero quality loss** and at most **`<= 2–3 tok/s`** decode throughput variance (target ~0 tok/s loss).

## Non-goals / Restrictions

- **Do NOT evict active experts (`arena_bytes >= 8.09 GB` / `2,567` slots):** Reducing `--expert-memory` naively from `8G` to `7G` already cost `-13.9 tok/s` (`65.4 -> 51.5 tok/s`). Resident expert capacity must remain `>= 2,567` slots.
- **Zero quality loss:** Bit-exact / mathematically identical model computation (`temperature: 0` deterministic match across multi-turn chat and scoring logits).
- **No `.metal` shader edits:** Build in `~/.kaplumba/work/kv-opt-lossless` reusing `build/splash.metallib` and `build/host-step.metallib`.
- **Single-user chat & single model process:** Obey `AGENTS.md §8` and `§10`; only one `splash` process runs at a time.
- **Speed floor:** Any decode or prefill TTFT regression exceeding `2–3 tok/s` rejects that specific knob value cleanly via interleaved A/B measurement.

## Requirements

1. **R1 — Enable `RollingPrefillKv` for `q8` (`int8`) slimmable layouts (`~/.kaplumba/work/kv-opt-lossless`):**
   - Relax the `slimmableBFloat16()` guards in `PageStorage::writeRollingWindowTables` (`runtime/ops/PageStorage.cpp`), `Runtime::encodePrefillGraph`, and `Runtime::supportsRollingPrefillKv` (`runtime/model/Runtime.cpp`) to `slimmable()`.
   - Keep `Layout::slimmableBFloat16()` in `runtime/ops/PagedKv.hpp` unchanged for extent byte target sizing (`q8` still uses 64-page extents for 64 KiB alignment of int8 scales).
   - Verify that single-layer rolling table generation for `Format::Int8` (`dataBytesPerLayerPage + scaleBytesPerLayerPage`) keeps `SPLASH_KV_PAGE_INDEX_MASK` low bits zero, `layerOffset` aligned, and `RelativeAttention` Q8 sliding-window prefill lossless.

2. **R2 — Shrink `ExpertStore::staging` without losing cached expert slots:**
   - Add configurable `uint32_t stagingPlaces = 0;` (`0` = default legacy `kCycleRows * expertsPerToken` capped at `shape.experts`) across `ExpertStoreOptions`, `ModelLoadOptions`, `ExpertStore::minimumBytes` / `fixedBytes`, `ModelSizing`, `RuntimeResources`, plus `SPLASH_EXPERT_STAGING_PLACES` override and single-lane (`lanes <= 1`) default cap (`16` or `24` selected by interleaved A/B benchmark).
   - Multi-round `addLoad` / `fill()` continues to handle cold bursts exceeding `stagingPlaces` cleanly, and reducing `--expert-memory` in `studio_model_manager.rs` by the exact staging savings keeps `streamed_experts.arena_bytes` (`2,567` slots) intact while saving `~308–370 MB` everywhere.

3. **R3 — Compact fragmented KV extents at `>= 1` extent and drop idle/excess empty Full KV runway (`runtime/engine/Cache.cpp`):**
   - Lower compaction threshold in `Cache::offloadInactivePages()` and `Cache::trimWindows()` from `2 * extent` to `extent`.
   - When `kv_.diskBackedWindows()` (`window_->trim`) and empty Full extents exist:
     - When idle (`requests_.empty()` in `offloadInactivePages()`), release empty Full and Slim extents with `keepRunway = false` once `freePageCount >= extent` (still retaining cached Full pages inside any partial extent).
     - During active decode/prefill cleanup (`trimWindows(allocate=true)`), release excess empty Full runway (`keepRunway = false`) whenever `freePageCount(Full) >= extent + std::max<uint32_t>(1, window_->windowPages / 2)` so at least half a sliding window of free Full pages remains immediately ready without allocation stalls while saving `207.6 MB`.

4. **R4 — Halve `kPrefillGroupChunks` (`4 -> 2`) and configure Studio single-user flags (`crates/server/src/bin/studio_model_manager.rs`):**
   - Reduce `kPrefillGroupChunks` from `4` to `2` (subject to A/B verification on 19k–32k prefill TTFT), reducing `shared_prefill_bytes` (`~1.15 GB -> ~0.82 GB`) and `kvWindowFloorPages` (`289 -> 161`).
   - Update `studio_model_manager.rs` to set `"--max-concurrent-requests", "1"` (`~-70 MB` decode/state), `"--max-cache-disk", "8G"` (matching `spec/kv-48k-peak-trim` R4), and exact `--expert-memory` preserving `2,567` slots with the reduced staging buffer.

## Acceptance Criteria

1. Unit tests covering R1–R4 pass (`q8-page-storage`, `expert-store`, `engine-cache`, `prefill-scratch`, `engine`, and `cargo +stable test --offline --locked -p kaplumba-server --bin studio_model_manager`), each sabotage-verified to catch regressions when its fix is reverted.
2. Live `q8` end-to-end A/B parity & benchmark suite passes with zero quality divergence (`temperature: 0` deterministic match across multi-turn chat and judgments), decode throughput within `<= 2–3 tok/s` of baseline, no prefill TTFT regression beyond threshold, and measurable `>= 1.0 GB` additional reduction in peak/idle `memory_actual` & `phys_footprint` (`kv-48k-peak-trim` retained + `q8` rolling/staging/runway/chunk savings).
3. Built binaries deployed to `~/.kaplumba/studio-runtime/engine/splash` (with backup) and `~/.kaplumba/bin/studio-model-manager`, `splash-studio` restarted cleanly, and live `http://127.0.0.1:9321/status` confirms `slots = 2567`, lower `staging_bytes` / `kv.allocated_bytes` / `shared_prefill_bytes`, healthy TTFT, and healthy decode `tok/s`.

## Open Questions

None.
