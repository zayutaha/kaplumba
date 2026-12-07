# Specification: Trim 48k Multi-Turn Memory Peak (`kv-48k-peak-trim`)

## Goal

Eliminate the ~15.97 GB (`14.87 GiB`) memory peak observed during 48k-token multi-turn conversations in Splash Studio (`splash` + `studio-model-manager`), cutting idle/active KV tail bloat and cached follow-up prefill peak by ~1.3–1.5 GiB while keeping 100% lossless bit-exact parity (`bench_kv_opt_ab.py`, `--verify-rows all`), decode `tg/s`, and prompt-cache hit rates intact.

## Non-goals / Restrictions

- **Zero quality loss:** Every change must be 100% mathematically lossless (`temperature: 0`, `--verify-rows all` parity across multi-turn chat and `j32k_logits`).
- **No KV quantization policy changes:** Keep existing `bf16` / `int8` selection in Splash Studio unchanged.
- **No `.metal` kernel edits:** The host lacks `xcrun metal`; keep shaders untouched and build reusing `build/splash.metallib` and `build/host-step.metallib`.
- **Preserve shared prefixes and branch safety:** Never evict `sharedHead` (system prompt) states, `inUse` states, `certainReuse` states, active resume points, or branch-fork states (`children > 1`) during linear thinning.
- **No new hardware / single-model lock rule:** Obey `AGENTS.md` §8 and §10; never run two `splash` processes concurrently.

## Requirements

1. **R1 — Linear-chain state thinning & disk-full tail unpin fallback (`~/.kaplumba/work/kv-opt-lossless`):**
   - When advancing along an unbranched linear chain in a trimmable windowed KV cache, retain `sharedHead` (system prompt head), any branch forks (`kv_.children(block) > 1`), `inUse`/`pinned`/`persisting`/`certainReuse`/`resumePoint` states, and at most the newest linear ancestor state behind the newly published state (plus the tip itself), evicting older superseded interior linear states so `pinned_blocks` does not accumulate ~18 turn tails (~549 blocks).
   - When `Cache::copy()` fails to acquire a `Draw::Cache` SSD slot (disk full) and trimmable-blocked Full pages remain pinned solely by idle uncopyable `StateCache` entries beyond active windows and `hotResumeTail`, unpin/evict the oldest uncopyable non-`sharedHead`, non-`inUse`, non-`certainReuse` tail holders (checkpoints before ordinary states) so `trimWindows` demotes those Full pages to `Slim`.
2. **R2 — Cover cached follow-up turns in compact prefill scratch:**
   - Expand compact cached follow-up prefill row capacity (`kCompactCachedPrefillRows`, 128 -> 512 in `QwenTarget.hpp`) while keeping compact 1-chunk prefill layout so cached follow-up turns of 129–512 tokens use the compact 1-chunk scratch instead of restoring the full `4 × 2048` (~1.10 GiB) `shared_prefill` arena, while preserving full prefill-scratch idle release between requests and during decode.
3. **R3 — Back off optional checkpoint reservations under memory pause / pressure:**
   - Avoid invoking `allocate` / `governor().tryReserve` for purely optional disposable checkpoints (`reserveReplyCapture`, and fresh non-`fromLane` `StateClass::Checkpoint` allocations in `reserveCapture` / `publishStateBoundary`) when `!governor().admits(ClaimClass::Growth)` or after an optional checkpoint refusal in the same request until `resourceEpoch_` advances (memory progress occurs). Always preserve `InUse` (`promptReplayBoundary`) and `fromLane` zero-net recycling paths.
4. **R4 — Bump Splash Studio SSD cache capacity:**
   - Increase `--max-cache-disk` in `/Users/zayaantaha/coding/kaplumba/crates/server/src/bin/studio_model_manager.rs` from `"4G"` to `"8G"` (verified `30 GiB` free on `/`) and update unit test expectations.

## Acceptance Criteria

1. New unit tests in `engine-cache`, `prefill-scratch`, and `engine` test suites verify R1–R3, each sabotage-verified to fail when the fix is reverted/disabled.
2. Existing suites pass without regression:
   - `~/.kaplumba/work/kv-opt-lossless/build/engine-tests/engine`
   - `~/.kaplumba/work/kv-opt-lossless/build/engine-tests/engine-cache`
   - `~/.kaplumba/work/kv-opt-lossless/build/engine-tests/prefill-scratch ~/.kaplumba/work/kv-opt-lossless/build/splash.metallib`
   - `cargo +stable test --offline --locked -p kaplumba-server --bin studio_model_manager`
3. End-to-end verification via `python3 /Users/zayaantaha/coding/kaplumba/spec/inkling-kv-residency/bench_kv_opt_ab.py` passes `7/7` chat turns MATCH and `j32k_logits` BIT-EXACT, with lower peak/idle memory and no decode throughput regression.
4. Rebuilt binaries deployed to `~/.kaplumba/studio-runtime/engine/splash` (with backup) and `~/.kaplumba/bin/studio-model-manager`, Studio restarted, and live `/status` confirms `--max-cache-disk` `8G` and healthy metrics.

## Open Questions

None.
