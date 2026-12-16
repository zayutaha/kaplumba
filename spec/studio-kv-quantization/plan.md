# Plan: Studio KV Cache Quantization Control

## Architecture & Data Flow

```text
Run Settings (#kvFormat select)
  └─ user changes "bf16" <-> "int8"
       └─ updates S.kvFormat in localStorage + shows "Applies on next new chat" hint
          (active chat continues uninterrupted on live backend)

Next New Chat (newChat() / first send on empty chat when S.kvFormat != liveKvFormat)
  └─ POST http://127.0.0.1:18822/kv-format {"kv_format": S.kvFormat}
       └─ studio_model_manager:
            1. waits up to 120s for active requests == 0
            2. stops gateway + backend
            3. starts backend with:
                 Splash:     --kv-format bf16 --max-context 65536
                          or --kv-format int8 --max-context 131072
                 Qwen4Llama: --cache-type-k/v bf16 --ctx-size 16384
                          or --cache-type-k/v q8_0 --ctx-size 32768
            4. restarts gateway, rolls back on failure
  └─ studio.html polls /status until ready -> calls poll() (updates ctxLen) -> warmPrefix()
```

## File Touchpoints

1. `crates/server/src/bin/studio_model_manager.rs`
   - Current: hardcodes `--max-context 65536 --kv-format bf16` for `Splash` and `--ctx-size 16384 --cache-type-k/v bf16` for `Qwen4Llama`.
   - Change: add `KvFormat` enum (`Bf16`, `Int8`), store `kv_format` in `Supervisor` & `PublicState`, add `POST /kv-format`, parameterize `spawn_backend`, and add unit tests.
   - Note: rebuild `studio-model-manager` binary and install to `~/.kaplumba/bin/studio-model-manager` (backing up the existing binary first).
2. `/Users/zayaantaha/.kaplumba/bin/stack-s93/root/server/studio.html`
   - Current: `#panel` has Preset, System Prompt, Sampling, Speed, Connection. No KV cache control.
   - Change: add KV Cache selector in `#panel` (under Speed or its own Run Settings section), track `liveKvFormat` from `MODEL_MANAGER /status`, defer backend reload until `newChat()` (or first send on an empty chat if still pending), refresh `poll()` + `ctxLen` + `warmPrefix()`, and show clear toast/status while reloading.
3. `spec/studio-kv-quantization/tests/kv_quant_ui.test.cjs`
   - Node VM unit tests exercising the new `studio.html` KV cache settings, deferred reload on next chat, active-chat non-disruption, and `ctxLen` update.

## Risks & Fallbacks

- **`int8` context fit in `17G` memory:** Based on measured `splash` logs (`4,426 MiB` KV budget at `17G`, `6 MiB` per 32-token page in `bf16` -> `3 MiB` in `int8`), `131,072` tokens requires `4,096` pages × `3 MiB`? Wait: `4,096 × 3 MiB = 12,288 MiB`? Let's check exact page math in `stock.log`: `2914 pages / 93248 tokens` (`6291456` bytes = `6.00 MiB` -> wait: `2914 * 6 MiB` would be `17,484 MiB`, which exceeds `4,426 MiB`! Why did `stock.log` say `4426 MiB` for `2914` pages? Because in `Inkling-2`, Full KV pages are 6 MiB (`289` pages max = ~1,734 MiB) and **Slim** pages past the 1,024 window are **1.00 MiB** (`kv_alloc` at 32k is only ~1,368–1,620 MiB)!). We will test `splash` live at `--kv-format int8 --max-context 131072` in T4 to confirm exact startup and context capacity!
- **Rollback safety:** If `splash` fails to start with the new format, `start_with_rollback` restores the previous backend and `kv_format` cleanly.

## Requirement → Task Mapping

- Req 1 → T1 (`studio_model_manager.rs` + unit tests)
- Req 2 & 3 → T2 (`studio.html` UI + deferred reload + JS tests)
- Req 4 → T3 (live end-to-end verification + deploy binary)
