# Implementation Notes: Studio KV Cache Quantization Control

- Spec opened after explicit user confirmation (`2026-12-07`: `1. yes 2. yes 3. yes`) lifting `AGENTS.md` §8 no-KV-quantization constraint for `int8` (Q8) in Studio.
- `PagedKv.hpp:18` defines `enum class Format : uint32_t { Int8 = 1, BFloat16 = 2 };`.
- `studio_model_manager.rs` currently spawns `Splash` with `--max-context 65536 --kv-format bf16`.
- T1: `cargo +stable test --offline --locked -p kaplumba-server --bin studio_model_manager` passed 11/11 tests.
- T2: `node --test spec/studio-kv-quantization/tests/kv_quant_ui.test.cjs spec/studio-memory/tests/studio_memory.test.cjs` passed 17/17 tests (3 KV UI + 14 Studio Memory). Sabotage check replacing `newChat` pending KV check with `if (false)` failed as expected (`exit=1`).
- T3: Built release binary (`target/release/studio_model_manager`), backed up `~/.kaplumba/bin/studio-model-manager` to `~/.kaplumba/bin/studio-model-manager.bak-pre-kvquant`, installed release binary, restarted `splash-studio`, and verified live `bf16` (`65536`) -> `int8` (`131072`) + chat completion + rollback back to `bf16` (`65536`).
