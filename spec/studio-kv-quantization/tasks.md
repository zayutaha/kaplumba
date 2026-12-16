# Tasks: Studio KV Cache Quantization Control

- [x] T1: Add `KvFormat` (`bf16` / `int8`), proportional `--max-context` (`65536` / `131072` for Splash; `16384` / `32768` for Qwen4), `POST /kv-format`, and unit tests in `crates/server/src/bin/studio_model_manager.rs`.
- [x] T2: Add **KV Cache** selector (`bf16` / `int8`) to Run Settings in `/Users/zayaantaha/.kaplumba/bin/stack-s93/root/server/studio.html` with next-chat deferred reload, live `ctxLen` refresh, and Node tests in `spec/studio-kv-quantization/tests/kv_quant_ui.test.cjs`.
- [x] T3: Build & deploy `studio-model-manager` (backing up existing `~/.kaplumba/bin/studio-model-manager`), verify live `bf16` ↔ `int8` reload and completions on `:18822` / `:18821` / `:9321`, and record sabotage-verified test checks.
