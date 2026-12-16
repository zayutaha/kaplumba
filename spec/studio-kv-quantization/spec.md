# Spec: Studio KV Cache Quantization Control

## Goal

Add a KV cache format control in Splash Studio's **Run Settings** (`bf16` vs `int8` / Q8) that increases available context proportionally (64k tokens for `bf16`, 128k tokens for `int8` on Splash), taking effect starting from the **next chat** by reloading the backend cleanly without disrupting active chats.

## Standing Constraint Lift (`AGENTS.md` §8)

The user explicitly approved lifting the standing "no KV cache quantization" rule for this spec (`2026-12-07`: `1. yes 2. yes 3. yes`).

## Non-Goals / Restrictions

- **No Q6/Q4 KV formats:** `splash` (`runtime/ops/PagedKv.hpp`) only implements `bf16` and `int8`, and no `metal` compiler is installed on this host to build new KV quantization kernels. Do not fabricate or fake `q6`/`q4` options in the UI.
- **No mid-chat interruption:** Changing the KV cache setting in Run Settings while a chat is open must not kill or reload the active chat; it applies on the next new chat (`newChat()` or sending the first turn of a new chat when pending).
- **Loopback / CORS safety:** All model-manager routes remain guarded by `studio_model_manager`'s host/origin CORS middleware.
- **No silent errors:** Reload failures must roll back to the previous working backend state and surface a clear status message.

## Requirements

1. **`studio_model_manager` KV format state & endpoint:**
   - Track `kv_format` (`"bf16"` | `"int8"`, default `"bf16"`) in `Supervisor` and `PublicState` (`GET /status`).
   - Support `POST /kv-format` with `{"kv_format": "bf16" | "int8"}` (validated; 400 on invalid format, 409 if already switching, 200 `{unchanged: true}` if already active, 202 `{switching: true}` otherwise).
   - Launch `BackendKind::Splash` with `--kv-format bf16 --max-context 65536` for `"bf16"` and `--kv-format int8 --max-context 131072` for `"int8"`.
   - Launch `BackendKind::Qwen4Llama` with `--cache-type-k bf16 --cache-type-v bf16 --ctx-size 16384` for `"bf16"` and `--cache-type-k q8_0 --cache-type-v q8_0 --ctx-size 32768` for `"int8"`.
   - Preserve the active `kv_format` across model switches (`POST /select`) and roll back `kv_format` if restart fails.
2. **Studio UI (`studio.html`) Run Settings control:**
   - Add a **KV Cache** selector in **Run Settings** (`#panel`) with two choices:
     - `bf16` → `BF16 (64k context)`
     - `int8` → `Q8 / Int8 (128k context)`
   - Persist selection in `S.kvFormat` (`localStorage`).
   - Show an inline hint noting when a change is pending for the next new chat.
3. **Next-chat deferred reload & context update:**
   - Changing **KV Cache** in Run Settings updates `S.kvFormat` without interrupting the current chat.
   - When the user starts a **new chat** (`newChat()`, or sends the first message of an unstarted chat while `S.kvFormat` differs from the live backend's `kv_format`), trigger `POST /kv-format`, wait for `ready`, refresh `poll()` (so `ctxLen` updates from `65536` to `131072` or vice versa), and warm the prefix (`warmPrefix()`).
   - When `studio.html` boots on a new/empty chat and `S.kvFormat` differs from backend `kv_format`, sync cleanly before first send (or reflect backend `kv_format` accurately).
4. **Verification:**
   - Rust unit tests in `studio_model_manager.rs` covering CLI args (`bf16` vs `int8`), `/kv-format` validation/rollback/conflict, and preserving `kv_format` across model switches.
   - JS unit tests verifying Run Settings persistence, deferred next-chat trigger (not interrupting active chats), and `ctxLen` update.
   - Live integration verification against `:18822` / `:18821` / `:9321`: switch `bf16` → `int8`, verify backend reports `max_model_len` / `ctxLen == 131072` and serves a completion, then restore `bf16` (or keep user's choice cleanly).

## Acceptance Criteria

- All Rust unit tests for `studio_model_manager` pass.
- All Studio JS unit tests pass.
- Live `studio-model-manager` switches between `bf16` (`65536`) and `int8` (`131072`) via `POST /kv-format`, `GET /v1/models` reports the doubled `max_model_len`, and a live chat completion succeeds in `int8` mode.

## Open Questions

None (all confirmed by user on 2026-12-07).
