# Plan

## Architecture and data flow

Studio keeps the full message history in the browser, serializes it to the chat endpoint, and the server renders that history into token IDs. Image placeholders are expanded into image-token spans carrying content digest and grid identity. The native cache compares exact token blocks plus image identity and salt, then resumes from a saved native state. The fix must preserve this pipeline and address the first proven point where an unchanged prefix is lost.

## Touchpoints

- `~/.kaplumba/bin/stack-s93/root/server/studio.html` (live) and `~/.kaplumba/dev/wt-rebuild/server/studio.html` (source worktree): Unsloth-style Studio's `requestMessages()` builds the stable system prefix, serializes images, and chooses the rolling history window. Keep the Search/Tools policy in hidden per-user-turn metadata and emit it as a system message immediately before that turn.
- `server/studio_gateway.py`: live Studio gateway serves `studio.html` from its source directory and proxies `/v1/chat/completions` to the running model server.
- `server/frontend.py`, `server/chat_messages.py`: image request parsing, rendering/token expansion and `ImageSpan` construction.
- `runtime/engine/Cache.cpp`, `runtime/engine/Engine.cpp`, `runtime/engine/EngineMemory.cpp`, and related cache tests: exact prefix matching, state capture, lookup, or pressure behavior.
- `dev/tests/server/` and `dev/tests/engine/`: regression fixtures for serialized image follow-ups and native cache state reuse.

## Interfaces and storage

No public API, protocol, or model/cache disk format changes are planned. The browser's existing local chat object gets an optional `_studioPolicy` field on each new user turn; it records the tool state used for that request and stays invisible in message rendering. Prompt serialization emits this instruction as a system message before its owning user turn, keeping every earlier turn byte-for-byte stable. On the first continuation of an old chat, migrate only the latest prior user turn and the current turn. Keep the existing token IDs, `ImageSpan` digest/grid fields, and cache salt semantics. No persistent KV writes or new cache budget are allowed.

## Sequence

1. T1: Reproduce the image follow-up through Studio request construction and engine fixtures; identify whether history/token identity or native state retention causes the miss.
2. T2: Store the compact per-turn Search/Tools policy in hidden local chat metadata and serialize it immediately before that turn as a system message. Add backward-compatible migration for the latest old turn and prompt-construction regression tests.
3. T3: Run the UI and server tests and an isolated gateway image-follow-up check using the exact Studio request shape; confirm nonzero native `reused_tokens` beyond the static system prefix.

## Risks and fallbacks

- Existing aggregate counters can conflate image requests with unrelated recent requests. Use a paired, isolated sequence or deterministic engine fixture.
- KV block hits are not proof of native state reuse; acceptance uses `reused_tokens`.
- Image tokens increase the request's working memory and may expose state-capture pressure. If that is the root cause, make a bounded memory-neutral policy change only if it preserves reclamation progress and exact state identity; otherwise report the specific memory limit without claiming a fix.
- A completed answer may have no retained checkpoint through its final generated tokens. Reuse starts at the longest published checkpoint, so a small tail may be recomputed even when earlier conversation history is reused.
- An older-turn edit necessarily changes following context and is outside this scope.

## Requirement-to-task mapping

| Requirement | Task |
|---|---|
| Exact unchanged token/image/salt prefix | T1, T2 |
| Nonzero native state reuse | T1, T2, T3 |
| Honest memory-pressure behavior | T1, T3 |
| Existing Studio image/chat flow | T1, T3 |
| No quality/KV change | T2, T3 |
