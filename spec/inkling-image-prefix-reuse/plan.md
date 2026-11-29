# Plan

## Architecture and data flow

Studio keeps the full message history in the browser, serializes it to the chat endpoint, and the server renders that history into token IDs. Image placeholders are expanded into image-token spans carrying content digest and grid identity. The native cache compares exact token blocks plus image identity and salt, then resumes from a saved native state. The fix must preserve this pipeline and address the first proven point where an unchanged prefix is lost.

## Touchpoints

- `server/studio.html`: Unsloth-style Studio's `requestMessages()` builds the stable system prefix, moves the Search/Tools control policy, serializes images, and chooses the rolling history window. Keep the policy change local to the newest user turn.
- `server/studio_gateway.py`: live Studio gateway serves `studio.html` from its source directory and proxies `/v1/chat/completions` to the running model server.
- `server/frontend.py`, `server/chat_messages.py`: image request parsing, rendering/token expansion and `ImageSpan` construction.
- `runtime/engine/Cache.cpp`, `runtime/engine/Engine.cpp`, `runtime/engine/EngineMemory.cpp`, and related cache tests: exact prefix matching, state capture, lookup, or pressure behavior.
- `dev/tests/server/` and `dev/tests/engine/`: regression fixtures for serialized image follow-ups and native cache state reuse.

## Interfaces and storage

No public API, protocol, or disk format changes are planned. Keep the existing token IDs, `ImageSpan` digest/grid fields, and cache salt semantics. No persistent writes or new cache budget are allowed.

## Sequence

1. T1: Reproduce the image follow-up through Studio request construction and engine fixtures; identify whether history/token identity or native state retention causes the miss.
2. T2: Keep the dynamic control policy on only the newest user turn in `server/studio.html`, so a new message or image does not move an earlier prompt token. Add a prompt-construction regression test.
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
