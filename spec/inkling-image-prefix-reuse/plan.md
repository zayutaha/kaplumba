# Plan

## Architecture and data flow

Studio keeps the full message history in the browser, serializes it to the chat endpoint, and the server renders that history into token IDs. Image placeholders are expanded into image-token spans carrying content digest and grid identity. The native cache compares exact token blocks plus image identity and salt, then resumes from a saved native state. The fix must preserve this pipeline and address the first proven point where an unchanged prefix is lost.

## Touchpoints

- `server/chat.html`: existing image attachment and `requestMessages()` history serialization; change only if a regression demonstrates it drops or rewrites earlier messages.
- `server/frontend.py`, `server/chat_messages.py`: image request parsing, rendering/token expansion and `ImageSpan` construction.
- `runtime/engine/Cache.cpp`, `runtime/engine/Engine.cpp`, `runtime/engine/EngineMemory.cpp`, and related cache tests: exact prefix matching, state capture, lookup, or pressure behavior.
- `dev/tests/server/` and `dev/tests/engine/`: regression fixtures for serialized image follow-ups and native cache state reuse.

## Interfaces and storage

No public API, protocol, or disk format changes are planned. Keep the existing token IDs, `ImageSpan` digest/grid fields, and cache salt semantics. No persistent writes or new cache budget are allowed.

## Sequence

1. T1: Reproduce the image follow-up through Studio request construction and engine fixtures; identify whether history/token identity or native state retention causes the miss.
2. T2: Add an engine regression test for a text-only completed turn followed by an image-bearing turn. Change runtime behavior only if T1 reproduces a runtime defect.
3. T3: Run relevant tests and an isolated Studio chat API image-follow-up check; record cache counters and limitations.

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
