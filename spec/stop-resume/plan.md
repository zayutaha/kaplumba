# Plan: stop-resume

## Touchpoints

| Layer | File | Change |
|---|---|---|
| Backend | `~/.kaplumba/studio-runtime/server/frontend.py` | `_turn_tokens(messages, tokens, user_opening, head, generation)`; `RenderedPrompt.turn_tokens`; job field |
| Backend | `backend.py`, `protocol.py` | carry `turn_tokens`; encode after `head_tokens`; `PROTOCOL_VERSION = 18`; validation |
| Engine | `runtime/engine/Protocol.{hpp,cpp}`, `NativeRuntime.cpp`, `Types.hpp` | `turnTokens` field, version 18, decode/validate, goldens |
| Engine | `runtime/engine/Engine.cpp/.hpp` | `turnBoundary()`; non-disposable boundary in `configureDraftStatePlan`; `keepsCheckpoint` includes it; settle(): stop before output → `cache_.keepStoppedTurn(...)` |
| Engine | `runtime/engine/Cache.cpp/.hpp` | stopped-before-output: keep deepest state ≤ turn boundary, tip = that block; after `endRequest`, erase the request's tail beyond it |
| Page | `~/.kaplumba/bin/stack-s93/root/server/studio.html` (+ mirror) | stop with no assistant output → remove user msg, restore composer text/files |

Engine work in `~/.kaplumba/work/multi-tab-kv` (branch `multi-tab-kv`, = live + multi-tab-kv). Deploy needs a Studio restart (backend Python changed + engine binary).

## Version skew

Backend v18 refuses an engine without this change (and vice versa). Anyone deploying a `splash` built elsewhere must merge branch `multi-tab-kv` first. Recorded in notes and the final report.

## Tasks → requirements

T1 R2 engine protocol; T2 R3/R4 engine; T3 R1/R2 backend; T4 R5 page; T5 deploy + live R6.
