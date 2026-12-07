# Technical Plan: `studio-zero-recompute`

## Architecture & Touchpoints

- **UI (`studio.html`):**
  - `requestMessages`: pure/read-only by default (`commitWindow = false`); only `send` passes `commitWindow = true` with hysteresis (`~0.65 * maxContext`).
  - `apiMessages`: clean up partial tool calls/unpaired `tool_calls` on stopped turns without injecting `'Stopped.'`.
  - `_proxy_force_answer`: call `POST /v1/chat/answer-now` with active `request_id` while keeping the SSE stream open; remove `/apply-template` + `/v1/completions` fallback.
- **Gateway & Python Server (`studio_gateway.py`, `server.py`, `backend.py`, `runtime.py`):**
  - Forward `/v1/chat/answer-now` (loopback/same-origin guarded) to backend `AnswerNowFrame` / control message.
  - Propagate client socket close on warm-up requests to backend cancel immediately.
- **Engine (`NativeRuntime.cpp`, `Engine.cpp`, `Runtime.cpp`, `Cache.cpp`, `StateCache.cpp`):**
  - Add `AnswerNow` control frame -> `Engine::answerNow(requestId)` -> `Runtime` sets forced `thinkingCutoff` on the live lane (queued if in prefill, idempotent if already past reasoning).
  - On `Engine::cancel(id)`, flush complete `32`-token blocks and retain `floor(tokens / 32) * 32` checkpoint when valid.
  - Protect active/longest chat's `resumePoint` from being overwritten by short side requests.

## Tasks

- T1: `studio.html` side-effect-free `requestMessages`, `c.win` hysteresis, clean Stop `apiMessages`.
- T2: `studio.html` + `studio_gateway.py` warm-up abort propagation & matching reuse.
- T3: Live-lane Answer Now end-to-end (`studio.html` -> `studio_gateway.py` -> `server.py` -> `Engine`/`Runtime.cpp`).
- T4: Stop `32`-token checkpoint retention + `resumePoint` protection + start/miss logging (`Engine.cpp`/`Cache.cpp`/`StateCache.cpp`).
- T5: Unit tests, `bench_kv_opt_ab.py` parity gate, and 7-scenario live stress-test suite.
