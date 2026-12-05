# Studio boot warm-up

## Goal
When Studio loads, the model reads the shared start of every request (system prompt + tool definitions, ~2,300 tokens) before the user can type, so the first message of a new chat does not show "Reading 2,758 new tokens". Metric: TTFT of the first message after load.

## Restrictions
- No change to what the model sees (same bytes as a real first message; prefix reuse only).
- Never lock the user out: show the page if the warm-up fails or exceeds 120 s.
- No model restart, no server change.

## Requirements
- R1 After the engine is ready, the page sends one prefill-only request built by requestBody for an empty chat (current toggles/effort), before revealing the chat UI.
- R2 A full-screen "Getting ready…" cover with progress shows until R1 finishes (or fails/times out); then it fades out.
- R3 New empty chat + toggle/effort change re-warms the prefix in the background (warmChatNow with no messages).
- R4 First message after load reads only the new turn (note + user text), not the system prompt/tools.

## Acceptance
- Browser: cover visible at load, gone after warm; server log shows the warm request with cached≈0 then the first real send with cached ≥ 2,000.
- Live first message in a new chat: "new tokens" < 400.

## Open questions
- None.
