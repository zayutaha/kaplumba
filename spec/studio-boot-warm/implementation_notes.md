# Implementation notes
- Shared start = system prompt + 8 tool schemas: tools alone are 1,729 tokens (4,487 JSON chars; render_component 1,577 chars is the largest), bare chat 14. User saw "Reading 2,758 new tokens" on the first message after the 10:25 restart (cold).
- T1: `warmPrefix()` posts requestBody(toolSchemas(), {msgs:[]}, ".") with `_splash_prefill_only`; `bootGate()` runs from poll() once ready&&model; `#bootCover` hides on finish/failure, hard fallback 180 s. warmChatNow() on an empty chat now warms the prefix (was a no-op).
- Side gateway browser check: cover at load, gone after 1.6 s (prefix already warm: input 2,315 cached 2,304). Live (18821) same, 0.96 s, request 19. Cold case (after a restart) not reproduced here: expected ~4 s behind the cover at ~600 tok/s.
- Deployed studio.html only (backup studio.html.pre-bootwarm-*); page is read per request, no restart.
