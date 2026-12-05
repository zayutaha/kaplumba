# Plan
- `work/studio.html`: `#bootCover` div after `<body>` + CSS; `warmPrefix()` (memoized promise) = requestBody(toolSchemas(), {msgs:[]}, ".") → runPrefill (existing prefill-only lane, progress events) with 120 s timeout; poll() calls it once `ready && model`; cover text from prompt_progress; `bootDone()` hides cover. warmChatNow(): if chat has no msgs → re-run prefix warm (non-blocking, no cover).
- Deploy: copy studio.html (per-request read; no restart).
- R1,R2 → T1; R3 → T1; R4 → T2 (measure on live).
