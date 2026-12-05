# Implementation notes

## T1
- models.json: Inkling `reasoning.efforts` gets {"id":"instant","label":"Instant"} first (4-line splice; a JSON round-trip reformatted the whole file, so do not rewrite models.json with JSON.stringify).
- requestBody: effort "instant" → chat_template_kwargs.enable_thinking=false + reasoning_effort "none"; other stops unchanged (`enable_thinking:true`, effort id). Checked per stop with a vm harness extracting effortNow/requestBody from studio.html (scratch bodies.mjs): instant {"enable_thinking":false} none; minimal…max {"enable_thinking":true} <id>.
- Found: syncPills forces `S.think = true` whenever caps.thinking (studio.html ~3003), so the old "Instant" preset could never reach the `!S.think` branch. The stop bypasses S.think.
