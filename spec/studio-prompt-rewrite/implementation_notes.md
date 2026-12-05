# Implementation notes

## T0/T1 (2026-12-05)
- Tracked `spec/studio-rich-components/work/{studio.html,studio-assets,skills,studio_gateway.py}` had uncommitted drift; studio.html/assets were byte-identical to deployed, tracked skills were an older longer version than deployed. T0 commit c3333fc5 makes tracked == deployed (baseline).
- Gateway `/studio/tools` also returns a `system` (GUIDANCE in studio_tools.py) that studio.html never reads — dead text; only spec/studio-rich-components/battery.py used it.
- Side gateway (no model): copy of `~/.kaplumba/bin/stack-s93/root/server` in the session scratchpad `sidegw/server`, with studio.html, studio_tools.py and skills symlinked to the tracked work files; started with
  `cd <scratch>/sidegw && PYTHONDONTWRITEBYTECODE=1 ~/.kaplumba/splash-runtime/.venv/bin/python -m server.studio_gateway --backend http://127.0.0.1:9321 --backend-kind splash --host 127.0.0.1 --open-access --port 18823 --model-name local/inkling-2-mini`.
  studio_tools.py changes need a side-gateway restart; studio.html/skills are read from disk per request.
- suite.mjs loads page functions by name from the `<script>"use strict";` block (col-0 declarations), on demand via ReferenceError, in a vm context with stubbed S/caps/TOOLS/etc. Cross-realm gotcha: `e instanceof Error` is false for vm errors — use `e.name`.
- The suite reads studio.html per case: do not edit the work copy while a suite run is going.
- Selftest (`node suite.mjs --selftest`): 16 known-bad answers all caught, 4 good answers pass.
- Inkling "Thinking off" is not a toggle for this model: caps.reasoning_effort=true so requestBody always sends enable_thinking + reasoning_effort from the effort pill (minimal…max). Suite uses effort minimal (≈ off) and high.
- First live baseline sample: C3 (derivative, short context, current prompt) → `\( \)` and `\[ \]` delimiters; the LaTeX failure is not only a long-context problem.
