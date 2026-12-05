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

## T2 baseline (old prompt, effort minimal, 2 runs + 1 unsaved run) — results/t2-baseline.{log,jsonl}
- 14/24 passing. Reproduced every user complaint: C9 "explain a refrigerator" → unrequested draw_svg; C7 comparison → render_component (twice) instead of a Markdown table; C3/C10/C12/C4 math in `\( \)` / `\[ \]`; C12 academic question with Search on → no search (keyword router's policy said "routine lookup" but model skipped); C1 one run without a source link.
- Checker bugs found by the baseline (fixed before T3 run): `$$…$$` multi-line display math was not counted as math (C4 false fail), and C2's power regex rejected `+5\ \text{D}`. Selftest still passes after the fix.
- `--stability` (no model): turn N+1 request starts with turn N byte-for-byte; typed-draft request == real send; system prompt independent of toggles. Sabotage-proven 3 ways: random note text → "draft differs"; system prompt varying with Search → "system prompt depends on…"; note only on the newest turn (the literal "newest message only" design) → "turn 2 does not start with turn 1". The old page cannot run this check (no studioUserMessage), and by construction it rewrote earlier turns' `_studioPolicy` in requestMessages (a prefix-reuse breaker).
