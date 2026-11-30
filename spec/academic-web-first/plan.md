# Plan

## Architecture and data flow

Studio receives its fixed tool guidance from `studio_tools.py` through `/studio/tools`; the browser adds that text to the conversation system prompt. The `search` guidance is included when the web-search tool group is offered. A short, explicit academic route will be added there, while the non-academic search rule stays as-is. The `web-research` skill will explain the same route so a skill read cannot contradict the system guidance. Search availability remains controlled by the existing Search toggle.

## File touchpoints

- `spec/studio-rich-components/work/studio_tools.py`: `GUIDANCE["search"]` supplies the fixed system-prompt text.
- `spec/studio-rich-components/work/system_prompt_short.txt`: canonical readable copy of the assembled prompt.
- `spec/studio-rich-components/work/skills/web-research/SKILL.md`: query/read/citation behavior and academic route.
- Live copies under `~/.kaplumba/bin/stack-s93/root/server/`: deployed after a timestamped backup; restart the Studio manager/gateway so the new prompt is served.

## Sequencing

1. T1: update the prompt text and web-research skill in the work copy; verify both agree and the prompt stays fixed/static.
2. T2: back up live copies, deploy them, restart the managed Studio stack, and check `/studio/tools` returns the new guidance while `/v1/models` is ready.

## Risks and fallbacks

- Search may be disabled by the user's existing toggle. Preserve that policy; the model must not claim it searched in that case.
- Search results may not contain a complete derivation. Continue searching/reading; if no source supports the requested steps, say that rather than inventing them.
- Restarting the manager reloads the model as well as the gateway; do this only when no request is active. The browser stays open and the existing backend lock remains the serialization mechanism.

## Requirement-to-task mapping

- R1–R5 → T1.
- R6 → T1 and T2 (preserve available-tool policy and verify runtime guidance).
- Deployment acceptance → T2.
