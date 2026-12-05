# Plan

## Where the instructions live today
- `spec/studio-rich-components/work/studio.html` (tracked; deployed copy at
  `~/.kaplumba/bin/stack-s93/root/server/studio.html`, identical as of 2026-12-05):
  `studioSystemPrompt` (~1584), `studioControlPolicy` (~1576), `FORMAT_REMINDER`/`toolContent` (~1569),
  keyword routing `sourceLookup`/`academicQuestion`/`academicFollowUp`/`academicTurn` (~1487-1515),
  per-turn `_studioPolicy` injection in `requestMessages` (~1597-1646), blocked-tool text `toolOff` (~1522),
  find_urls mode/clarification schema patch in `toolSchemas` (~1471).
- `spec/studio-rich-components/work/studio_tools.py` (= deployed `server/studio_tools.py`): tool schemas.
- Skills: deployed `server/skills/*/SKILL.md`. The tracked `work/skills` copies have drifted from deployed;
  the deployed ones are the baseline.

## Design
- System prompt = `STUDIO_PROMPT` constant + custom prompt. Sections: role & length; formatting (Markdown,
  LaTeX always, format follows content, Q+A for extraction); tool use (search policy, visuals only on
  explicit request, code only when needed); skills one line. No date, no toggles.
- Reminder: a `role:"system"` message placed immediately before each user turn (same slot the old policy
  used, so the chat template already handles it), text decided once at send time and stored on the
  message (`_studioNote`). Contents: date + one-line format reminder + optional state note
  (deep-search follow-up). Old chats with `_studioPolicy` replay their stored text unchanged.
- Blocked tool result: "Web search is turned off by the user. Do not call it again; answer from your own
  knowledge and say the answer was not checked online." Same pattern for code tools.
- Prompt code between `/* STUDIO-PROMPT-BEGIN */ … /* STUDIO-PROMPT-END */` markers so the test harness
  can extract and execute the real functions.
- Tool schemas served by the gateway; test via a **side gateway** on port 18823 started from a copy of the
  server dir with the new studio_tools.py/skills, `--backend http://127.0.0.1:9321` (no model load).
  Deploy = copy files + restart only the 18821 gateway process (model untouched).

## Test harness (`spec/studio-prompt-rewrite/suite.mjs`, Node)
- Extracts the marked block from studio.html, builds messages exactly like the page, gets tools from the
  side gateway, streams `/v1/chat/completions`, runs a tool loop: find_urls/read_page return fixed stub
  results (deterministic, no network), render_component/read_skill/draw_svg go to the gateway's real
  `/studio/tool` validation, python is stubbed.
- Deterministic checkers per case (LaTeX, table, tool calls, length, Q+A). `--selftest` feeds known-bad
  answers to each checker and must fail them (sabotage proof).
- Live requests serialized with a `shlock` lock file `~/.kaplumba/jobs/studio-live.lock` shared with the
  TTFT agent.
- Long-context case: synthetic prior conversation of ~32k tokens (real Q&A text turns with stored
  reminders), then the math question.

## Sequencing
Harness + checkers first (measure the old prompt as baseline), then add prompt pieces one at a time,
running the relevant cases after each: formatting → length → tools/search → visuals → reminder → tool
descriptions → skills → removal of keyword routing → full suite ×5, Thinking off and on → deploy.

## Risks
- The model ignores a rule at long context → reminder wording iterated; measured, not assumed.
- Removing routing changes deep-search/quick-answer flows → `spec/studio-deep-search` browser tests rerun.
- Existing component tests assert old prompt text → update those assertions, documented.
- TTFT agent shares the model → lock file; timing numbers from this suite are not TTFT evidence.

## Requirement → task
R1 T3,T4 · R2 T5 · R3 T8 · R4 T6 · R5 T7 · R6 T7 · R7 T1,T2 · R8 T9,T10
