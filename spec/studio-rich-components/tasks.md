# Tasks
- [x] T1 research (agent): research_generative_ui.md (web + our code). Output: how the big products do it, how ours works, recommended component list with JSON schemas, when-to-use rules.
- [x] T2 components: schemas in studio_tools.py, renderer widgets.js/widgets.css, unit tests, Firefox screenshots light/dark.
- [x] T3 skills + system prompt shortened to <= ~600 chars; skills "rich-answers" (+ others the old prompt covered: search, python/terminal, svg/chart).
- [ ] T4 prompt battery on Inkling (should-use / should-not-use / tool-vs-skill), pass rate, TTFT and prefix-stability check.
- [ ] T5 swap into the live page with a backup; final Firefox run.

## Round 2 (after research_generative_ui.md, 2026-11-29)
Work happens on COPIES: `spec/studio-rich-components/work/` (copy of studio.html, studio_tools.py, skills/, studio-assets/ from ~/.kaplumba/bin/stack-s93/root/server) and a second gateway on port 18822 started from the copy against the running engine (:9321). Never edit the live files; the coordinator swaps in at T5.
- [ ] T2 (agent A: components) files: work/studio_tools.py (render_component tool + strict per-component schemas + friendly field-naming errors, keep render_widget working as an alias), work/studio-assets/widgets.js + widgets.css (renderer, light/dark, a11y, streaming-safe: no layout shift), the single hook in work/studio.html, unit tests (tests/ in this spec folder), Firefox screenshots of every component in light and dark (evidence/). Use research_generative_ui.md section 3 (14 components, drop checklist/quote unless needed).
- [ ] T3 (agent B: prompt + skills + battery) files: work/skills/** (rich-answers + the skills the old prompt content moves to), work/system_prompt_short.txt (<= ~600 chars) and the place it is wired in work/studio_tools.py ONLY the `system` text constant (agent A owns the rest of that file: coordinate by editing only that constant), battery harness `battery.py` + `battery_cases.json` (research section 6) in this folder (test script, Python allowed: test/helper only).
- [ ] T4 coordinator: run the battery on the real Inkling model for the 3 arms, TTFT and prefix-stability check, then T5 swap-in.

- [x] T5 swap-in done 2026-11-29 (backup ~/.kaplumba/bin/backup-pre-rich-components-20261129-205614; live smoke + 6 PDF scenarios pass, evidence/demo-live.log, ../studio-pdf-attachments/evidence/scen-run6-live-richprompt.log).
- [ ] T4 full 72-case battery on the final build (3 arms, effort high, 3 samples) remains open. The interrupted two-arm run logged 27 scored responses, all on prompts that called for components. See `evidence/battery-final.log`.
