# Tasks

- [x] T1 — Updated the fixed academic search guidance and `web-research` skill in `spec/studio-rich-components/work/`; synchronized `work/system_prompt_short.txt`. Node assertions passed for academic routing, sourced steps, explanation, no memory-solving, preserved non-academic rule, and Search-toggle policy; `git diff --check` passed. Commit `a336f16f`.
- [x] T2 — Backed up live `studio_tools.py` and `skills/web-research/SKILL.md`, deployed the first source-first wording, restarted the manager, and verified `/studio/tools` served the revised prompt and `/status` reported the original Inkling ready. Backup: `~/.kaplumba/bin/backup-academic-web-first-20261130-104949`. Evidence recorded in commit `0891c8e7`.
- [~] T3 — Partial research completed: 14 full pages across 10 sites/five subject families were measured, but this does not meet the 60-answer-level target and cannot establish a per-answer cap. Evidence: `evidence/page-sample.csv`, `evidence/page-budget-report.md`, `evidence/research-agent-notes.md`. Continue sampling before choosing N.
- [x] T4 — Implement and deploy the immediate academic route while T3 research runs: “solve this” triggers sourced search, academic web calls work when Search is off, ordinary searches remain prohibited by the per-turn policy, prompt refreshes before each send, and academic turns use `reasoning_effort=minimal` with hidden internal reasoning but complete explained answers. Files: `work/studio_tools.py`, `work/system_prompt_short.txt`, `work/skills/web-research/SKILL.md`, `work/studio.html`. Test routing, toggle behavior, same-tab refresh, effort value, and a real academic answer; record backup and results.
- [ ] T5 — After reviewing T3 evidence, enforce the measured per-page token cap for single-URL and multi-URL `read_page`, preserve continuation offsets, and update the system prompt/skill with N. Files: `work/studio_tools.py`, `work/system_prompt_short.txt`, `work/skills/web-research/SKILL.md`, relevant tests. Test exact token boundaries, multi-page reads, continuation, and no truncation of complete sourced answers within the measured coverage target. Back up/deploy and recheck the live Studio.

- [x] T4 follow-up — Apply the backend reasoning budget to Inkling, cover image-only turns, remove conflicting Search-off policy wording, and verify the served UI's image route with actual reasoning-token counts.

T4 evidence is recorded in this commit. The image smoke verifies the actual reasoning budget. Same-tab version changes to the browser code require a reload.

- [x] T6 — Expose the Quick answer pill in `work/studio.html`, remove automatic reasoning limits, and verify both request modes, setting persistence and academic search independence before deploying.

- [x] T7 — Keep explicit lookup turns on web sources in `work/studio.html`. Verify the screenshot's wording gets web search and page reads without Terminal or Python, and verify ordinary code turns retain those tools.

- [x] T8 — Connect Quick answer to the source-only turn prompt and tool guard in `work/studio.html`. Check both pill settings and explicit lookups independently.

- [x] T9 — Keep the cached prompt prefix stable across composer tool toggles and add a live cache regression that fails against the previous page.
