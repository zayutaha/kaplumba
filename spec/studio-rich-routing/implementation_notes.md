# Implementation notes

The current prompt includes steps and numbers among unconditional display triggers. The render tool says to read the skill when unsure, and the skill treats list length as a deciding factor. Fix the routing decision at all three points.

Luna updated the guidance, component description and skill in an isolated worktree through cxjob. The coordinator removed the remaining “when unsure” skill invitation, shortened the guidance, synchronized the reference files with the effective guidance, and replaced the browser's broad display instruction with a statement of availability. Saved turns drop the exact obsolete instruction when sent, preserving the original switch decisions.

Luna checked Python syntax and tool modes 0 and 1. The coordinator checked the actual browser control policy with both switches off and checked the former suffix in a saved turn. The original Python configuration fails the routing wording check at the tool's “when unsure” invitation, and the updated configuration passes.

Final isolated smoke via battery.py at low effort, one sample per case, against the running Inkling engine with optional code tools off. NQ (10 questions), NS (worked circuit solution), and NB (eight bullets) all used Markdown with zero calls. SD produced a valid chart and repeated some data in prose. SV produced a valid flowchart. The two visual cases rendered directly without reading the skill. The routing result was 5/5. The display quality scorer marked the chart down for duplicated text.

Live rollout copied studio_tools.py, studio.html, and skills/rich-answers/SKILL.md to the installed gateway. Backup is ~/.kaplumba/bin/backup-rich-routing-20261130-070216.xFTOAM. The first detached start answered briefly and then exited with the command session. Restarted the gateway through the existing launcher in the kaplumba-studio-rich-routing tmux session. API PID 46523 on port 9321 remained in place. Verified gateway health, served page bytes, tool guidance and skill endpoint. Repeated NQ and NS through live port 18821 with all tools available. Both returned Markdown with zero calls.

Reproduce the live samples with python3 spec/studio-rich-components/battery.py --port 18821 --cases spec/studio-rich-routing/cases.json --effort low --ids NQ,NS --out /tmp/rich-routing-smoke.json. The battery tests API tool calls and success responses. The separate JavaScript policy check covers the tools toggles and old saved policy text.

## Split display guides

The earlier correction was too restrictive for useful rich lists. T3 gives Inkling a positive reason to render practical checklists, plans and choices without requiring an explicit visual request, while preserving worked solutions and question sets as Markdown. The server catalog maps all 22 native components exactly once: 5 data displays in charts, 8 list or reading components in structured-guides, and 9 diagram types in diagrams. SVG illustration guidance stays separate. The retired rich-answers entry is removed from the skill directory.

First pass found three concrete sources of friction: redundant list_skills for known guide IDs, a flowchart ID beyond 16 characters, and a card fact beyond 40 characters. Updated discovery wording and taught the field limits in the matching guides.
