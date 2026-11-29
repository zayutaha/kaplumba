# Plan
Facts to confirm in R1 (do not assume): tool `render_widget` in ~/.kaplumba/bin/stack-s93/root/server/studio_tools.py (~line 116, validators ~line 484), system prompt text ~line 283 (2,954 chars served by /studio/tools), skills in .../server/skills, renderer in studio.html.
Design: components live in NEW files served from studio-assets (widgets.js, widgets.css) so they can be developed and tested without editing studio.html; studio.html gets one `<script>`/`<link>` hook. The tool schema (studio_tools.py) validates the JSON; the renderer draws it. System prompt shrinks to a few sentences + "use list_skills/read_skill when ...".
Sequencing: T1 research -> T2 component schema/renderer in a COPY of the page assets -> T3 skills + short prompt -> T4 battery on real model -> T5 swap-in.
Risks: the model overusing widgets; prefix cache break if the prompt changes per turn; streaming partial JSON in tool args; theme contrast.
