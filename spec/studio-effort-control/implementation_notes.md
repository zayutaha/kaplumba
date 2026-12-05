# Implementation notes

## T1
- models.json: Inkling `reasoning.efforts` gets {"id":"instant","label":"Instant"} first (4-line splice; a JSON round-trip reformatted the whole file, so do not rewrite models.json with JSON.stringify).
- requestBody: effort "instant" → chat_template_kwargs.enable_thinking=false + reasoning_effort "none"; other stops unchanged (`enable_thinking:true`, effort id). Checked per stop with a vm harness extracting effortNow/requestBody from studio.html (scratch bodies.mjs): instant {"enable_thinking":false} none; minimal…max {"enable_thinking":true} <id>.
- Found: syncPills forces `S.think = true` whenever caps.thinking (studio.html ~3003), so the old "Instant" preset could never reach the `!S.think` branch. The stop bypasses S.think.
## T2
- Pill: `#effortPill.pill.effort` = level label + chevron (no icon; no `io` class, because `.crow .pill.io span` hides labels). `#modelBtn` always visible (was hidden when the effort pill showed).
- Popover: centered level name; `.ep-track` (30 px, radius 99) with `.ep-fill` (width = 26px + (100%-26px)·f), one `.ep-dot` per stop at 13px + (100%-26px)·k/(n-1), transparent native range on top (26 px white thumb). Label/pill update on input (drag/keys); apply on change (release/key) → invalidatePrefill, saveS, syncPills, warmChat (background re-read, so the next send does not wait). Re-read note removed.
- Firefox: needs `::-moz-range-progress{background:transparent}`, otherwise a thin grey line crosses the dots.
- Browser check: `NODE_PATH=<scratch>/sel/node_modules STUDIO_URL=http://127.0.0.1:18823 node spec/studio-effort-control/browser.cjs` → BROWSER OK. Page consts (S, requestBody) are not visible to WebDriver's sandbox; the test reads them via an injected <script>. Screenshots in results/.
- DEPLOY HAZARD: tracked work/studio-assets images (logo, favicon, sloth webp) are OLDER than the live ones; models.json was identical before T1. Deploy only the changed files (studio.html, studio_tools.py, skills/*, studio-assets/models.json), never the whole folder.
- Side gateway now symlinks studio-assets to the work copy too (it was a stale copy, which is why the first browser run saw 5 stops).
## T4 (R7 always show thinking)
- streamRound's showReasoning was `S.think && caps.thinking`; syncPills forces S.think true but applyPreset sets it from the preset (instant → false), which would route reasoning into a "Thinking…" placeholder. Now `showReasoning = !!caps.thinking`.
- Browser check streams a mocked SSE (reasoning delta, 1.5 s pause, content) with S.think forced false: a `.live` reasoning node shows "Thinking · Let me think about tides." while streaming, no `.dots` placeholder; afterwards it folds into "Worked for 2s ›" and the text is kept. `innerText` misses folded reasoning; check `textContent`.
