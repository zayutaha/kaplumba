# Studio thinking-effort control (composer pill + dotted slider)

## Goal
Replace the combined Model+Thinking panel with a compact composer pill that names the current level
("Medium ⌄") and opens a small popover: level name on top, a pill-shaped track with one dot per stop and a
round knob. Model picker becomes its own button. "Instant" is the leftmost stop and really turns thinking off.

## Agreed (user, 2026-12-05; screenshots of a ChatGPT-style effort control)
- Model picker: own button (the existing #modelBtn, no longer hidden).
- 6 stops: Instant · Minimal · Low · Medium · High · Max. Instant = thinking off.
- Drop the "re-reads the chat once" note.
- Apply: user asked to avoid re-reading without quality loss. Exact KV reuse is impossible (the effort line
  precedes the chat in Inkling's template). So: apply on release and immediately re-read in the background
  (warm-up) so the next send does not wait; the old level's prefix stays cached for switching back.
  Moving the effort line after the chat is a follow-up experiment, gated on the prompt suite, not in this spec.

## Non-goals / restrictions
- Original styling in Studio's own design tokens; no third-party branding or assets.
- Requests for Minimal…Max unchanged byte-for-byte. Supersedes spec/studio-instant-mode R1 (same change, via the stop).
- No change to Splash or the engine.

## Requirements
- R1 Pill shows the current level label + chevron; tooltip "Thinking effort".
- R2 Popover: level name, dotted track (6 dots), knob; keyboard (arrow keys) and drag; Escape/outside click closes.
- R3 Instant → enable_thinking:false, reasoning_effort:"none". Other levels unchanged.
- R4 On release: save, update pill, warm the chat in the background (existing warmChat). No warm-up while dragging.
- R5 Model button visible whenever the effort pill is.
- R6 Settings panel effort slider stays in sync (6 stops).

- R7 (user, 2026-12-05) Always show thinking as it streams, at every level including Instant; never replace it with a "Thinking…"/"Preparing response…" placeholder. (The placeholder remains only before the first token of any kind, while the prompt is being read.)
- R8 If Instant still emits reasoning (T3), propose a hard stop in Splash as a follow-up spec; ask the user before building it.

## Acceptance criteria
- Browser check (Firefox/WebDriver like spec/studio-deep-search): pill label, popover, drag to each stop, request
  body per stop (Instant body differs only in thinking fields), model button opens the picker, screenshots.
- Instant measured: reasoning characters before vs after (spec/studio-instant-mode R2).

## Open questions
- none
