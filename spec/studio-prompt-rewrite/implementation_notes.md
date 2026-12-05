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

## T3–T6 + T8 (one step) — results/t3-prompt.{log,jsonl}
- Divergence from tasks.md: T3/T4 (static prompt), T5 (stored per-turn note), T6 (blocked-tool text) and T8 (remove keyword routing) landed as one change. The old router injected its own per-turn system notes into the very slot the new note uses, so testing the new prompt with the router still present measured neither design.
- Design as built: STUDIO-PROMPT block in studio.html (STUDIO_STYLE / _TOOLS_SEARCH / _TOOLS_DISPLAY / _TOOLS_CODE / _TOOL_OFF, studioSystemPrompt, studioTurnNote, studioUserMessage, STUDIO_TOOL_BLOCKED). Strings are `[...].join("\n")`, never multi-line template literals: suite.mjs splits declarations at column-0 lines.
- Notes are stored on the message (`_studioNote`) at send; requestMessages never rewrites old turns. Old chats' `_studioPolicy` is not replayed (it carried the "display tools are always available" nudge); edit-and-resend recomputes the note.
- Drafts (typing prefill, warm-up "." and the purge probe) get the same note as a real send, so speculative prefill matches (stability check).
- 21/24 (baseline 14/24). Remaining fails: C12 homework with Search on never searched (0/2); C4 once used `\[ \]` at long context. C4 prompt was 19.7k tokens, not ~30k: requestMessages' budget (ctx 65536 − max_tokens 32768)×3.5 chars trimmed the 100k-char history to 60%. Suite default histchars lowered to 95000 so the long case stays near the page's cap.

## User directives mid-T7 (2026-12-05)
- "Extremely compressed": system prompt 2306→1345 chars, turn note ~230→106, tool descriptions and skills rewritten terse (skills total 3.2 KB).
- "Do not sabotage my harness": no more mutation runs. Before this directive, mutations were done only on throwaway copies in the scratchpad, plus one in-place edit to work/studio_tools.py (OFFERED_COMPONENTS + "table") that was restored from a backup within the same command. Those results are recorded above; no further mutation testing in this spec.
- Removed skills: structured-guides, code-tools (their rules live in the python/terminal descriptions). Old saved chats still render removed component shapes (renderer/validator unchanged); only the offered enum shrank.

## T7 compressed prompt + tools + skills — results/t7-compressed.{log,jsonl}
- 23/24, effort minimal. C12 (homework → search first) now 2/2 after "ALWAYS search first … even ones you can solve" + "homework → search first" in the turn note. C10 (Search off) 2/2.
- Only fail was a checker false-fail: C4 answered `(3x^2)\sin x` (correct). C3/C4 regex now allows the parenthesis and \cdot. Selftest still OK.
- C4 long context now ~27.8k prompt tokens with histchars 95000.
- Side gateway restart needed for studio_tools.py (module import); skills and studio.html are read per request.

## T9 partial + clarify rule (2026-12-05)
- First final run (stopped after 40 samples when the user added a rule): 36/40. Fails: C2 copied `P = 1/f` from the worksheet as plain text; C3 (after a find_urls round) and C4/high used `\[ \(`; C9 143 words (<150 floor, borderline). Partial logs kept in results/t9-final.log; t9-more had no completed samples.
- User directive: ask about intent when unclear, briefly. Added the "Unclear intent → ask one short question, no tools, no long deliberation" line. Also "math copied from the user's material" in the math rule and "never \( or \[" in the turn note (122 chars). System prompt 1515 chars.
- New cases C28–C30 (ambiguous → asks, no tools, short) and C31 (clear but terse → answers, no question). Suite now has 31 cases.

## Intent rule refined + LaTeX delimiter correction (2026-12-05)
- User: if the intent can be assumed (obvious reading), don't ask. Rule now: "assume the obvious reading and answer (name the assumption if it matters); ask one short question only when you would truly be guessing". Cases C32–C34 (Convert 100 F / calories in a banana / how long to boil an egg) must answer, not ask.
- Studio renders `\( \)` inline (studio.html INLINE_MATH, ~line 984) and `\[ \]` display blocks (blocks() mathOpen, ~line 1002) through KaTeX, exactly like `$`/`$$`. So `\(`/`\[` output was never a user-visible failure; the checker was stricter than the product. Checker now accepts every rendered delimiter (MATH_RE) and flags only math outside any delimiter (x^2, \frac, ², √ …). Prompt and note no longer spend words banning `\(`/`\[`; they target plain-text math instead.
- Bug caught in review: String.replace turned "$$...$$" into "$...$" in the math rule (`$$` is a replacement pattern). Fixed; any future scripted edit with `$$` in the replacement must use split/join.
- Stopped run results/t9-final2-stopped.log: 24 samples, scored with the old (strict) checker.

## T9 run 3 (results/t9-final3.*) + table fix
- 340 samples; 101 lost to a Studio restart at 10:05:58 (model-manager relaunched from terminal s003, orderly "Stopping · releasing engine resources"; not caused by this suite or the TTFT agent — my browser test only listed models). Valid: 218/239 = 91% (minimal 126/136, high 92/103).
- Remaining real failures: Q/A extraction answered with a Markdown table (C2 2/7 ok, C20 2/7 ok) — the user's original complaint; quick answers slightly over word limits at high (C32 51–70 words vs 50); C5/high one run called draw_svg 5x (suite has no SVG repair path, the page does — check before blaming the prompt); C1/high one empty answer; C12 one unsearched homework.
- Fix: Format rule now "Markdown table only to compare options on shared attributes. Questions with answers (extracting, answer keys, practice sets) → numbered **Q:** … **A:** … pairs, never a table."; note adds "tables only to compare" (139 chars).

## T11 answer keys (user report 2026-12-05 10:33, live "Solutions" chapter answer)
- Live failure: questions abbreviated/reworded, one-line answers, `**` inside $…$ (rendered as literal stars), units/formulas as plain text, equations inline; model also claimed "paraphrased, not copied verbatim".
- C35 replay case: stub answer-key page (5 NCERT-style questions, terse key). Checks: verbatimQ (same ≥3-letter words in order; math/subscript typesetting ignored), minWordsPerQ 45, ≥3 display equations, no ** in math. Selftest: the real live answer, a short/inline one and a shortened-question one are caught; a correct one passes. NOTE: a `rep()` using String.replace turned `$$` into `$` in the new checks (third time this gotcha bit); fixed with split/join, verified by the selftest.
- Before (live prompt, results/t11-key-before.*): C35 0/6 (all reworded questions; plus inline equations, a table, plain ³).
- Rules added: Length (answer keys = simple explanations in full sentences, never shortened to fit), Format (question copied word for word, its math in LaTeX), Math (anything with = on its own $$ line; inline only lone symbol/value; \text/\mathrm units; no ** in math; \boxed result). Reminder updated.
- After (results/t11-key-after2.*): verbatim + explanations fixed; inline equations dropped from 6–10 to 2–3 per answer but not to 0 → renderer change: inline math containing =, \approx or \equiv renders as display (`.mi.md`), trailing , . ; : folded into the equation. Browser replay of a real answer (render-browser.cjs): 2 promoted, 0 inline equations left, no stray punctuation lines. Scored with the renderer in place: C35 4/6 (1 high run degenerate loop, 1 plain ³). C2, C3, C14 3/3 at both efforts.
- OPEN: (1) C35/high run1 looped "Let me verify the calculations with Python:" ~97k chars without emitting a tool call — generation/tool-call parsing issue at high effort, not a prompt issue; needs its own investigation. (2) C20: quoted MCQ questions keep plain √ and ^ despite "write its math in LaTeX" (0/6).
- Deployed studio.html 10:5x (backup studio.html.pre-answerkey-*); live boot + render checks OK.

## T12 whole chapters (user report 11:26: refused full key, asked "which exercise?", ran at effort none)
- Root cause: read_page returns 6,000 of 39,657 chars of clearstudy's key; exercises never seen. C35 (5-question page) and the first C36 (short page, 17–19/20 verbatim at baseline) could not show it. Fixed the harness: suite read_page stub now pages exactly like studio_tools.fetch (6,000 / 3,000 multi / whole 60,000) and C36's page is 32.8k chars with 4 questions in the first 6k.
- Also: the live failure was at Instant (effort none); earlier runs only covered minimal/high. C36 runs instant,minimal,high.
- Changes: read_page `whole: true` (FULL_PAGE_LIMIT 60,000; tests/test_read_page_whole.py, 5 tests; 43/43 OK); whole-set rule (read with whole, every question in order, never summarise/ask which/refuse, ≥10 Q/A per reply then "Say continue"); `lastRound(body)`: tool_choice none + system note "No more tool calls… write the complete final answer now" (page and suite share it).
- Loop: at high the model wrote "Now let me read the final part of the page." / "Let me verify with Python:" 78–103k chars on the final round (tool_choice none, no explanation). After lastRound note: 0/6 loops.
- Results realistic page: before (old prompt+reader) 2/6 (instant 0/2, minimal 2/2, high 0/2, two loops); after fix 1: 2/6 (high loops); after fix 2 (results/t12-realpage-after2.*): 3/6, instant 2/2, minimal 0/2 (11/20 with a vague offer; 5 questions), high 1/2 (table). No refusals, no loops.
- Deployed 12:29 (studio.html + studio_tools.py, backup ~/.kaplumba/bin/stack-s93/backup-chapter-*), Splash Studio restarted in tmux main:0.0 under the test lock. Cold boot cover: 3.8 s (first measured cold warm-up).
