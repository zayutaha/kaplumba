# Studio: hidden reasoning delays the visible answer with thinking off

## Goal
Explain why, on Splash Inkling, the visible answer starts late (or "Worked for 25s" appears) when Studio's Thinking pill is off, and decide what to change.

## Non-goals / restrictions
- Splash engine only (no llama.cpp); no new hardware; no change to weights/KV.
- Do not hide quality loss: skipping reasoning changes answers, so any real "off" needs the user's approval.

## Findings (measured 2026-11-29, native Splash 1.7.3, Studio flags: `chat_template_kwargs.enable_thinking=false`, `reasoning_effort="none"`)
1. The template does apply the flag (prompt contains `Thinking effort level: 0`), but the model still emits a reasoning block first: 130-136 reasoning chunks before a 3-sentence answer; first reasoning chunk at ~0.2 s, first visible answer at ~2.0-2.3 s.
2. Effort values accepted: `none|minimal|low|medium|high` (numbers such as 0.0 -> 400 "invalid reasoning_effort"). `none`, `low`, `medium` reason the same amount; `high` more; `minimal` helps on 1 of 3 prompts (first answer median 2.03 s -> 1.41 s on "sky is blue", no change on a math and a code prompt; 3 runs each).
3. `/no_think` in the prompt does not help (187 chunks).
4. Studio hides reasoning when Thinking is off and only shows "Preparing response..." then "Worked for Ns"; with a PDF the hidden phase was 25 s of a 27 s answer.
5. So Inkling has no real "off" through request flags. (The Qwen engine does: 0 reasoning chunks, answer at ~2.3 s cold.)

## Requirements / options (need a decision)
- A: show the reasoning as it streams even when Thinking is off (honest UI, no model change).
- B: use `minimal` when Thinking is off (tiny, inconsistent gain).
- C: prefill a closed empty thinking block so the model skips reasoning (a true off, changes answers; needs engine/template support check).

## Open questions
Which of A/B/C does the user want?
