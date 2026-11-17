# Spec 59: follow-up TTFT under 300 ms (splash-chat)

## Goal
In splash-chat, a follow-up message of up to 200 new prompt tokens shows its first streamed token (thinking tokens
count) within 300 ms of pressing Enter when the previous reply just finished, and within 500 ms after a pause.
Today a ~40-token follow-up takes 2.0-2.3 s, mostly fixed overhead rather than compute.

## Non-goals / restrictions
- The first message of a chat (cold prefill) is out of scope. Prefill is frozen at spec 58's 11.8 s build.
- Greedy output must be token-identical to the reference build, bitwise. No quantisation (KV or otherwise).
- Memory (phys_footprint peak and idle) must not be higher. Decode tok/s must not be slower. paste5k/paste8k not slower.
- No new hardware. No Python in engine code. Every new engine behaviour sits behind an env flag, default off,
  until accepted.
- No sending output before it is computed exactly. Fake or placeholder tokens are forbidden: the first token shown must be
  the real first sampled token.
- All builds and model runs go through `spec/ideas-25tps/bench_common/gpujob.py`, one at a time.

## Requirements
- R1 Measurement: a harness that reproduces splash-chat exactly (imports ENGINE_ENV from `~/.kaplumba/bin/splash-chat`,
  same OpenAI streaming request) and reports TTFT = request sent to first non-empty streamed delta (content or
  reasoning). Scenarios: turn 1 (~430 tokens) then follow-ups of ~40, ~100, ~200 new tokens, sent (a) 1 s after the
  previous reply ends ("warm") and (b) after an idle pause of P minutes ("pause"). P defaults to 10 (see open questions).
- R2 Breakdown: an env-flagged trace (default off) that logs, per request, wall time for each phase from HTTP receive to
  first token sent: parse/template, tokenize, cache/lane lookup, any idle-replay or background work waited on, prefill
  of new tokens (with SSD expert-read wait vs GPU vs host split), first sample, drafter work before first emit, stream
  flush. The phases must add up to the measured TTFT within 5%.
- R3 Fixes: changes that cut follow-up TTFT, each behind its own flag, each gated individually (see acceptance).
- R4 splash-chat switched to the spec 58 integrated build (`~/.kaplumba/dev/wt-58-int/build-t6`), old binary backed up,
  then to the accepted spec 59 build at the end.

## Acceptance criteria
- Warm follow-ups of 40/100/200 new tokens: median TTFT < 300 ms over 5 reps, max < 400 ms.
- Pause follow-ups (P minutes idle) of up to 200 new tokens: median < 500 ms over 5 reps.
- Identity: greedy outputs for followup, paste5k, paste8k scenarios md5-equal to the reference, x3.
  Each identity test must be sabotage-checked (break the change, see identity fail, revert).
- ABAB x5 against the reference: memory not higher, decode tok/s not lower, paste5k/paste8k not slower.

## Open questions
- Q1 Pause length P: the user has not fixed it. Default 10 minutes. Confirm with the user before the final gate.

## Amendment 1 (user, 2026-11-17): process the follow-up while the user types

T2 showed prefill of the new tokens is 99.9% of follow-up TTFT (52 new tokens touch ~2/3 of all experts: ~3 s). Making
the after-Enter prefill faster cannot reach 300 ms, so the user chose **type-ahead prefill**: while the user types,
splash-chat sends the partial message in the background and the engine prefills the stable part into the kept lane
(no sampling, nothing shown). On Enter, only the remaining tokens (the last word(s) plus the chat-template suffix) are
prefilled before the first token.
- R5 Type-ahead: splash-chat sends partial text at a typing pause / every N words; server renders the final chat
  template with the partial text and cuts it at a stable token boundary (before the last whitespace and before the
  end-of-message marker); the engine prefills that prefix without emitting tokens. Edits/backspace roll back to the
  last valid kept-lane point. The real request then reuses the longest cached prefix as today.
- R6 Exactness: the first token and the whole answer must be greedy-token-identical to sending the same message without
  type-ahead (the existing multi-turn lane-reuse waiver, [decode-state-reuse-waiver]). Sabotage-check it.
- R7 Measurement: the harness simulates typing (characters sent at a fixed human rate, default 5 chars/s, with the
  same partial-send policy as splash-chat) and measures TTFT from the final Enter. Pasted messages (no typing time)
  are reported separately; they get no head start and are not required to meet 300 ms.
- Memory: not higher than the reference unless the user approves a specific amount.
- Open: Q2 typing rate / send policy defaults; Q3 how often to send partials (every word vs. pause ≥300 ms).

## Amendment 2 (user, 2026-11-17): make prefill split-invariant

T3b0 showed type-ahead TTFT 706 ms (prefill all but the last word) but a different answer: prefill output depends on
where a prompt is split into prefill calls (rounding). The user chose to make the math split-proof.
- R8 Split invariance: for the same conversation tokens, the greedy answer (and first-token logits, bitwise) must be
  identical however the prefill is split across calls: one cold call, cached prefix + follow-up, any type-ahead split.
- New reference: because today's build is split-dependent, outputs may shift ONCE versus the old reference (user
  approved). The new reference is the split-invariant build's own output; all later gates compare to it, and every
  split variant must equal it bitwise.
- No quality loss beyond that one rounding-level shift; memory not higher; decode and cold prefill not slower (prefill-800
  work must be re-gated against the new reference when merged).

## Amendment 3 (user, 2026-11-17): zero answer differences; wire into splash-chat
- "answer should abs not differ, we need 100% quality": every type-ahead split must give the bitwise-identical answer
  to no type-ahead; nothing ships to splash-chat until that holds (x3 + sabotage).
- Implementers: Codex and agy. splash-chat wiring (T3c, client side) is done by agy, not Codex; agy edits a copy and
  the coordinator installs it after review (backup of ~/.kaplumba/bin/splash-chat first).
