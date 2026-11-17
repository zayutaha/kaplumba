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
