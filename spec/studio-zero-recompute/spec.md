# Specification: Zero-Recompute Answer Now, Stop, and Follow-Ups (`studio-zero-recompute`)

## Goal

Eliminate full-prompt KV/state recomputation in Splash Studio across three user flows: (1) clicking **Answer now** during long thinking, (2) clicking **Stop** and sending a follow-up, and (3) normal follow-up messages that currently suffer ~1-minute cold recomputes due to `c.win` mutation, warm-up blocking, or `StateCache` loss.

## Non-goals / Restrictions

- **Zero quality loss:** 100% lossless KV/state reuse; `bench_kv_opt_ab.py` (`--verify-rows all`, `temperature: 0`) must remain 7/7 + `j32k_logits` bit-exact.
- **No `.metal` edits:** Host lacks `xcrun metal`; reuse `build/splash.metallib` and `build/host-step.metallib`.
- **No new hardware / single-model GPU lock:** Obey `AGENTS.md` §8 and §10.

## Requirements

1. **R1 — Side-effect-free `requestMessages`, `c.win` hysteresis, and clean Stop history (`studio.html`):**
   - `requestMessages` must never mutate `c.win` during read-only/speculative callers (`warmChatNow`, `warmPrefix`, `prefillMedia`, `prefill`, `purgeChatCache`).
   - Commit `c.win` trims only on actual Send using real token counts (including multimodal/PDF token costs) with hysteresis (trim down to ~65% of context budget in one step).
   - On Stop, `apiMessages` must strip incomplete tool-call arguments, drop unpaired `tool_calls` (no synthetic `'Stopped.'` tool result), keep completed tool rounds intact, and produce valid turn sequences for the chat template.
2. **R2 — Warm-up cancellation & matching reuse (`studio.html`, `studio_gateway.py`):**
   - Propagate aborted warm-up disconnects to `:9321` immediately so Send is never blocked behind a mismatched warm-up.
   - If an in-flight warm-up matches the outgoing Send's canonical request/media identity, yield briefly to reuse it instead of cancelling it.
3. **R3 — Live-lane Answer Now (`studio.html`, `studio_gateway.py`, `server.py`/`backend.py`, `NativeRuntime`/`Engine`/`Runtime.cpp`):**
   - Send an Answer Now control signal targeting the active request ID on the live lane, reusing `thinkingCutoff` (`Runtime.cpp`) to force the model's exact thinking-end sequence at the next safe decode boundary.
   - Guard against prefill-time clicks (queue for decode token 1), speculative verify races (check if reasoning already ended), double-clicks (idempotent), and multi-round tool loops (close current round's reasoning only).
   - Preserve 100% of live KV, images, and context with zero recompute.
4. **R4 — Stop checkpoint retention, `resumePoint` protection, and miss diagnostics (`Engine.cpp`, `Cache.cpp`, `StateCache.cpp`):**
   - On Stop, publish/retain complete `32`-token-aligned blocks and checkpoint (`floor(tokens / 32) * 32`) rather than discarding the in-flight state.
   - Prevent background/side requests (`autoname`, `warmPrefix`) from clobbering the active long chat's `resumePoint` in `StateCache`.
   - Log `prefix_tokens`, `matched_tokens`, `state_source`, and `lost_state` on request start.

## Acceptance Criteria

1. Unit tests for R1–R4 pass and are sabotage-verified (`AGENTS.md` §3.4).
2. `bench_kv_opt_ab.py` passes 7/7 chat turns MATCH + `j32k_logits` BIT-EXACT.
3. All 7 live end-to-end stress scenarios (Answer Now with images+PDF, Answer Now timing races, Stop matrix, Warm-up vs Send collision, StateCache survival under pressure, `c.win` hysteresis, parity gate) pass against `:18821` -> `:9321`.
