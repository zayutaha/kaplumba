# spec 93 — penalty window matching Strata (penalty_last_n)

## Goal
User request 2026-11-24: "ensure our sampling matches that of Strata". Verified (Strata docs/DETAILS.md, "Streaming and
tool calls" bullet; terminal/serve/test_model_card_sampling.py): Strata's non-thinking defaults are temperature 0.7,
top_p 0.8, top_k 20, presence_penalty 1.5 (thinking: 1.0 / 0.95 / 20 / presence 0) — identical to ours
(splash-chat PRESETS). The one difference: "`penalty_last_n` (64 when a penalty is set and the request gives none) is a
window over the tokens of the current answer: the prompt, including earlier assistant turns in it, is not counted".
Ours counts presence/frequency over EVERY output token of the answer (rebuildPenaltyWords / countPenaltyTokens,
runtime/ops/Sampling.cpp:100-130; kernel penalize_token, runtime/metal/kernels/decode/sampling.metal:960). Make our
presence/frequency/repetition counts a sliding window of the last N generated tokens of the current answer, N = 64 by
default, so sampling matches Strata.

## Non-goals / restrictions
- Speculative verify must stay distribution-exact: target row r of a verify cycle must use exactly the window of ITS
  prefix (accepted output + draft tokens of rows < r), including tokens that slide OUT of the window as r grows.
- Greedy requests (temperature 0) unchanged (Strata also sends greedy without penalties; ours: penalties make the lane
  sample — keep current behavior).
- Prompt-bit semantics for repetition_penalty: Strata's default window excludes the prompt; keep our prompt bit only if
  markPrompt was already off for these presets — document what the current code does and match Strata's default
  (answer tokens only).
- Thinking tokens: count as answer tokens (Strata does not say otherwise). Write this down.
- No measurable decode slowdown (< 1%); no memory increase beyond small per-lane rings (≤ 64 tokens x lanes).
- No Python in engine code (server/protocol.py request parsing is existing server code; only add the field there).

## Requirements
R1. Request field `penalty_last_n` (int): absent ⇒ 64; N > 0 ⇒ window N; -1 ⇒ whole answer (today's behavior);
    0 ⇒ penalties disabled (llama.cpp semantics). Parsed in server/protocol.py + runtime/engine/Protocol.cpp, stored in
    the request's sampling (Model.hpp SamplingPolicy), included in the sampling fingerprint (Runtime.cpp ~1664).
R2. Host: penalty words hold counts of the last N answer tokens only. On each step's accepted tokens, increment new ones
    and decrement tokens leaving the window (needs the lane's answer history). rebuildPenaltyWords builds the window.
R3. Verify rows: the kernel gets, besides `drafted` bits, a per-cycle "leaving" adjustment so row r's count =
    window count + drafted tokens of rows 1..r − tokens that leave the window within the first r new positions. Same
    for the draft-side penalty path if the drafter applies penalties (DFlashDraft.cpp:150 / DraftSelector) — drafter
    q need not be exact, but match the target for acceptance.
R4. Tests (dev/tests/engine sampling tests): CPU reference of windowed penalties vs kernel for random histories around
    the boundary (len 63/64/65/200, repeated tokens leaving and re-entering, verify rows 1..8, multiple lanes). Sabotage:
    drop the leaving adjustment ⇒ test must fail; record the message.
R5. Default for splash-chat presets: window 64 (implicit). -1 reproduces today's tokens bit-for-bit (test).
R6. Clean -Werror build; existing sampling/verify tests pass.

## Acceptance
R4/R5/R6 green; coordinator runs a greedy identity (unchanged: greedy ignores penalties) and a sampled quick tg A/B.

## Open questions
None (window semantics fixed above from Strata docs).
