# Enforce zero hidden reasoning for Inkling Instant

## Goal

When Studio sends an Inkling Instant request with an explicit zero thinking budget, Splash must skip hidden reasoning, close a model-started reasoning section safely, and continue to the model's best answer or tool call. The native engine must not fail when speculative decoding crosses the reasoning-section opening.

## Non-goals / restrictions

- Do not change ordinary Thinking mode, its configured positive budgets, or other model families' Studio defaults.
- Keep tools enabled in Instant mode.
- Do not hide reasoning only in the UI and claim generation stopped.
- Do not change model weights, KV format, sampling distribution, or quantization.
- Do not accept a speculative token beyond the zero-budget close marker. Continue using target-selected tokens and the existing exact verification path.
- Do not leave Studio unavailable if candidate validation fails; restore the currently working service.

## Requirements

1. Studio explicitly sends `thinking_token_budget: 0` for Instant requests to all Inkling variants.
2. The Splash API preserves an explicitly requested zero budget when `enable_thinking=false`; absent budgets and positive budgets retain existing behavior.
3. The native engine handles a self-opened thinking section with a zero budget without throwing, commits the section opener safely, forces the configured closing token sequence, then resumes ordinary target generation.
4. Tool calls remain available after the forced close and are returned through the existing tool-call interface.
5. Positive reasoning budgets and requests whose prompt already opens reasoning retain their current token behavior.
6. Other model families and non-Instant Studio modes receive no implicit zero budget.
7. Validate the candidate engine and API before replacing the live runtime. Restart Studio after successful validation, as authorized.

## Acceptance criteria

- A regression test reproduces the current failure before the fix, with a diagnosable assertion for the self-opening zero-budget path.
- The same test passes after the fix and confirms zero generated thinking tokens, the expected close sequence, and continued answer tokens.
- API tests prove explicit zero is forwarded with thinking disabled, absent budget remains absent, and positive budgets keep their previous filtering semantics.
- Live Studio Instant requests for Inkling return an answer without a 503 or visible reasoning; a tool-requesting prompt still produces a tool call.
- A normal Thinking request with a positive budget remains functional.
- The candidate is built from the verified active Splash source baseline; Studio is restarted only after these checks pass.

## Open questions

None. User confirmed all Inkling variants, tools enabled, best-effort answer after closing reasoning, and Studio restart after passing tests.

R6. For explicit Inkling Instant zero, prevent reasoning frames entirely while preserving answer streaming and permitted calls. Measure the exact integration by parts prompt.
R7. Apply zero only to current Inkling Instant turns, including switches and tool continuations.
R8. Reinforce Instant on long prompts with a short per-turn directive. Preserve visible text, tools, other modes and cached history.
