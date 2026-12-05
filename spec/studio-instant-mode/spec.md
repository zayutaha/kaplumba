# Studio Instant preset actually turns thinking off

## Goal
The "Instant" preset (thinking:false) sends the same request as "Thinking": enable_thinking:true and the effort
from the effort pill (studio.html requestBody; found by spec/studio-ttft-variance). Make Instant send
enable_thinking:false + reasoning_effort:"none" so the model reasons as little as it can.

## Non-goals / restrictions
- Prior evidence (spec/inkling-unsloth-studio-integration notes): Inkling still emits some reasoning even with
  thinking off. Do not claim zero reasoning; measure and report it.
- Thinking presets unchanged byte-for-byte.

## Requirements
- R1 requestBody: when !S.think → chat_template_kwargs.enable_thinking=false, reasoning_effort="none".
- R2 Measure reasoning characters and time to first visible token, Instant before vs after, ≥3 prompts.
- R3 Thinking requests unchanged (diff of request body for a Thinking chat before/after is empty).

## Acceptance criteria
- R2 numbers recorded; R3 verified.

## Open questions
- none
