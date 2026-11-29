# Reuse chat prefix when attaching an image

## Goal

When a user attaches a new image to the newest turn in Studio, reuse the longest available exact cached model prefix from unchanged earlier chat content, then process only the uncached tail, image, and changed suffix. This must work through the existing Studio chat request path and retain the current model, exact KV values, and answer quality.

## Non-goals / restrictions

- Do not change model weights, tokenization/template semantics, sampling, answer math, or KV values.
- Do not quantize KV, add persistent cache storage, or add unbounded cache memory.
- Do not change behavior for editing/replacing an image in an older turn; its later context must be recomputed.
- Do not change the web UI beyond what is needed to preserve and send the existing full conversation with a new image.
- Do not claim that image attachment reuse is fixed from tokenizer-prefix hits alone; demonstrate native KV state reuse.

## Requirements

1. A request that appends an image to the newest user turn preserves exact token, image-digest/grid, and cache-salt identity for every unchanged earlier block.
2. The native engine reuses a nonzero prefix of the prior chat state for an image-bearing follow-up when that state is available. Tokens after the last published checkpoint, the image, and the changed suffix may require new prefill.
3. If the engine cannot preserve the prefix because of memory pressure, report the actual capture/reclaim cause and do not disguise it as successful reuse.
4. The Unsloth-style Studio page keeps its per-turn Search/Tools policy from changing the prompt prefix for earlier turns. Image attachments and full conversation history continue to use the same streaming chat endpoint.
5. No answer-quality or KV-value changes are introduced.

## Acceptance criteria

- A UI prompt-construction regression test fails if the Search/Tools control note moves ahead of earlier messages on a follow-up, and passes when the note is confined to the newest turn.
- A cache/engine test confirms that the image-bearing follow-up reuses the earlier compatible state and rejects reuse when image identity or cache salt differs.
- Existing relevant server, protocol, and engine tests pass.
- A paired request built with the Studio's actual system prompt, tool list, control policy, cache salt, and image message demonstrates native prefix reuse beyond the static system prompt on an image follow-up.
- Existing image streaming, stop, and follow-up request construction remain intact.
- If an end-to-end run is blocked by live memory pressure, the result is documented with cache counters and the specific blocking cause; no success claim is made.

## Open questions

None. Scope confirmed by the user: new image attachments to the newest turn only; exact KV and no answer-quality loss.
