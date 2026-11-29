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
4. Existing Studio chat streaming, stop, and follow-up behavior continues to work with image attachments and full conversation history.
5. No answer-quality or KV-value changes are introduced.

## Acceptance criteria

- A regression test fails if appending a new image invalidates an otherwise identical earlier text prefix, and passes with exact image identity handling.
- A cache/engine test confirms that the image-bearing follow-up reuses the earlier compatible state and rejects reuse when image identity or cache salt differs.
- Existing relevant server, protocol, and engine tests pass.
- An isolated Studio chat API request sequence demonstrates nonzero native `reused_tokens` on the image follow-up (not merely tokenizer reuse). The existing Studio page is verified to submit the full history and image through this endpoint.
- If an end-to-end run is blocked by live memory pressure, the result is documented with cache counters and the specific blocking cause; no success claim is made.

## Open questions

None. Scope confirmed by the user: new image attachments to the newest turn only; exact KV and no answer-quality loss.
