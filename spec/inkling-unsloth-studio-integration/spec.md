# Connect Inkling Splash to the existing Unsloth-style Studio

## Goal

Serve the existing Unsloth-style Studio page from `~/.kaplumba/bin/stack-s93/root/server/studio.html` and send its chat requests to the Inkling Splash backend. Keep the existing `splash-studio` launcher file unchanged and use its port-reuse option to open the connected UI. Fix conversation switching and end-of-turn scrolling, tune the 8 GiB expert-cache configuration toward stable speed, add the user's exact BF16 image projector, and give Inkling an opt-in SVG drawing tool that the page renders safely.

## Non-goals / restrictions

- Do not use llama.cpp or replace the existing Qwen behavior of `splash-studio`.
- Do not edit `~/.kaplumba/bin/splash-studio`.
- Do not load another model process, change target/draft weights, quantize KV, or change sampler values.
- Do not use the Kaplumba Rust/WASM UI on port 3000 for this integration.
- Preserve the existing Studio assets and tools; add a Splash backend mode to its gateway without changing the default llama-server mode.
- Keep target and draft weights exact, keep KV unquantized, and keep sampled outputs target-distribution exact. Keep image peak physical footprint no higher than the measured 8 GiB text-only baseline.
- Do not clear the prefix cache after every response; retain reuse within a chat. Use exact shared-prefix matching to reuse only identical system-prompt tokens across chats; the first differing chat token must fork the prefix so chat-specific history is never used as another chat's context. Keep exact KV values.
- Do not prefill an empty new conversation or launch speculative prefill solely because Search, Tools, or Thinking settings changed. Share only the exact static system-prompt prefix across chats, without increasing peak memory.
- Render SVG as a sanitized, non-scriptable image preview. Reject scripts, event handlers, foreign content, and external references; keep the drawing tool behind the existing Tools toggle.

## Requirements

1. Add a backend-kind switch to the existing Studio gateway so it can proxy directly to Splash, including Splash readiness/context reporting.
2. In Splash mode, forward chat sampler fields unchanged; do not rename `repetition_penalty` or other Splash-native fields to llama-server spellings.
3. Keep the Studio root page, assets, and tool endpoints from the existing Unsloth-style UI.
4. Serve the gateway on port 18821, pointing at the live Inkling service on port 9321; confirm `splash-studio --port 18821` reuses it without starting Qwen.
5. Keep port 3000 stopped and verify first-turn chat, follow-up, and stop from the Unsloth-style page.
6. Keep the view at the newest response after completion, including after DOM replacement. Across conversations, reuse only an identical system-prompt prefix; verify the first differing message token does not match the previous chat's history. Preserve prefix reuse within each chat.
7. Run every sampled prose, code, diverse-prompt, and 8K follow-up measurement at or above 60 tok/s with the 8 GiB expert cache. Try for 80 tok/s on every sample as a stretch target. Run three fresh-prefill repeats at exact 1K, 2K, 8K, and 16K prompt lengths; each must reach 1,000 prompt tok/s. Keep exact target/draft sampling and KV, and do not raise the 8 GiB cache or the measured text-only physical-footprint baseline.
8. Load the exact `~/Downloads/mmproj-Inkling-2-Mini-BF16.gguf` projector in Splash, expose image input in the Studio page, and confirm image understanding. The projector and image activations must keep peak physical footprint at or below the text-only baseline.
9. With Tools enabled, Inkling uses `draw_svg` for a visual request, makes at most one drawing call for that request, and the Studio page renders the resulting SVG preview. A local browser screenshot verifies the rendered result. Malicious SVG input is safely rejected or stripped.
10. Eliminate avoidable background prefill: opening a blank chat and changing Search, Tools, or Thinking settings must not issue a chat prefill request. Investigate safe in-memory reuse of the identical system-prompt prefix across chats; any shared prefix must not enable reuse of chat-specific history and must not increase peak footprint.
11. After a successful `draw_svg` call, automatically open its preview in the response. Keep an unspecified SVG canvas transparent so the preview inherits Studio's current chat surface (dark in dark theme); preserve an explicit background color when the user asks for one.
12. Bind every in-flight generation, prefill, and completion write to the conversation that started it. Switching chats must stop or discard the old view's work, clear its speculative lane metadata, and never send another chat's messages or write a reply into the newly selected chat. Shared engine KV may reuse only an exact matching token prefix.
13. When Thinking is off, send Splash's disabled-thinking settings and do not display reasoning blocks. Measure whether the model still emits reasoning tokens despite the off setting; do not claim generation-time reasoning is disabled unless the response proves it.
14. When reasoning is hidden, keep a visible busy indicator until answer text or a tool call appears. Do not leave a blank assistant response while hidden reasoning streams or prefill progress ends.
15. Let users attach supported images by dropping them onto the composer, with the same validation and one-image-per-message behavior as the file picker. Before sending, show a small removable thumbnail preview; after sending, keep the image visible in the user message.
16. When Thinking is off, prevent Inkling from emitting reasoning tokens if Splash exposes a reliable control. Hiding reasoning in the UI alone does not satisfy this requirement; preserve ordinary answer text and report an explicit server/model limitation if no supported control works.

## Acceptance criteria

- `GET /` on port 18821 serves the existing Studio page and its assets.
- `/status` and `/v1/models` show the live Inkling model and its context limit.
- A sampled chat request streams through the gateway to Splash, and Splash logs the request.
- Existing `splash-studio` launcher hash/content is unchanged; `--port 18821` reports reuse and opens the Studio page.
- No second model process is started; port 3000 has no listener.
- Scroll position, shared system-prefix matching with no cross-chat history reuse, image input, and SVG rendering pass the new UI checks.
- A completed drawing is visible without an extra click, and its default background matches the active Studio theme; explicit scene backgrounds remain intact.
- Switching between chats during an active reply or typeahead prefill never changes that request's message history or stores its output in another chat; distinct markers remain isolated across alternating follow-ups.
- With Thinking off, the request carries disabled-thinking settings and no reasoning is shown in the Studio transcript; the benchmark records whether Splash/Inkling still generated hidden reasoning tokens.
- During a Thinking-off response, the UI shows progress through the hidden-reasoning interval and transitions to the answer or tool result without a blank assistant bubble.
- Thinking-off sends no reasoning tokens (including across more than one prompt), returns an ordinary answer, and does not reveal hidden reasoning in the UI. If Splash/Inkling ignores its off controls, keep acceptance open rather than counting UI suppression as success.
- Dropping a supported image into the composer creates the same attachment as the file picker, shows a small preview that can be removed before sending, and sends the image through Studio to Splash.
- Blank-chat navigation and setting toggles issue no speculative prefill; shared system-prompt prefix caching, if supported, is evidenced with cache-hit data and does not expose another conversation's history.
- The 60 tok/s and 1,000 prompt tok/s gates pass with exact values and no memory increase; report whether the 80 tok/s stretch target passes.

## Open questions

None. User clarified on 2026-11-28 that the intended UI is the existing Unsloth-style Studio copy, while the port-3000 Kaplumba page is unwanted; later clarified that KV history must not cross chat switches, but then requested exact system-prompt reuse across chats. The agreed behavior is therefore shared identical system-prefix reuse with no reuse after the first differing message token. They set a 60 tok/s hard floor, requested an 80 tok/s stable stretch target, retained the 1,000 prompt tok/s target through 16K, and provided the exact BF16 projector path. They additionally requested blank-chat and settings-toggle prefill suppression.
