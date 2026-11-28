# Studio settings, attachments, caching, and visuals

## Goal

Make the existing Inkling Studio controls reliable and predictable: run settings must affect the next generation request, changing controls must not launch hidden prefill work, identical system prompt prefixes should reuse cached work safely, image drag-and-drop must work, and drawing/chart requests should show clear progress and useful rendered illustrations. Complete the already requested local Skills catalog and editor in the same Studio.

## Non-goals / restrictions

- Do not edit `~/.kaplumba/bin/splash-studio`, change the unrelated port-3000 UI, start a second model process, change weights, sampling math, or KV values.
- Do not say Thinking-off is broken; the user confirmed it currently works. Preserve its request behavior.
- Do not issue prefill-only or model requests when toggling Thinking, Search, Tools, sampling settings, presets, or system prompt text. Changes apply to the next user generation; do not rewrite prior turns.
- Reuse system prompt cache only for byte/token-identical prefixes. Never reuse conversation-specific messages across chats.
- Keep image type/size/count validation the same as the picker. Use safe DOM APIs and preserve remove-before-send behavior.
- SVG and chart output must be sanitized, script-free, self-contained, and rendered as image content. Do not execute skill Markdown.
- User skills remain local to this Mac under `~/.kaplumba/studio-skills/`; built-ins are read-only.
- No added hardware, model download, or quality-changing inference shortcut.
- Do not enable persistent on-disk cache across service restarts. A temporary SSD cache experiment is allowed only with an explicit small cap, exact state values, and measured cleanup/footprint.

## Requirements

1. Audit each Run Settings control (preset, sampling sliders/numeric fields, reasoning effort, system prompt, speculative prefill) and confirm the intended value reaches the next chat request. Fix controls that reset unrelated values or silently fail. Setting edits themselves must issue zero prefill requests.
2. Changing Thinking/Search/Tools or other run settings must not trigger a prefill request or rebuild the current chat immediately. Search and tool schemas stay stable in the request across toggles; a hidden per-turn instruction tells the model which groups are disabled, while the UI denies their execution if the model tries. Put that changing instruction after the shared history and before the newest user message so older exact tokens remain reusable. Thinking retains its proven generation control; record any template-specific prefix limit honestly.
3. Ensure identical system text can be reused across chats with the same tool/config prefix while the first different conversation token forks safely. Record observed cache-hit evidence; do not claim caching from a stable cache key alone.
4. Make image file drag-and-drop reliably add a preview to the composer, allow removal, reject the same invalid files as the picker, and send the image through the existing Studio flow.
5. While an illustration tool is running, show a visible animated “Drawing…” state consistent with the existing search progress treatment. Replace it with the completed result or an error.
6. Add a structured chart/graph tool for common bar, line, and scatter graphs, with validation and sanitized SVG output. Keep `draw_svg` for free-form illustrations and diagrams. Studio must display both results automatically, including accessible labels and a dark-theme-friendly transparent surface.
7. Implement the previously requested Skills catalog: built-in SVG drawing skill; list/read model tools; local user skill create/edit/delete; Markdown upload; safe id/path/size validation; persistence across chats and gateway restarts.
8. Verify in the browser that every visible Run Settings option changes its intended request data, setting changes do not prefill, drag/drop works, drawing progress animates, graph output renders, and Skills CRUD persists. Keep one live model process.
9. Keep the viewport at the end of the completed answer after streaming and final DOM updates; do not jump to the top when the model finishes.
10. Verify the rendered system prompt and actual cache-hit counts across new chats and Thinking-effort changes. Preserve any identical system prefix and make the changing tool-policy instruction affect only the latest prompt suffix. Preserve the actual Thinking generation setting, and measure whether the model template itself still changes earlier tokens.
11. Investigate the Studio's visible repeated-prefill behavior across ordinary follow-ups, new chats with identical system prompts, and Search/Tools/Thinking/settings changes. Eliminate redundant prefill work in the Studio flow where the existing engine cache can reuse exact tokens. Do not skip required new user tokens or alter the model's Thinking/sampling semantics; report any template-driven cache limit separately.
12. When visible common token prefixes disagree with reported cache hits, compare the exact normalized request identity and reusable engine-state boundary before changing cache or prompt construction.
13. Changing Thinking effort must retain reusable prompt state where the serving engine permits it, while preserving the selected Thinking behavior exactly. If the template or engine makes that impossible, identify the precise invalidation key and smallest safe workaround; do not silently force a cache hit by removing Thinking controls or reusing incompatible state.
14. Verify SVG tool routing in the live Studio for representative physics and chemistry schematics, including a semiconductor circuit, and compare topology/polarity against an authoritative reference. A turn that reads a skill but never calls `draw_svg` is a failure even if it completes quickly.
15. Before changing the live inference engine, establish that the source tree used for the change produces the build identity reported by the running model service. Cache counters are aggregate; do not assign a Thinking toggle as the cause of state loss without correlating the exact state publication/eviction path.
16. Test the existing temporary SSD cache tier for preserving exact composite states when RAM reclaim drops them. The experiment must keep the 8 GiB expert cache, BF16 KV, model, sampler, and prompt sequence fixed; must not write persistent cache data; and must record disk reads/writes, host footprint, resumed prefix, and response correctness. Do not claim faster cache reuse if restore latency is worse.

## Acceptance criteria

- A request-capture run confirms each sampling control and preset updates only the corresponding request fields; unrelated sampler values are unchanged.
- Network instrumentation records zero `/v1/chat/completions` prefill-only calls after changing settings, toggling Thinking/Search/Tools, or editing the system prompt.
- With two chats sharing an identical system prompt, the later chat reports a matching-prefix cache hit; a unique message marker from chat A is absent from chat B's prompt and generated history.
- Browser drag/drop, preview removal, picker path, send, and image response pass with valid and invalid image files.
- During a chart or SVG tool call, an animated Drawing status is visible; completed sanitized SVG loads inline, and malformed/active SVG content is rejected.
- Built-in skill is visible/read-only; a user skill can be created, uploaded, edited, used from another chat, retained after gateway restart, and deleted. Traversal, symlink escape, invalid UTF-8, duplicate id, wrong extension, and >64 KiB content are rejected.
- Studio remains healthy on port 18821, Splash remains the only model process, and port 3000 remains stopped.
- Completing a long response leaves the viewport at the latest answer in the browser, including after tool rows and markdown blocks are finalized.
- Cache probes show identical system prompt tokens reused across new chats, and report exactly which prefix can be reused when Thinking effort changes.
- Browser instrumentation and live cache metadata distinguish required new-turn prefill from repeated old-prefix work; changing settings alone causes no generation/prefill request, and an identical supported prefix is reused on the next turn.
- If the UI token-prefix comparison disagrees with Splash cache reporting, capture normalized request/token identity and engine state-boundary counters; do not infer a cache bug from token LCP alone.
- A Thinking-toggle follow-up must either show a cache hit for the stable prefix or have a measured, source-traced explanation for invalidation. Settings changes still must not trigger work before the next user turn.
- Live drawing acceptance must show the rendered image inline and inspect the critical component relationships; merely listing/reading the skill does not pass.
- Engine source changes must be based on a tree whose deterministic build id matches `/status.identity.cache.build_id` for the one running model, or the service must be relaunched from that exact verified candidate before results are claimed.
- A cache-tier experiment uses a 1 GiB SSD quota and a 1 GiB/day write ceiling, with persistent cache disabled. It passes only if the previously lost exact prefix resumes from RAM or disk, memory footprint does not rise, and the follow-up answer matches the baseline's user-visible content/behavior.

## Open questions

None. Use the existing Studio validation limits and the already selected Mac-local skills directory. Preserve the current user-confirmed Thinking-off behavior.
