# Plan

## Architecture

Keep Inkling loaded once by Splash at `127.0.0.1:9321`. Extend the existing `studio_gateway.py` with an opt-in Splash backend mode. That mode reads readiness/context/model metadata from Splash `/status` and `/v1/models`, passes OpenAI chat requests through without llama-server field renames, and serves the same `studio.html` and assets. Run the gateway at port 18821. The unmodified `splash-studio --port 18821` detects `/status.ready`, reuses the service, and opens its existing UI instead of starting its default Qwen model.

## Touchpoints

- `~/.kaplumba/bin/stack-s93/root/server/studio_gateway.py`: add an opt-in Splash adapter while retaining current llama-server behavior.
- `~/.kaplumba/bin/stack-s93/root/server/studio.html`: preserve bottom scroll after a response; attach a per-conversation `cache_salt`; accept picker and drag/drop image attachments with a pre-send thumbnail; render sanitized SVG tool results. Open successful drawing previews automatically and use the themed chat surface behind SVGs with no user-specified canvas fill. Snapshot the owning conversation for asynchronous generation/prefill and clear typeahead state on chat switches. Honor the off toggle in request settings, suppress reasoning display while off, and retain a visible progress indicator through hidden reasoning/prefill.
- `~/.kaplumba/bin/stack-s93/root/server/studio_tools.py`: add a bounded `draw_svg` tool and SVG sanitizer.
- Splash model assembly under `~/.kaplumba/verify/inkling/`: add a link to the exact BF16 mmproj at `vision/mmproj.gguf`; retain the existing target, drafter and tokenizer links.
- `studio-assets/models.json`: add a generic Inkling profile only if the existing catch-all does not meet the UI's documented sampling defaults.
- `~/.kaplumba/bin/splash-studio`: read-only launcher; use existing `--port` reuse behavior.
- Live services: Splash Inkling remains on port 9321; Unsloth-style Studio gateway on 18821; port 3000 remains stopped.

## Sequence

1. Commit this spec.
2. Implement and syntax-check the opt-in Splash backend mode.
3. Start the gateway, validate status/model/assets and stream behavior against the one running Splash model.
4. Run the unchanged launcher on port 18821 and confirm it reuses the gateway.
5. T2: fix end-of-turn scrolling and scope prefix reuse with `cache_salt=chat.id`; verify within-chat reuse and no cross-chat prefix match.
6. T3: tune the existing 8 GiB expert cache without changing weights, KV, sampler or memory ceiling; benchmark decode variety and 1K/2K/8K/16K prefill, interleaving comparable settings.
7. T4: test the exact BF16 mmproj with Splash's model/vision checks, link it into the model assembly, expose image modalities and UI attachment, then measure image peak footprint.
8. T5: add an opt-in SVG drawing tool with a conservative sanitizer and safe image preview; verify via screenshot and adversarial SVG fixtures.
9. Verify the browser's first turn, follow-up, cancellation, new-chat cache isolation, scroll, image input, and drawing; record evidence and commit notes. A successful `draw_svg` call ends that tool loop so the model does not duplicate drawings on the following round.
10. T6: trace Splash's block-prefix and cache-salt behavior. Suppress background warm requests for blank chats and settings-only changes. Use a shared exact-prefix cache namespace only if tests show the system prefix hits while tokens after the first chat divergence do not; measure footprint and retain exact KV. Otherwise record the supported boundary.

## Risks and fallbacks

- Splash has no `/props`; Splash mode must use `/status` and `/v1/models` and must not call the llama-specific path.
- Splash and llama-server share most OpenAI chat fields but differ in sampling names and template/token helpers. Keep modes explicit and do not silently translate Splash fields.
- The Studio's optional typeahead/private-token APIs may differ; main streaming chat is required, while unsupported warmup helpers should fail quietly as the page already permits.
- The existing port-3000 UI must remain stopped. The old `splash-studio` implementation must remain byte-for-byte unchanged.
- Splash has no public KV-cache purge route; only `/v1/memory/release` is public and releases model weights. `cache_salt` isolates conversation prefixes without destroying same-chat reuse; exact physical KV reclamation remains Splash's memory-governor behavior and must be measured.
- The UI attachment and image-content schema must match the currently loaded Splash multimodal API. Do not advertise vision until the projector-backed model passes `vision-check` and a real image request.
- The 8 GiB cache has already missed 60 tok/s on some samples and prompt processing has measured about 600 tok/s. The new thresholds may remain unmet; retain every negative result and don't trade answer distribution or memory for a headline rate.

## Requirement mapping

| Requirement | Task |
|---|---|
| R1–R3 Splash gateway protocol and existing UI | T1 |
| R4 original launcher reuse without another model | T1 |
| R5 UI chat flow and stopped port 3000 | T1 |
| R6 stable scrolling and per-chat cache isolation | T2 |
| R7 8 GiB speed and prefill targets | T3 |
| R8 BF16 image projector and image input | T4 |
| R9 SVG drawing and safe rendering | T5 |
| R10 no blank/settings-triggered prefill and safe shared system prefix | T6 |
| R11 auto-open SVG preview and theme-matched default canvas | T7 |
| R12 conversation ownership and KV-prefix isolation | T8 |
| R13 no-thinking request and transcript behavior | T9 |
| R14 visible progress while thinking is hidden | T10 |
| R15 drag/drop image attachment and composer thumbnail | T11 |
| R16 server/model no-thinking generation behavior | T12 |
