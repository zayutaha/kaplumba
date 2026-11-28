# Plan

## Architecture

Keep Inkling loaded once by Splash at `127.0.0.1:9321`. Extend the existing `studio_gateway.py` with an opt-in Splash backend mode. That mode reads readiness/context/model metadata from Splash `/status` and `/v1/models`, passes OpenAI chat requests through without llama-server field renames, and serves the same `studio.html` and assets. Run the gateway at port 18821. The unmodified `splash-studio --port 18821` detects `/status.ready`, reuses the service, and opens its existing UI instead of starting its default Qwen model.

## Touchpoints

- `~/.kaplumba/bin/stack-s93/root/server/studio_gateway.py`: add an opt-in Splash adapter while retaining current llama-server behavior.
- `~/.kaplumba/bin/stack-s93/root/server/studio.html` and `studio-assets/`: read-only UI assets; do not modify.
- `~/.kaplumba/bin/splash-studio`: read-only launcher; use existing `--port` reuse behavior.
- Live services: Splash Inkling remains on port 9321; Unsloth-style Studio gateway on 18821; port 3000 remains stopped.

## Sequence

1. Commit this spec.
2. Implement and syntax-check the opt-in Splash backend mode.
3. Start the gateway, validate status/model/assets and stream behavior against the one running Splash model.
4. Run the unchanged launcher on port 18821 and confirm it reuses the gateway.
5. Verify the browser's first turn, follow-up, and cancellation; record evidence and commit notes.

## Risks and fallbacks

- Splash has no `/props`; Splash mode must use `/status` and `/v1/models` and must not call the llama-specific path.
- Splash and llama-server share most OpenAI chat fields but differ in sampling names and template/token helpers. Keep modes explicit and do not silently translate Splash fields.
- The Studio's optional typeahead/private-token APIs may differ; main streaming chat is required, while unsupported warmup helpers should fail quietly as the page already permits.
- The existing port-3000 UI must remain stopped. The old `splash-studio` implementation must remain byte-for-byte unchanged.

## Requirement mapping

| Requirement | Task |
|---|---|
| R1–R3 Splash gateway protocol and existing UI | T1 |
| R4 original launcher reuse without another model | T1 |
| R5 UI chat flow and stopped port 3000 | T1 |
