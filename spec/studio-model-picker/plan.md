# Technical plan

## Architecture and data flow

`splash-studio` remains the single backend supervisor. It owns the active Splash server process and a small loopback-only control endpoint. The Studio gateway asks this supervisor for the model catalog and requests a switch by a stable catalog ID. The supervisor resolves that ID from its in-memory catalog (never a client path), prepares a local model with the installed Splash release, stops the old backend, and starts the selected one with the existing port, memory, context, BF16 KV, verify, cache, and concurrency settings. The Studio gateway remains alive and proxies to the same backend URL. The page polls readiness, so it remains open while the engine restarts.

At startup, catalog construction examines each immediate child of `~/.kaplumba/models`. A candidate may contain one supported GGUF target or one supported model directory. Draft-only directories are identified from model metadata/architecture and omitted. Each target is checked with Splash's local preparation API and a family-matched draft; no network fetch is triggered. Preparation failures become disabled catalog entries with a short reason. The current live Inkling model is registered as a pinned choice from its existing prepared model path, without moving its source weights.

## File/module touchpoints

- `spec/studio-rich-components/work/studio_gateway.py`: current gateway source. Add same-origin `/studio/models` and `/studio/models/select` routes; forward catalog/switch requests to a fixed loopback supervisor endpoint; expose backend transition status and invalidate cached model capabilities after a switch.
- `spec/studio-rich-components/work/studio.html`: current Studio page. Turn the model info pill into a picker, render enabled/disabled options, prevent switching during an active completion, show restart/failure state, and refresh model profile once ready.
- `spec/studio-pdf-attachments/gateway/splash-studio`: source launcher currently hardcodes `MODEL_DIR` and owns backend/gateway lifetimes. Make model selection data-driven, add a local control handler, preserve the existing launch settings, and retain the original model as an entry.
- `~/.kaplumba/bin/splash-studio`, `~/.kaplumba/bin/stack-s93/root/server/studio_gateway.py`, and `~/.kaplumba/bin/stack-s93/root/server/studio.html`: deployed copies updated only after source tests and a backup.
- `spec/studio-model-picker/tests/`: focused tests for catalog filtering, path safety, switch lifecycle, rollback, and the browser picker.

## Interfaces and formats

- Catalog response: `{active_id, switching, models:[{id,name,family,enabled,reason}]}`. IDs are generated from stable source-relative paths plus a digest, not accepted as paths.
- Selection request: `{id}` only. The supervisor maps the ID to a prevalidated record.
- Control service binds to `127.0.0.1` on a fixed local port and accepts requests only from the gateway's same-origin/local path; it never accepts model paths from HTTP clients.
- Prepared model directories remain in Splash's existing per-release `splash-models/.resolved` store. User source weights remain in `~/.kaplumba/models`.

## Sequencing and dependencies

1. T1: implement and test catalog discovery, family/draft preparation, and path-safe IDs.
2. T2: implement backend supervisor switching and rollback; test lifecycle with stub processes.
3. T3: add picker UI, transition states, and model-profile refresh; test in browser with a stub control service.
4. T4: deploy with backup and perform real Prime ↔ current Inkling smoke switches.

## Risks and fallbacks

- Local preparation may reject a family or a GGUF. Keep it visible but disabled with the exact useful error; never pass arbitrary paths to the engine.
- A model can pass preparation but fail during engine startup. Keep Studio/gateway alive, report the failure, and restart the previous backend.
- Startup may take minutes. The UI needs a persistent loading state and should continue polling without dropping chat data.
- A process crash during replacement can leave the backend port unavailable. Supervisor owns cleanup and only reports the model active after `/status` is ready.
- The installed runtime and checked-in Studio source are distinct copies. Deploy only the verified source files and keep a timestamped backup of the live launcher and gateway/page.

## Requirement → task mapping

- R1–R3 → T1.
- R4, R7 → T2.
- R5–R6 → T2 and T3.
- R8 and all acceptance evidence → T4.
