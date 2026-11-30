# Technical plan

## Architecture and data flow

Add a Rust model-manager binary in the existing `kaplumba-server` crate. It becomes the process supervisor for the Splash backend and existing Studio gateway, and exposes a separate loopback-only control endpoint on port 18822. The Studio page calls that endpoint with a fixed origin and catalog ID; CORS is restricted to the primary Studio origin. The manager resolves IDs from its in-memory catalog (never a client path), prepares local models through Splash's already-installed local-preparation API, stops the old backend, and starts the selected one with the existing port, memory, context, BF16 KV, verify, cache, and concurrency settings. It also restarts the lightweight gateway with the new model ID and capabilities. The Studio page stays loaded in the browser and polls readiness during the restart. The installed `splash-studio` entry point becomes a small shell wrapper that runs the Rust manager; no new Python application code is introduced.

At startup, catalog construction examines each immediate child of `~/.kaplumba/models`. A candidate may contain one supported GGUF target or one supported model directory. Draft-only directories are identified from model metadata/architecture and omitted. Each target is checked with Splash's local preparation API and a family-matched draft; no network fetch is triggered. Preparation failures become disabled catalog entries with a short reason. The current live Inkling model is registered as a pinned choice from its existing prepared model path, without moving its source weights.

## File/module touchpoints

- `crates/server/src/bin/studio_model_manager.rs`: new Rust loopback service and process supervisor. Owns catalog, ID validation, preparation subprocess calls to the installed Splash API, engine lifecycle, rollback, and CORS.
- `spec/studio-rich-components/work/studio.html`: current Studio page. Turn the model info pill into a picker, render enabled/disabled options, prevent switching during an active completion, show restart/failure state, and refresh model profile once ready.
- `scripts/splash-studio-models`: small shell entry point that execs the built Rust manager; deployed as `~/.kaplumba/bin/splash-studio` after backup.
- `~/.kaplumba/bin/splash-studio` and `~/.kaplumba/bin/stack-s93/root/server/studio.html`: deployed copies updated only after source tests and a backup. The Python gateway remains unchanged.
- `spec/studio-model-picker/tests/`: focused tests for catalog filtering, path safety, switch lifecycle, rollback, and the browser picker.

## Interfaces and formats

- Catalog response: `{active_id, switching, models:[{id,name,family,enabled,reason}]}`. IDs are generated from stable source-relative paths plus a digest, not accepted as paths.
- Selection request: `{id}` only. The supervisor maps the ID to a prevalidated record.
- Control service binds to `127.0.0.1:18822`, accepts only the exact primary Studio origin via CORS, and never accepts model paths from HTTP clients.
- Prepared model directories remain in Splash's existing per-release `splash-models/.resolved` store. User source weights remain in `~/.kaplumba/models`.

## Sequencing and dependencies

1. T1: implement and test catalog discovery, family/draft preparation, and path-safe IDs in Rust.
2. T2: implement backend supervisor switching and rollback in Rust; test lifecycle with stub processes.
3. T3: add picker UI and the local control API client; test in browser with a stub control service.
4. T4: install the Rust manager/wrapper, deploy with backup, and perform real Prime ↔ current Inkling smoke switches.

## Risks and fallbacks

- Local preparation may reject a family or a GGUF. Keep it visible but disabled with the exact useful error; never pass arbitrary paths to the engine.
- A model can pass preparation but fail during engine startup. Keep Studio/gateway alive, report the failure, and restart the previous backend.
- Startup may take minutes. The UI needs a persistent loading state and should continue polling without dropping chat data; the gateway process can restart without closing the browser page.
- A process crash during replacement can leave the backend port unavailable. Supervisor owns cleanup and only reports the model active after `/status` is ready.
- The installed runtime and checked-in Studio source are distinct copies. Deploy only the verified source files and keep a timestamped backup of the live launcher and gateway/page.

## Requirement → task mapping

- R1 → T1a; R2–R3, R7 → T1b.
- R4–R5 → T2.
- R6 → T3.
- R8 and all acceptance evidence → T4.
