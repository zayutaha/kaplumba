# Connect Splash Studio to the running Inkling service

## Goal

Let the existing `~/.kaplumba/bin/splash-studio` launcher open the Splash UI served by the already-running Inkling Splash backend, without starting a second model or showing the separate Kaplumba UI on port 3000.

## Non-goals / restrictions

- Do not change the existing default Qwen launch behavior when no connection option is given.
- Do not start, stop, or modify the connected Splash model process.
- Do not use llama.cpp, change target or draft weights, alter sampling, or quantize KV.
- Do not start or expose the Kaplumba UI on port 3000.
- Do not add code to the Kaplumba product for this launcher bridge; the launcher lives in `~/.kaplumba/bin`.

## Requirements

1. Add a `--connect URL` option to `~/.kaplumba/bin/splash-studio` that attaches to an already-running local Splash service.
2. Before opening a browser, require the URL to be loopback HTTP and Splash `/status` to report `ready: true`; report a useful error otherwise.
3. Open the connected service's own `/` page and do not start/stop a model or leave an unnecessary gateway process.
4. Keep the current no-option Qwen behavior and `--no-open` behavior intact.
5. Verify the launcher in connect mode against the live Inkling backend and verify port 3000 stays stopped.

## Acceptance criteria

- `splash-studio --connect http://127.0.0.1:9321 --no-open` exits successfully only when Splash is ready and prints the connected UI URL.
- A non-ready or non-loopback URL fails before opening a page.
- Connect mode creates no new inference process; the already-running model remains ready.
- `splash-studio --connect http://127.0.0.1:9321` opens the Splash-served UI; `http://127.0.0.1:3000` has no listener.
- No-option behavior remains unchanged by inspection.

## Open questions

None. The user explicitly requested that the port-3000 UI be removed and that the existing `~/.kaplumba/bin/splash-studio` launcher be used.
