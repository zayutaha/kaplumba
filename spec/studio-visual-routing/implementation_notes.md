# Implementation notes

- Live gateway root is `~/.kaplumba/bin/stack-s93/root/server` (default `KAPLUMBA_STUDIO_GATEWAY_ROOT` baked into `studio-model-manager`). At start its `studio_tools.py`, `studio.html`, `studio_gateway.py` and `skills/` were byte-identical to `spec/studio-rich-components/work/` (including the user's uncommitted `studio.html` edits).
- `~/.kaplumba/bin/studio-model-manager` ignores `--help` and starts the whole stack (backend 9321, gateway 18821, manager UI 18822). Do not run it "just to read help".
- A stale gateway from `/private/tmp/rc-old` (2026-11-29 code, old render_widget prompt) listens on 18826. Left alone.
- Baseline offline: `python3 -m unittest tests/test_components.py` 38/38 OK; `python3 test_battery_scorer.py` failures 0 (from `spec/studio-rich-components`).
