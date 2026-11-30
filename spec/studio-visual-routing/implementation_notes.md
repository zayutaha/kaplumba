# Implementation notes

- Live gateway root is `~/.kaplumba/bin/stack-s93/root/server` (default `KAPLUMBA_STUDIO_GATEWAY_ROOT` baked into `studio-model-manager`). At start its `studio_tools.py`, `studio.html`, `studio_gateway.py` and `skills/` were byte-identical to `spec/studio-rich-components/work/` (including the user's uncommitted `studio.html` edits).
- `~/.kaplumba/bin/studio-model-manager` ignores `--help` and starts the whole stack (backend 9321, gateway 18821, manager UI 18822). Do not run it "just to read help".
- A stale gateway from `/private/tmp/rc-old` (2026-11-29 code, old render_widget prompt) listens on 18826. Left alone.
- Baseline offline: `python3 -m unittest tests/test_components.py` 38/38 OK; `python3 test_battery_scorer.py` failures 0 (from `spec/studio-rich-components`).
- T2: checker self-test 16/16. Sabotage observed: `check()` forced to `return None` -> 11 failures + 1 failure-mode error in the self-test; min_text rule disabled -> `test_l_squeezed_fails` fails (TypeError on assertIn None). Both reverted.
- battery.py keeps only the last round's text in `final_text`; run_ab.py wraps `battery.http` to collect every assistant message into `all_text` (the checker prefers it). battery.py itself is unchanged.
- run_ab.py prepends the page's `formatting` line (regex from studio.html) to each arm's system; it omits the per-turn control-policy system message the page adds.
- T3: guidance now a trigger list with skill IDs and examples (1512 chars total system from /studio/tools, was ~1190). Dropped the math sentence from GUIDANCE: the page's formatting line already carries it. Reference txt files regenerated from the module.
- T4: skills rewritten with triggers, one example each, field limits copied from studio-assets/component-schemas.json, SVG plan/contrast/check restored, code-tools examples restored. web-research untouched.
