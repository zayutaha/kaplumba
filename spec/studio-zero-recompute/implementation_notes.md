# Implementation Notes: `studio-zero-recompute`

## Investigation Summary (2026-12-07, Luna + Neon)

- **Answer now** (`studio.html:2346`, `studio_gateway.py:483`, `server.py:727`): aborted stream and posted text-only `/v1/completions`, dropping image inputs/identities (e.g. `20,128/20,262` hit dropped to `2,944/21,126` -> `32.9s` recompute).
- **Stop + follow-up** (`studio.html:1735,1843,2404`, `Engine.cpp:150,2350`): `apiMessages` dropped reasoning-only turns or injected `'Stopped.'` tool results; `requestMessages` mutated `c.win` during draft/warm-up (`27 -> 10` messages -> `0` hit).
- **Random ~1m follow-ups** (`studio.html:1825,2742,3058`, `Cache.cpp:318`): `c.win` mutation, `12.1s` attachment warm-up blocking Send, and `StateCache` losing deepest state while KV matched.
- Neon's 7-scenario stress-test matrix and edge-case checklist recorded in `spec.md` / `plan.md`.
