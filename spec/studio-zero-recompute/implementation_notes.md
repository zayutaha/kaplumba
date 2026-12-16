# Implementation Notes: `studio-zero-recompute`

## Investigation Summary (2026-12-07, Luna + Neon)

- **Answer now** (`studio.html:2346`, `studio_gateway.py:483`, `server.py:727`): aborted stream and posted text-only `/v1/completions`, dropping image inputs/identities (e.g. `20,128/20,262` hit dropped to `2,944/21,126` -> `32.9s` recompute).
- **Stop + follow-up** (`studio.html:1735,1843,2404`, `Engine.cpp:150,2350`): `apiMessages` dropped reasoning-only turns or injected `'Stopped.'` tool results; `requestMessages` mutated `c.win` during draft/warm-up (`27 -> 10` messages -> `0` hit).
- **Random ~1m follow-ups** (`studio.html:1825,2742,3058`, `Cache.cpp:318`): `c.win` mutation, `12.1s` attachment warm-up blocking Send, and `StateCache` losing deepest state while KV matched.
- Neon's 7-scenario stress-test matrix and edge-case checklist recorded in `spec.md` / `plan.md`.

## T1 and T2 implementation (2026-12-07)

- Send measures the rendered prompt through the gateway, including the system prefix, tool schemas and expanded media. The trim search uses whole user turns and a 65% watermark after overflow. The browser applies the proposed window after attachment persistence succeeds and sends the same body it measured. Speculative callers read the current window.
- With Splash typeahead enabled, the gateway uses the prepared prompt token IDs. With it disabled, it counts the rendered prompt and measures the difference between expanded and unexpanded image-only probes. The offline fallback test checks that both probes use identical Chat prompt data after Anthropic input conversion.
- Stop history retains assistant text, reasoning and completed tool pairs. It drops invalid arguments, missing results and legacy synthetic `Stopped.` results. Tool responses arriving after cancellation cannot write a result.
- Send cancels mismatched warm-ups as soon as it has an identity to compare. It allows up to 125 ms for a matching warm-up after the send body is finalized. The gateway watches for browser EOF while it waits for upstream headers and chunks. On EOF it shuts down the upstream socket to trigger Splash cancellation. The socket-pair tests use a silent fake backend and no model server.
- From the stack-s93 server directory, run `node --test /tmp/test_szr_t1t2.mjs` and `PYTHONDONTWRITEBYTECODE=1 ~/.kaplumba/splash-runtime/.venv/bin/python /tmp/test_szr_t1t2.py`. The suites passed 8/8 and 4/4. The existing Studio Memory suite passed 13/13 and the prompt-rewrite checker self-test passed.
- Run `/opt/homebrew/bin/python3 /tmp/szr_sabotage.py` to reproduce the sabotage checks on temporary copies. All 14 variants exited 1 with their expected assertion and exited 0 after restoration. The hysteresis fixture retained 65 of a 104-token prompt budget. Both disconnect tests hit the 750 ms EOF deadline solely when upstream shutdown was removed. The other variants caught a speculative window mutation, malformed arguments, an unpaired call, a legacy synthetic result, a surviving mismatch, a match that exceeded its wait, date drift, a missing count flag, an uncommitted Send window and both sides of the PDF count fallback.
- T1 and T2 were verified offline without a commit, model start or restart. Live stress tests and model parity remain under T5.

## T1 & T2 Completed (2026-12-07)

- Modified `/Users/zayaantaha/.kaplumba/bin/stack-s93/root/server/studio.html` and `studio_gateway.py`:
  - `requestMessages` is read-only unless `commitWindow = true` (Send only); Send measures actual rendered + media-expanded tokens and trims whole turns to 65% watermark.
  - `apiMessages` strips incomplete tool-call JSON arguments and drops unpaired `tool_calls` (no synthetic `'Stopped.'`).
  - `studio_gateway.py` closes upstream socket immediately on browser disconnect (even before headers or between chunks); Send aborts mismatched warm-ups immediately and yields up to 125ms for exact matching warm-ups.
- Verification: Node 8/8, Python 4/4, Studio Memory 13/13, 14/14 sabotage checks verified.

## T3 implementation (2026-12-07)

- Studio opts into live Answer Now on each streamed chat round. The server flushes the round's opaque request ID in `X-Splash-Request-Id` after submission, while the native request can still be in prefill. The gateway forwards that header and applies the cache-purge loopback guard to the new control route. Browser origins must match the gateway's Host and port on both control routes.
- The browser posts the ID to `/v1/chat/answer-now` once per round and keeps reading the same SSE response. The server looks up the active job and sends a non-terminal `AnswerNowFrame` for its native request ID. The old text-only continuation route was removed.
- The engine latches the control through admission. Runtime applies it through Splash's thinking cutoff with the model's existing closing token sequence and grammar checks. An unconstrained click during the final prefill command can replace its uncommitted initial selection at completion. A constrained lane applies the cutoff at its first selection boundary where the grammar permits the close. Models that open their own reasoning must commit the opening tokens first. If an in-flight verify commits a natural close or a tool opener that ends reasoning, it consumes the queued control before the next selection.
- The CPU build used the three requested test targets with the existing metallibs. The protocol suite, 492 engine tests and 54 native-loop tests passed. The production `Runtime.cpp` object compiled separately. The 36 existing Python protocol tests, 4 targeted Python tests and 1 targeted Node stream test passed. T1/T2 regression checks passed 12/12. The broader optional Python runtime and request-lifetime suites could not load their SDK dependencies in the available environment.
- Reproduce the targeted tests with `PYTHONDONTWRITEBYTECODE=1 ~/.kaplumba/splash-runtime/.venv/bin/python /tmp/test_szr_t3.py` and, from stack-s93's `server` directory, `node --test /tmp/test_szr_t3.mjs`. The sabotage runner `python3 /tmp/szr_t3_sabotage.py` builds or loads modified copies under `/tmp`. No service restart, GPU run, or commit was performed. Live stress and parity remain in T5.
- All 10 sabotage variants failed with the intended assertion. They covered the wrong native frame type, a lost prefill queue, an unchanged first-selection budget, duplicate control delivery, a stale control crossing a natural close into a reopened block, a stripped gateway ID header, a missing loopback check, a Python Stop opcode in place of Answer Now, an aborted browser SSE stream and duplicate browser control POSTs. Clean sources passed after those checks.
