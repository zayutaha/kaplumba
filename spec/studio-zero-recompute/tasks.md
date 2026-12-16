# Tasks: `studio-zero-recompute`

- [x] **T1:** Make `requestMessages` side-effect-free, add `c.win` hysteresis on Send, and clean up Stop `apiMessages` in `studio.html` + JS/unit test.
- [x] **T2:** Propagate warm-up disconnects in `studio_gateway.py` and yield/abort smartly on Send in `studio.html`.
- [x] **T3:** Implement live-lane Answer Now (`studio.html` -> `studio_gateway.py` -> `server.py`/`backend.py` -> `NativeRuntime`/`Engine`/`Runtime.cpp` `thinkingCutoff`).
- [ ] **T4:** Retain `32`-token-aligned checkpoint on Stop, protect `resumePoint` from short side requests, and log `prefix_tokens`/`matched_tokens`/`state_source` in `Engine.cpp`/`Cache.cpp`/`StateCache.cpp`.
- [ ] **T5:** Run unit tests, `bench_kv_opt_ab.py` parity gate, and 7-scenario live stress-test suite; deploy to `~/.kaplumba/studio-runtime/`.
