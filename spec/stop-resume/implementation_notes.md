# Implementation notes: `stop-resume`

Running log, newest first.

## 2026-12-08 — T5 deploy and live results

- Deployed: `studio-runtime/engine/splash` (`src-7d038ffa…`, backup `splash.bak.20261208-12*`), `studio-runtime/server/{protocol,backend,frontend}.py` (backups `*.pre-stopresume-*`), page mirrored. Backend tests before/after: identical failure set (10 pre-existing in test_fakes/test_images/test_native_backend/test_status_contract/test_stream_keepalive).
- **Restart incident:** the relaunched manager's engine blocked in `open()` on the model GGUF in `~/Downloads` (macOS privacy protection for Downloads; this session got "Operation not permitted"). The user moved the four GGUFs to `~/.kaplumba/models/inkling-2-mini{,-unbound}/`; Splash `.resolved/{d0e8…,a794…}/target|vision` links repointed. Also: relaunching the manager loads its default model (`KAPLUMBA_STUDIO_CURRENT_MODEL` → `inkling-model`, plain IQ3_S); the user's model is selected afterwards with `POST :18822/select {"id": "local-inkling-2-mini-unbound-…-d89ae7cc"}` (Origin `http://127.0.0.1:18821`). The multi-tab-kv restart had the same default-model effect.
- Live (`~/.kaplumba/work/cancel-recompute/turn_cancel.py`): cold conversation (doc + reply, ~16.2k tokens) + a 14.6k-token new message, cancelled at 28,672/30,843; a different follow-up reused **16,224 of 16,244** tokens (before the fix the same shape reused 0). `pages_cache` 0 after the cancel (partial KV not kept), one state entry.
- Page (`page_repro3.cjs`): stop at 9 s → composer restored (14,228 chars), chat 4 messages; next message reused 7,968 of 8,005.
- **Version skew:** backend protocol v18 now; any `splash` without `571ff8f` (branch `multi-tab-kv`) will be refused at startup. Merge branch `multi-tab-kv` before deploying from `kv-opt-lossless`.

## 2026-12-08 — T1–T4

- Engine work on branch `multi-tab-kv` (`~/.kaplumba/work/multi-tab-kv`): T1 `571ff8f` (protocol v18 `turnTokens` at request offset 118, `kRequestFixedBytes` 122, goldens regenerated: client frames from the Python serializer, events by bumping the version bytes); T2 `7aa9009`.
- T2: `Engine::turnBoundary`; an ordinary state boundary in `configureDraftStatePlan` when ≥ `kMinimumJunctionGain` past the restored state (same rule as the head, keeps draft context complete); `settle()` for Cancelled/Stopped with 0 generated tokens and a turn → `Cache::keepStoppedBeforeOutput` (deepest state ≤ turn, `stoppedTip` = that block) and, after `finish()` → `endRequest`, `Cache::trimStoppedTail` (erasable check first, then evict state, then erase; stops at the first held/pinned block).
- Tests: `testStopBeforeOutputKeepsTurnStateAndTrimsTail` (3 cases). Sabotage: ignore the turn bound (`+ blocks.size()`) → "stop before output did not keep the turn's state…"; never erase → "…was not trimmed…"; skip the erasable check → engine aborts with "cannot evict a referenced KV cache block". Gotcha: a sabotage that leaves a parameter unused fails to compile under -Werror and the stale binary then "passes"; always `rm` the test binary before rebuilding.
- All engine suites pass: engine-cache, cache-property, persistent-cache, protocol (golden), engine 498/498. New `build/splash` `src-7d038ffa…`.
- T3 backend: `frontend._turn_tokens` = the last turn opening (user/assistant/tool, `ChatFormat.turn_openings`) before the generation prompt, 0 if not past the head; carried as `turn_tokens` through `backend.py` into the v18 frame. `dev/tests/server/test_turn_tokens.py` (5 tests; sabotage `return 0` → 3 failures). Python protocol tests 38/38. Gotcha: same-size, same-second sabotage edits leave stale `.pyc`; clear `__pycache__` between runs.
- Backend suite needs `openai` (not in the venv): `pip install --target /tmp/stopresume-oai openai`, then `PYTHONPATH=/tmp/stopresume-oai`. With the change: 1,223 tests, 9 failures + 1 error, all in test_fakes/test_images/test_native_backend/test_status_contract/test_stream_keepalive (baseline comparison below).
- T4 page (`stack-s93` studio.html, backup `*.pre-stopresume-*`): `restoreStoppedPrompt()` when a reply aborted by the user produced no output in the same chat: removes the user message, puts its text (before anything typed since) and images/PDFs (blobs from `pdfDb`, same ids) back in the composer; a chat left empty leaves Recents. Headless check (warm history, stop at 1.5 s): composer holds the 14,228-char prompt, chat has 4 messages; resend from the composer carried one copy and reused 8,000 of 12,789 tokens.

## 2026-12-08 — findings

See spec.md Findings. Repro scripts: `~/.kaplumba/work/cancel-recompute/` (`cold_cancel.py`, `probe.py`, `page_repro2.cjs`).
