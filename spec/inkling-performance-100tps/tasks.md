# Tasks

- [x] T1 — Survey prior measured work and current installed model/runtime; identify evidence-backed exact decode/prefill candidates. Read-only Luna worker report completed; no model requests. Report commit pending coordinator.
- [x] T2 — Captured the single-process model/build/settings, all 9 sampled 256-token decode cases, all 12 cold-prefill sizes/repeats, 8K follow-up cache reuse, and current/peak OS footprint. Evidence commit: `b9b22348b31229b4f1c284a721a7fffb74441862`. Footprint was sampled on the existing process (13 GB current, 15 GB peak); it is not a `/usr/bin/time -l` comparison against an earlier build, so final no-growth acceptance remains open.
- [ ] T3+ — For each selected candidate, add a focused spec before implementation; implement and exactness-test one reversible change, update notes/tasks, and commit immediately.
- [ ] T-final — Run full decode/prefill/memory acceptance, capture logs, and verify the existing Studio path.
