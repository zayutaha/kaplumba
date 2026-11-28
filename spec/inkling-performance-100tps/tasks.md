# Tasks

- [ ] T1 — Survey prior measured work and the current installed model/runtime; identify evidence-backed exact decode and prefill candidates. Read-only Luna worker; no model or live requests. Commit survey report before coordinator benchmarks.
- [ ] T2 — Record baseline model/build/settings, sampled decode cases, 1K/2K/8K/16K prefill, cache hits, and physical footprint on the single running service. Coordinator owns model requests.
- [ ] T3+ — For each selected candidate, add a focused spec before implementation; implement and exactness-test one reversible change, update notes/tasks, and commit immediately.
- [ ] T-final — Run full decode/prefill/memory acceptance, capture logs, and verify the existing Studio path.
