# Tasks

- [ ] T1 `research` and memory reporting: establish phase ledger and matched baseline; compare allocator counters with OS physical footprint and validate phase transitions.
- [ ] T2 trace tooling: capture held-out real prose routes, slot ownership and read timing for sampled MTP and long outputs; verify completeness, request identity and causal joins.
- [ ] T3 cache design and offline replay: assess shared byte-budget layouts, lease safety, fragmentation, admission and candidate eviction policies; validate replay against actual slot events, then screen held-out traces.
- [ ] T4 `ExpertStore.*`, allocator and binding files: implement the selected small reversible steps under an explicit option, with accounting and refusal/rollback tests; update notes and commit each verified step.
- [ ] T5 runtime and sampling tests: verify target-equivalent greedy and distribution-exact sampled output, GPU lifetime, cancellation, pressure, lane reuse, DFlash and target-only regressions; demonstrate fail-first negative controls.
- [ ] T6 measurement harness/evidence: run trace-off interleaved A/B and control/control experiments on distinct prose prompts with 1,000 outputs and requested policy; measure physical footprint, SSD bytes, exposed wait, throughput, prefill and TTFT.
- [ ] T7 audit all requirements and evidence; record limitations, update tasks and commit each completed step. Keep parent 25 tok/s goal open until its own acceptance is proved.

Before implementation, split T4 into individual file-owned changes with a verification command each; update this checklist and commit every completed step under repository rules. Resolve checkpoint identity and measurement gates before T4. T1/T2 must record baseline correctness, cache occupancy, SSD bytes/wait, pressure, trace hashes and held-out boundaries. T5 must use an independent sampled probability reference and fail-first controls. T6 must follow the control/control noise-envelope method in the spec, archive exact prompts, token IDs and seeds, and distinguish EOS, cancellation and pressure cases.
