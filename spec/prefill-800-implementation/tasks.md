# Ordered task checklist

## S0 — specification (coordinator / Luna design)

- [x] S0.1 Define this implementation spec, scope, owners, ordered gates and constraints. Files: `spec/prefill-800-implementation/{spec,plan,tasks,implementation_notes}.md`. Verify internal mapping and source pointers. Commit: `5c86d9bac2336dd181b932a3f2d1f0aaee1b149a` (scope refinements recorded by follow-up commit).

## T0 — direct Splash process safety (P0 ledger/integration owner)

- [ ] T0.1 Inspect `wt-58-int` HEAD, `runtime/main.mm`, `ProcessFootprintGuard.hpp`, and all existing lock paths. Confirm guard's start precedes model mappings/Metal allocations; establish common lock path and exact launch entrypoint. No model/GPU run. Record fact table in notes.
- [ ] T0.2 Implement process-owned nonblocking `flock` lock in Splash before model allocation on the Rust engine’s canonical path (`$KAPLUMBA_HOME/gpu.lock`, else `$HOME/.kaplumba/gpu.lock`, else the same temp fallback), with RAII/fd lifetime. Busy prints a diagnostic and exits 75 immediately; no wait/queue/bypass. Add and run non-model tests in the same task/commit: simultaneous dummy acquisition (one succeeds, second exits 75), normal release, abrupt child exit release, permission/path failure fails closed. Verify the existing 18 GiB guard stays active using its injected sampler/stop callbacks; sabotage over-limit, zero/failure and stale-sampler cases must trip. Files: Splash engine main/lock module/Makefile and lock/guard tests.
- [ ] T0.3 (Amendment 1: runs via gpujob, not direct) Inspect benchmark direct invocation; ensure direct binary busy exit 75 is propagated and not retried/waited. Never launch the unprotected 681fb7b binary: build the runnable control from 681fb7b plus only the reviewed T0 safety patch. Do not invoke `gpujob.py`, `modellock.py`, `scripts/gpuq`, or any queue. Record exact command templates; test against dummy lock without a model.

## P0 — trustworthy baseline and ledger (P0 ledger/integration owner; after T0)

- [ ] P0.1 Freeze `681fb7b` source/reference evidence and immutable existing identities. The only runnable control is `681fb7b` plus T0’s reviewed safety patch; the original unprotected binary must never load the model. Record exact Splash checkpoint, fixed prompt bytes and observed token count (do not assume 4,788), generation args, cache state and direct launch method; derive target time as observed tokens / 800; stop if missing provenance. No model run until T0 commits and the current lock is proven.
- [ ] P0.2 Produce a per-operation ledger from existing traces and a fresh direct trace only after T0: wall time, host time, chunk lengths, actual expert route/live/padded rows, GPU time, CPU time, event wait vs true idle. Avoid summing overlapping spans.
- [ ] P0.3 Reconcile baseline answer identity and deliberate sabotage gaps for exercised paths. Collect precise OS phys_footprint, idle/follow-up footprint and swap; not rounded-only or resident RSS. Use interleaved paired baseline runs; record spread.
- [ ] P0.4 Independently recompute target feasibility/budget gap (budget agent owns calculation); update coordinator PLAN.md from measured ledger. No P1/P2 model work before explicit P0 acceptance.

## P1 — CPU/GPU co-compute (P1 CPU owner; after P0)

- [ ] P1.1 Re-gate accepted CPU split commit `8619e52` against the `681fb7b` source plus T0 safety patch as control. Include its accepted Amendment 5 status correctly; keep untested T21b2 stash out. Confirm exact tested GDN shape and current 256-panel scratch/event behavior. Write evidence.
- [x] P1.2 PASS (exactness+sabotage): GDN `attn_qkv`, q6_K, N=10240/K=2560, c=8576, panel1024; M1664 0/17,039,360 mismatches and 2,767,930 sabotage mismatches; M1460 0/14,950,400 and 2,428,544 sabotage mismatches. Evidence source-repo commit `ccb7b3fe969c64f896f8870c76d1cf59feb606fe`, `spec/ideas-25tps/58-prefill-800-exact/evidence/p1-panel1024/verify.log`; harness commit `bda9b5a8122629b0fa72d711fd623d7a5d9e0fa3`.
- [x] P1.3 Static reserve check PASS for measured M1664/K2560/Ncpu1664/panel1024: page-rounded `bytesFor`=44,875,776 B (~42.8 MiB), 53.1 MiB below the 96 MiB reserve. This is not an integrated allocation/footprint proof; any future production knob must update both admission and call panel and remeasure.
- [x] P1.4 FAIL speed gate; no integration: five A-B pairs panel256→1024 at fixed c=8576. M1664 combined median 10.552→10.552 ms, 2/5 faster, paired median +0.003 ms. M1460 9.503→9.446 ms, 5/5 faster, paired median −0.071 ms (~0.75%, below 3%). Evidence source-repo commit `49e18eb13805f151955a15ad7894b19d05e5317b`, `spec/ideas-25tps/58-prefill-800-exact/evidence/p1-panel1024/abab/summary.md`. Keep default panel256.
- [x] P1.5 Not run: P1.4 failed its prerequisite gate. No alternate split ratio, row split, or additional projection.
- [x] P1.6 Not run: panel1024 failed the kernel combined-time gate, so it was not integrated and no model-level gate was warranted.

## P2 — cross-chunk expert tile merging (P2 MoE owner; after P0; focused agent package: `p2-r9b/`)

- [ ] P2.1 Capture actual per-chunk routes and sizes after accepted tail optimization; calculate tile padding and bytes. Recompute/qualify the historical −0.47 s estimate without double counting.
- [ ] P2.2 Prove buffer live ranges and group arena budget; design multi-source gather preserving route and per-token combine order and chunk state/KV semantics. Stop if current peak cannot contain the design through proven reuse.
- [ ] P2.3 Resolve pipeline first-submit timeout by precompiling only the needed variants; run T10b's existing per-route A/B probe. Record a timeout as unresolved, not failed identity.
- [ ] P2.4 Implement smallest candidate with chunk boundaries intact; compare per-route intermediate/down outputs bitwise against chunked baseline. Sabotage the actual gather/source selector and prove it is detected.
- [ ] P2.5 Model gate with identity, ABAB5, paste8k, follow-up and high-resolution footprint. Commit only if all applicable gates pass.

## R1 — independent review (review owner; read-only)

- [ ] R1.1 Review T0 implementation/diff/tests before any model run, especially nonblocking semantics, common lock path, fail-closed behavior and guard startup order.
- [ ] R1.2 Review P0 ledger, P1/P2 evidence, paired arithmetic, memory figures and identity/sabotage paths. Report blockers and unsupported claims to coordinator.

## C1/C2 — coordinator closeout

- [ ] C1 Reconcile reviewer findings into `PLAN.md`, `tasks.md`, and implementation notes; update scope before any changed implementation work.
- [ ] C2 Recompute end-to-end status against observed_input_tokens / 800 seconds. Mark 800 achieved only if all identity, speed, footprint, paste8k and follow-up acceptance criteria pass; otherwise report actual result and remaining gap.
