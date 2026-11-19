# Ordered task checklist

## S0 — specification (coordinator / Luna design)

- [x] S0.1 Define this implementation spec, scope, owners, ordered gates and constraints. Files: `spec/prefill-800-implementation/{spec,plan,tasks,implementation_notes}.md`. Verify internal mapping and source pointers. Commit: `5c86d9bac2336dd181b932a3f2d1f0aaee1b149a` (scope refinements recorded by follow-up commit).

## T0 — direct Splash process safety (P0 ledger/integration owner)

- [x] T0.1 DONE (read-only; no code commit). Fact table from copilot run, corrected by coordinator for the Rust fallback path: guard starts at `runtime/main.mm:457`; lock inserted right after it; canonical path `KAPLUMBA_HOME`, else `HOME/.kaplumba`, else TMPDIR/tmp (`crates/engine/src/gpu_lock.rs:101-107`). Recorded in implementation_notes.md under "## T0 (copilot) / R1.1 (freebuff)".
- [x] T0.2 DONE commit `deaa890` (4 files: Makefile, runtime/main.mm, runtime/engine/GpuProcessLock.hpp, dev/tests/engine/splash_lock_guard_test.cpp). Tests pass via gpujob; sabotage failures recorded in notes. Review round 1 fixes (O_CLOEXEC, create parent dir) applied; the fixes were verified by coordinator and copilot but NOT re-reviewed by an independent reviewer.
- [~] T0.3 PARTIAL (not complete). Direct Splash binary propagates 75 (commit deaa890): locked run gives rc 75 with 'GPU lock is busy' before model parsing; unlocked run takes/releases the lock and reaches the model check (rc 64). Driver fix PROPOSED, NOT APPLIED: `t03-run-driver-proposed.patch` (against `58-prefill-800-exact/bench/run.py`; stops on busy, unit-tested with stubs: pass, sabotage fails with 'busy exit 75 did not raise SystemExit(75)'). OPEN BLOCKER for the patch: `server/runtime.py:1384-1392` and `server/crash_trace.py` do not map the Splash child's exit 75 to the server's own exit code, so the patch's trigger string 'server died during load rc=75' may never match; the stub test does not prove the end-to-end chain. Still open: `45-.../bench/carry.py:44-46`, `46-.../bench/r95.py:37-39`, `48-.../bench/r95.py:37-39` sleep and retry on busy; `58-.../bench/run.py` waitfree() waits up to 2700 s (must not be used with the direct lock).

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

- [x] R1.1 DONE: independent review (copilot in reviewer role; freebuff refused a second session). Verdict: no blocker. Findings: MEDIUM missing O_CLOEXEC; LOW parent dir not created. Both fixed in `deaa890`. Nonblocking flock, path precedence, guard-before-lock order, and the runner's separate model-run.lock all checked OK.
- [ ] R1.2 Review P0 ledger, P1/P2 evidence, paired arithmetic, memory figures and identity/sabotage paths. Report blockers and unsupported claims to coordinator.

## C1/C2 — coordinator closeout

- [ ] C1 Reconcile reviewer findings into `PLAN.md`, `tasks.md`, and implementation notes; update scope before any changed implementation work.
- [ ] C2 Recompute end-to-end status against observed_input_tokens / 800 seconds. Mark 800 achieved only if all identity, speed, footprint, paste8k and follow-up acceptance criteria pass; otherwise report actual result and remaining gap.

- [x] P0.2a (`b6f1c2c9`) Freeze the canonical prompt, five fresh-server control results, per-layer route census, and first-token packed-file ranges. Recount real tiles, corrupt a descriptor to verify the row check, and compare a global eight-row diagnostic. Evidence and reproduction instructions are under `evidence/paste4788/`.
- [ ] P0.2b Apply the storage and compute admission gates to a new exact candidate. P0.2a does not close the per-operation CPU/GPU critical path, memory and follow-up proofs.
