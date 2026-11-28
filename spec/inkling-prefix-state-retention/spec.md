# Memory-neutral shared-prefix state retention

## Goal

Improve cache reuse when separate chats or option suffixes share a long exact prompt prefix. When Splash must reclaim a composite model state, prefer to keep an already-existing state at a genuinely branched KV prefix over a state whose KV path has no competing branch, while staying inside the current state-memory budget. This targets repeat prefill/TTFT; it does not claim to improve cold prefill or decode throughput.

## Non-goals / restrictions

- Do not add state slots, raise cache quotas, or increase state bytes/resident footprint.
- Do not change token, image, salt, KV, weight, sampling, or Thinking identity/semantics.
- Do not reuse conversation-specific tokens across unrelated prompt identities.
- Do not quantize KV or composite state.
- Do not add work to the decode hot path; branch-aware selection belongs only in cache reclaim.
- Do not deploy a candidate unless its build identity is verified and the Studio/cache acceptance passes.
- No added hardware, model download, persistent disk cache, or external storage.
- One model process at a time. Tests must not load a second model.

## Requirements

1. Inspect the exact-build Splash cache reclaim path and state policy. The existing tree is `/Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-profile-src`; its build id matches the running engine when production Makefile constants are applied.
2. If source supports a bounded policy, prefer reclaiming non-shared/leaf states before a state attached to a KV block with multiple distinct children. Preserve existing checkpoint class, pin/use, disk-write, and resume-point rules.
3. Keep the number of state entries and total bytes at or below the existing cache policy. If every candidate is shared or pinned, retain existing reclaim behavior rather than blocking memory recovery.
4. Preserve exact prompt identity (token blocks, images, cache salt) and resume only an existing state on the matched KV chain.
5. Add a focused real-cache regression test covering a shared-prefix branch, leaf alternatives, no-branch LRU behavior, pinned/resume-point behavior, disk/offload behavior where fixture supports it, and salt/token isolation.
6. Prove the regression test enters actual lookup/admission and fails under deliberate sabotage of the branch-priority path, then passes after reverting sabotage.
7. Run the focused test and existing cache regressions without requiring a model process. Record whether the current Command Line Tools can build this C++ target without Apple's Metal compiler.
8. Report measured state bytes and cache boundaries. Do not claim a user-visible speedup until a later A/B on the existing single process demonstrates it.
9. For a cache-only C++ change, a candidate build may reuse the exact `splash.metallib` and `host-step.metallib` from the verified parent build only after verifying the candidate's Metal sources and kernel headers are byte-identical to that parent. Record both library hashes and the new engine build id. Do not reuse libraries for any kernel/ABI source change.
10. Before adopting the candidate, run a same-model, one-process live A/B against the existing Studio route. Check the affected prefix-cache behavior, stream/stop/follow-up health, and `/usr/bin/time -l` footprint against the recorded baseline; revert to the original engine if any required gate fails.

## Acceptance criteria

- A seeded shared-prefix state survives a reclaim when a less-shared eligible state can be reclaimed instead.
- A subsequent prompt with the same exact tokens/images/salt through that prefix reports the expected nonzero resume boundary.
- A different token or salt does not hit the retained state.
- Total resident state bytes and entry count never exceed the existing configured limits; reclaim still progresses if all candidates are shared.
- The focused test fails with a diagnostic when the exact branch-priority branch is sabotaged and passes after reverting the sabotage.
- Existing engine cache tests pass. If the test target cannot be compiled on current tools, report the precise compiler failure and leave the change uncommitted/uninstalled.
- The candidate remains isolated and undeployed pending full model and Studio acceptance.

## Open questions

None. This is a bounded implementation attempt; if the only correct approach needs more resident state, stop and report that the memory constraint prevents this fix.
