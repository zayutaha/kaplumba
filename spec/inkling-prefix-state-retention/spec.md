# Memory-neutral shared-prefix state retention

## Goal

Keep the exact 2,912-token shared prompt state available across search/tools/thinking option changes while staying inside the existing state-cache budget. The T2 trace shows that this state can be reclaimed while a deeper branch state is in use, which makes the next option variant reread most of the system prompt; another replay retained it, so the failure is pressure-dependent. Find a cache admission, capture, or reclaim policy that protects the shared state without adding cache slots or bytes. This targets repeat prefill/TTFT; it does not claim to improve cold prefill or decode throughput.

## Non-goals / restrictions

- Do not add state slots, raise cache quotas, or increase state bytes/resident footprint.
- Do not pin a state in a way that can prevent memory reclamation or block an active request indefinitely.
- Do not change token, image, salt, KV, weight, sampling, or Thinking identity/semantics.
- Do not reuse conversation-specific tokens across unrelated prompt identities.
- Do not quantize KV or composite state.
- Do not add work to the decode hot path; branch-aware selection belongs only in cache reclaim.
- Do not deploy a candidate unless its build identity is verified and the Studio/cache acceptance passes.
- No added hardware, model download, persistent disk cache, or external storage.
- One model process at a time. Tests must not load a second model.

## Requirements

1. Inspect the exact-build Splash cache reclaim path and state policy. The existing tree is `/Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-profile-src`; its build id matches the running engine when production Makefile constants are applied.
2. Use the two T2 traces to model both outcomes: block 91 at 2,912 tokens reclaimed before request 4 in one run, retained and selected by request 4 in another. Preserve the salted root identity and request sequence.
3. If source supports a bounded policy, protect the common 2,912-token state under pressure through candidate capture/reclaim choice, without changing checkpoint class, pin/use, disk-write, or resume-point safety.
4. Keep the number of state entries and total bytes at or below the existing cache policy. If every candidate is pinned or in use, preserve reclaim progress; do not make memory recovery wait.
5. Preserve exact prompt identity (token blocks, images, cache salt) and resume only an existing state on the matched KV chain.
6. Add a passing real-cache baseline fixture for a salted shared prefix at 2,912 tokens, a deeper state at 2,944 leased by an active request, and an alternate settings variant. Record current state bytes/entries and exact lookup boundaries without changing production policy.
7. Implement one bounded candidate that preserves the shared 2,912-token state under pressure without increasing state bytes/entries. Extend the fixture to assert that the alternate variant resumes at 2,912 after reclaim; an unrelated salt/token must not.
8. Also cover linear/no-branch LRU behavior, pinned/resume-point behavior, disk/offload behavior where supported, and reclaim progress when all states are in use.
9. Prove the test enters actual lookup/admission and fails under sabotage of the exact capture/reclaim policy, then passes after restoring it.
10. Run the focused test and relevant cache regressions without a model. Record whether current Command Line Tools can build the C++ target without Apple's Metal compiler.
11. Report state entry count/bytes and exact cache boundaries. Do not claim a user-visible speedup until a repeated live A/B demonstrates it.
12. For a cache-only C++ change, reuse parent shader libraries only after verifying all Metal inputs are byte-identical; record both hashes and candidate engine build id.
13. Before adopting the candidate, run the saved Studio sequence on one model process. Check repeated option-toggle cache reuse, stream/stop/follow-up health, output exactness, and `/usr/bin/time -l` footprint; restore original engine if any gate fails.

## Acceptance criteria

- A seeded 2,912-token shared-prefix state remains reusable across the saved settings-change sequence without increasing state-cache entries or bytes.
- A subsequent prompt with the same exact tokens/images/salt through that prefix reports a resume boundary of at least 2,912 tokens; different token or salt does not reuse it.
- A different token or salt does not hit the retained state.
- Total resident state bytes and entry count never exceed the existing configured limits; reclaim still progresses if all candidates are shared.
- The focused test fails with a diagnostic when the exact memory-neutral retention path is sabotaged and passes after reverting the sabotage.
- Existing engine cache tests pass. If the test target cannot be compiled on current tools, report the precise compiler failure and leave the change uncommitted/uninstalled.
- The candidate remains isolated and undeployed pending full model and Studio acceptance. If preserving 2,912 tokens requires extra state bytes or blocks reclamation, stop and report the conflict instead of weakening either constraint.

## Open questions

None. This is a bounded implementation attempt; if the only correct approach needs more resident state, stop and report that the memory constraint prevents this fix.
