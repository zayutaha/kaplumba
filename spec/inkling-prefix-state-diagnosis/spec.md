# Diagnose missing exact-prefix states

## Goal

Explain why the real Studio settings-change sequence reports a long common KV-token prefix but `cache=0` and `lost_state=true` on two later requests, even though an earlier follow-up reused 2,944 tokens. Identify the exact lifecycle stage that removes or fails to publish the resumable composite state so the next fix can target the observed cause. If existing evidence is insufficient, add and use a bounded diagnostic build whose tracing is absent from normal builds.

## Non-goals / restrictions

- Do not change default production behavior or install a diagnostic build as the normal Studio engine.
- Any instrumentation must be compile-time opt-in, absent from the default production build, and limited to cache lifecycle events; it must not trace per-token or decode work.
- Workers must not load a model or make live requests. The coordinator may stop the existing single model process, run the saved four-request sequence on one diagnostic process, then restore and verify the original build/configuration. Never overlap model processes.
- Do not change prompt contents, cache identity, sampling, reasoning behavior, model weights, KV values, memory cap, or expert-cache limit.
- Do not recommend retaining additional states or increasing memory unless the current fixed budget can be preserved.
- No always-on tracing, allocation, logging, or overhead on the decode hot path.
- Do not infer the eviction cause from `lost_state` alone or from a token LCP.

## Requirements

1. Use the recorded T1e request bodies, rendered token IDs, cache counters, and exact source/build identity for the baseline sequence.
2. Trace the common boundary (2,912 reported reusable tokens; 2,936 adjacent token LCP) through KV block creation, composite-state publication/capture, state identity, branch/junction construction, reclaim and lookup.
3. Distinguish among state never published at the boundary, capture cut/failure, invalidation, reclaim/eviction, incompatible identity/salt, and a lookup policy that cannot resume despite a present state. Cite exact source paths/functions and connect each inference to available counters or fixtures.
4. Compare the T1 branch-aware candidate’s real live result (two lost-state misses, same as baseline) to its fixture-level test. Explain why that policy did not change the observed result.
5. Recommend the smallest next experiment that can distinguish any remaining causes. It must be reproducible, exact-value preserving, memory bounded, and add no default hot-path overhead. State what a confirming and falsifying result would look like.
6. Keep conclusions within evidence: if current counters cannot prove a lifecycle stage, name the missing observation and do not label the cause as established.
7. If static evidence leaves the cause unresolved, build an isolated diagnostic-only variant that records request ID, block/parent ID, prompt boundary and identity/salt digest for capture scheduling/cuts/results, publication acceptance/rejection, every state-removal path, and lookup selection on the four-request sequence. Do not log every KV block publication unless it carries state; keep the trace focused on lifecycle events.
8. Bound the trace file to 128 KiB and the record count to 512. On overflow, write a reserved explicit `trace_incomplete` marker, stop recording, and continue inference normally; never throw from tracing into model execution or cause the server to restart. The four-request acceptance replay must finish with a complete trace inside both caps.
9. Prove the trace path is absent when its compile-time flag is off, and prove the bounded trace catches deliberate test-fixture removal/publication/reclaim events. Diagnostic builds must reuse exact parent shader libraries only after verifying shader inputs byte-identical.
10. Coordinator may run the saved four-request sequence against one diagnostic model process after the original is stopped; restore the original engine/configuration immediately after capture. No other worker may load a model.

## Acceptance criteria

- A source-linked state-lifecycle trace covers the exact two lost-state requests and the earlier successful 2,944-token reuse.
- The report clearly labels observed facts, source-supported deductions, and unresolved causes.
- The report explains why T1 branch-aware reclaim did not change the live cache result.
- A next diagnostic experiment has bounded scope and pass/fail interpretation; no cache-policy change is made by this diagnostic task.
- A diagnostic build, if needed, demonstrably emits a bounded per-event trace for the same miss sequence, remains behaviorally identical outside logging, and is removed from Studio after evidence capture.
- A trace-cap event never interrupts inference; if the test sequence exceeds either cap, it is reported as incomplete and cannot be used for root-cause attribution.
- After capture, the original engine build, BF16 KV, 8 GiB expert cache, 17 GiB memory limit, and Studio route are restored and verified healthy.

## Open questions

None. The authorized target is the existing `local/inkling-2-mini` Studio path and its recorded Nov 29 settings-change sequence.
