# Diagnose missing exact-prefix states

## Goal

Explain why the real Studio settings-change sequence reports a long common KV-token prefix but `cache=0` and `lost_state=true` on two later requests, even though an earlier follow-up reused 2,944 tokens. Identify the exact lifecycle stage that removes or fails to publish the resumable composite state so the next fix can target the observed cause.

## Non-goals / restrictions

- Read-only source and evidence audit; do not edit or deploy production code.
- Do not load a model, start a second model process, or make live requests.
- Do not change prompt contents, cache identity, sampling, reasoning behavior, model weights, KV values, memory cap, or expert-cache limit.
- Do not recommend retaining additional states or increasing memory unless the current fixed budget can be preserved.
- No always-on tracing or overhead on decode.
- Do not infer the eviction cause from `lost_state` alone or from a token LCP.

## Requirements

1. Use the recorded T1e request bodies, rendered token IDs, cache counters, and exact source/build identity for the baseline sequence.
2. Trace the common boundary (2,912 reported reusable tokens; 2,936 adjacent token LCP) through KV block creation, composite-state publication/capture, state identity, branch/junction construction, reclaim and lookup.
3. Distinguish among state never published at the boundary, capture cut/failure, invalidation, reclaim/eviction, incompatible identity/salt, and a lookup policy that cannot resume despite a present state. Cite exact source paths/functions and connect each inference to available counters or fixtures.
4. Compare the T1 branch-aware candidate’s real live result (two lost-state misses, same as baseline) to its fixture-level test. Explain why that policy did not change the observed result.
5. Recommend the smallest next experiment that can distinguish any remaining causes. It must be reproducible, exact-value preserving, memory bounded, and add no default hot-path overhead. State what a confirming and falsifying result would look like.
6. Keep conclusions within evidence: if current counters cannot prove a lifecycle stage, name the missing observation and do not label the cause as established.

## Acceptance criteria

- A source-linked state-lifecycle trace covers the exact two lost-state requests and the earlier successful 2,944-token reuse.
- The report clearly labels observed facts, source-supported deductions, and unresolved causes.
- The report explains why T1 branch-aware reclaim did not change the live cache result.
- A next diagnostic experiment has bounded scope and pass/fail interpretation; no code or service state changes occur.

## Open questions

None. The authorized target is the existing `local/inkling-2-mini` Studio path and its recorded Nov 29 settings-change sequence.
