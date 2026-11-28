# Follow-up audit for option-toggle prefix reuse

## Goal

Determine why the bounded branch-aware retention policy did not change the live Studio cache results, using the exact Splash candidate and saved lifecycle traces. Identify whether its trigger is reachable in the observed request sequence and whether another memory-neutral policy can be tested safely. This task is diagnostic only and must not change the running service.

## Non-goals / restrictions

- Do not change prompt/template semantics, model, weights, KV values, sampling, or Studio settings.
- Do not add cache entries, bytes, pins that can block reclamation, persistent disk storage, or decode-hot-path work.
- Do not build, run tests, contact Studio, start a server, or load a model in T1.
- Do not infer a cause from aggregate counters when the lifecycle trace does not establish it.
- Do not deploy the rejected T5 candidate or make a user-visible speed claim.

## Requirements

1. Compare the T5 branch-aware reclaim implementation with the exact state event traces from the baseline and T6 candidate replay.
2. Trace each branch condition to source lines; establish whether observed state ancestry, lease status, salt/root identity, and reclaim victim satisfy the policy trigger.
3. Explain why T5's real-cache fixture passed while the T6 live cache gate did not, distinguishing observed facts from hypotheses.
4. Recommend either one bounded, memory-neutral next test or a clear no-go under current evidence. Any new policy must preserve reclaim progress and exact token/salt identity.
5. Do not implement a policy in this task. Put all evidence and uncertainties in the report; coordinator reviews before opening a separate implementation spec.

## Acceptance criteria

- The report cites exact source lines, T5 fixture evidence, T6 results, and both lifecycle traces.
- It identifies which runtime condition did or did not occur, or explicitly says the trace lacks enough detail.
- No model, build, test, service, or code changes occur.
- The coordinator records the result and leaves the original live service unchanged.

## Open questions

None. If the available trace cannot distinguish the policy trigger, the report must say so and identify the minimal additional event needed.
