# Tasks: Inkling 13k active-decode footprint check

- [ ] T1: Run five interleaved original/fixed comparisons at verified 13k active context; capture memory, TTFT, prompt/decode speed, and deterministic token parity. Record raw evidence and exact commands.
- [ ] T2: Attribute active and reclaimable KV bytes to concrete allocator/page states and source lifecycle; reconcile them with fixed model/runtime allocations, released scratch, OS process footprint, and service overhead. Document whether retained pages are necessary during decode and any unknown remainder.
- [ ] T3: Restore the fixed binary, restart the backend, verify readiness, and commit final results and handover notes.
