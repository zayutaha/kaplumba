# Tasks: Inkling 13k active-decode footprint check

- [ ] T1: Run five interleaved original/fixed comparisons at verified 13k active context; capture memory, TTFT, prompt/decode speed, and deterministic token parity. Record raw evidence and exact commands.
- [ ] T2: Attribute the fixed build's active footprint to KV, fixed model/runtime allocations, releasable scratch, and service processes using live status accounts plus OS process-footprint evidence; document any unknown remainder.
- [ ] T3: Restore the fixed binary, restart the backend, verify readiness, and commit final results and handover notes.
