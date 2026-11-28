# T7 lifecycle replay findings

- Four saved Studio requests were sent serially through port 18821 with seed 42. All returned HTTP 200 and visible answer `READY`.
- Request 1 tried to capture boundary 2,912, but its optional state-buffer reservation was short; publication result was `unavailable`. It later published a state at 2,944.
- Request 2 reused 2,944 tokens, processed only 44 prompt tokens, and published a later state at 2,976.
- Request 3 changed the prompt template and reread 3,005 tokens. It published shared-head state block 187 at boundary 2,912. The later in-service state-unit claim had `keep_resume=0`, `states_are_units=1`, and `shared_head=187`; the reclaim trace then erased block 187 (`reason=0`) to free a state buffer for a later checkpoint.
- Request 4 shared the 2,912-token prefix but had no resident state to restore. It processed the full 3,022-token prompt, with `cached_tokens=0` and `lost_state=true`.
- Request metrics (prompt tokens, cached tokens, lost state, decode tok/s): `2948, 0, false, 71.63`; `2988, 2944, false, 59.96`; `3005, 0, true, 56.97`; `3022, 0, true, 54.42`. This was a diagnostic replay, not speed acceptance.
- Diagnostic process footprint rounded from 12 GB before the sequence to 13 GB afterward; reported peak rounded to 13 GB. This is too coarse to establish the no-growth memory gate.
- The packaged backend (`src-0fd8c23…`) was restored. `/status` reported ready with the original build ID, and Studio port 18821 returned HTTP 200.

The failed reuse is caused by the in-service state-unit walk treating `keepResumePoint=false` as permission to reclaim the otherwise eligible shared head. T8 must protect that existing head without reserving another state buffer; a later optional checkpoint may be skipped.
