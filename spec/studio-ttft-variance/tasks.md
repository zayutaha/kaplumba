# Tasks

- [ ] T1 Read prior TTFT specs and the request-building code; list what Splash/gateway expose for timing and cache reuse.
- [ ] T2 Write a single-request streaming probe that records TTFT phases + usage for a given request JSON.
- [ ] T3 Run R1 scenarios (≥3 each), sequentially; table with median/spread and attribution (R2).
- [ ] T4 Find prefix-cache miss causes with file:line citations (R3); confirm each with a paired measurement.
- [ ] T5 Write ranked causes + proposed fixes (R4) in implementation_notes.md.
- [ ] T6 R5: LAN vs loopback TTFT, streaming/buffering causes with file:line; ranked fixes.
- [ ] T7 R6: image upload stage timings and failure modes; ranked fixes.
- [ ] T8 R7: long-prompt prefill curve, image first-turn vs follow-up reuse, vision-encoder timing; ranked fixes with expected ms saved.
