# Tasks

- [x] T1 Read prior TTFT specs and the request-building code; list what Splash/gateway expose for timing and cache reuse.
- [x] T2 Write a single-request streaming probe that records TTFT phases + usage for a given request JSON.
- [x] T3 Run R1 scenarios (≥3 each), sequentially; table with median/spread and attribution (R2).
- [x] T4 Find prefix-cache miss causes with file:line citations (R3); confirm each with a paired measurement.
- [x] T5 Write ranked causes + proposed fixes (R4) in implementation_notes.md.
- [x] T6 R5: LAN vs loopback TTFT, streaming/buffering causes with file:line; ranked fixes.
- [x] T7 R6: image upload stage timings and failure modes; ranked fixes.
- [x] T8 R7: long-prompt prefill curve, image first-turn vs follow-up reuse, vision-encoder timing; ranked fixes with expected ms saved.
