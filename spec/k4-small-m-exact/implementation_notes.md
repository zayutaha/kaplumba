# Implementation notes

## Initial evidence

- Existing TTFT profile: `spec/4bpw-long-context-ttft/evidence/forced-prefill-profile.log` attributes 1,396.736 ms across the seven projection families; first-visible was 1,433.47 ms. Setup, token selection, detokenization, and callback/flush are approximately 1 ms combined. The dominant work is projection prefill.
- Existing interactive short-route measurements: T5g23 hot protocol measured 485.697 ms weighted projections at Q14; actual chat candidate turns were 810, 850, and 1,008 ms. This remains above 300 ms.
- Existing T5g34/T5g38 candidate chains remain ~416–428 ms at Q14 and ~483 ms at Q24. T5g39 KCHUNK128 lost 6.165% and 3.406% and was removed.
- `scripts/gpuq status` on 2026-10-22: no active GPU holder, ~0.9 GiB top-unused, ~4,341 MiB swap. Do not load the model under this state.
- No candidate code has been added for this spec yet.
