# Implementation notes

## 2026-11-29

- Baseline for the served model is 588–617 tok/s at 8K and 587–589 tok/s at 16K from `spec/inkling-performance-100tps/evidence/cold-prefill-baseline.jsonl`.
- Profile collection will use `KAPLUMBA_GPU_PROFILE=1`, documented in repository `AGENTS.md`; profile timings are diagnostic only.
- The original backend is currently ready at port 9321 with build ID `src-0fd8c23ce45286249feff235b54ac706213a2529db67daf572a21f3290240cf0`, and the Studio gateway is at port 18821.
