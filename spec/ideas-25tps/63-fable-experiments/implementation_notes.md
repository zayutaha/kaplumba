# Notes

## E1 — byte and critical-path ledger

- Added default-off `SPLASH_E1_LEDGER=1` instrumentation in `runtime/model/E1Ledger.hpp` and `ExpertStore.cpp`: per-layer load/read events, slot counts, speculative/demand bytes, ExpertStore host-step GPU wait boundaries, and pool resize events. Added GPU before/after timestamps to `HostStepTiming` for trace correlation; no numerical kernel behavior changes.
- Evidence/report: `spec/ideas-25tps/63-fable-experiments/evidence/e1/` and `e1-report.md`.
- Flag-off identity MD5 matches spec 58 (`47452f3071195907d4b76af5ab70ec7e`). Median process physical reads 46.337 GB; median TTFT 12.265 s; median explicitly attributed ExpertStore wait 692.7 ms. Measured compute intervals total ~10.936 s. Verdict: compute-bound in the observed prefill, but SSD-byte gate rejects 800 tok/s (>41 GB).
- `/usr/sbin/purge` was denied (`Operation not permitted`), so run 1 is not a verified cold-cache run. Run 2 immediately followed; physical reads were essentially unchanged. Exact page-cache byte attribution is unavailable.
- The request-window sums are close: 45.52 GB expert read requests, 43.05 GB derived slot payload, and 10.94 s GPU compute + 0.69 s expert load waits versus 12.27 s request-to-first-token. Ten host timing records per run were invalid; 500 load intervals have paired GPU boundaries. The broad `prefill_chunk_expert_wait` diagnostic includes all command host-step waits and is not expert-only.
- No E2/E3 work started. No commit or staging performed.
