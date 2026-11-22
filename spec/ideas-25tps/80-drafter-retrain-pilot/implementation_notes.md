# Implementation notes — spec 80
- 2026-11-22 created; user picked the smaller pilot. Disk 24 GB free.
- Smoke: 817 records (726 decode, 91 prefill), 20.2 MB → ~29 KB/decode token → 300k ≈ 8.7 GB. Free 17.8 GiB; abort <8 GB. Collector uses --expert-memory 9200M, like the 200k run (data collection, not a benchmark).
- Prompts are templated/synthetic (make_prompts80.py); held-out = 60 real prompts from the 200k spec.
- 2026-11-22: the user paused collection ("run it at night when I tell you"). Stopped after 9 train prompts (378 MB). The resume rerun of a partially dumped prompt may duplicate its records, so dedupe by request id before training. The user asked why 14 GB: the collector uses --expert-memory 9200M. Offered 4950M (the user did not choose yet).
- Resume command: `{ python3 spec/ideas-25tps/bench_common/gpujob.py w80train --timeout 36000 -- python3 -I $S/collect/collect80.py --set-name train; python3 spec/ideas-25tps/bench_common/gpujob.py w80held --timeout 10800 -- python3 -I $S/collect/collect80.py --set-name heldout; }`

## T3 (W2, opencode) — 2026-11-22
- trainer/ (MLX, `.venv-omlx/bin/python3 -I`), evidence/w2.md, validation*.json.
- α gate PASS: α_ref 0.71276 vs α_hat 0.71351 (|Δα| 0.00075). Sabotage fc.weight=0 → α_hat 0.6947, gate FAIL (as required).
- Coordinator caveat: mean|Δq| 0.22, 92% of rows |Δq|>0.01 — the forward does not reproduce per-row q (no prompt captures in the dump; BF16 checkpoint vs served quantized weights). Offline α deltas from this trainer are therefore only indicative; T5's α1≥0.78 gate must be re-checked live in T6. Fix candidate: dump prompt-position captures in the T4 collection.
