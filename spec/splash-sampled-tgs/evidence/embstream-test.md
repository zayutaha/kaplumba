# SPLASH_STREAM_TOKEN_EMBD test (cand-emb/splash-engine)
- Exactness (fixed2, sampler on): emb_off 96b1babdabe7 == emb_on 96b1babdabe7. MATCH.
- Speed (sequential-sampled + keep-lane), 1024 tok, tok/s | TTFT:
  off1 14.53 | 12.5 s; on1 10.60 | 10.3 s; off2 14.24 | 12.6 s; on2 14.66 | 12.4 s.
  Medians (n=2): off 14.39 tok/s, TTFT 12.55 s; on 12.63 tok/s, TTFT 11.35 s.
  on1 is an outlier (drafted 1246 vs 665, swap +61 MB); on2 matches off. Two pairs is too few to call a win or loss.
- Speed-run output hashes differ across all four runs (2635..., 1cdd..., 5b55..., 67b5...). Expected for sampled decoding; these are not an exactness check.
- Memory (memory_audit, device_current_allocated_bytes): off 15,001,485,312 (13.97 GiB); on 14,674,968,576 (13.67 GiB). Delta 326.5 MB (~311 MiB). Peak allocated: off 15,517,007,872, on 15,190,491,136.
- server.log: "Token embedding streams from its file (SPLASH_STREAM_TOKEN_EMBD): 322 MiB stay on the SSD; resident 35 MiB (row cache 8192 rows, staging 10 MiB); banked 287 MiB, not reinvested in expert slots."
- Errors: none. Only keyword matches were a zoxide shell warning and a transformers "model type" notice, present in off and on alike.
