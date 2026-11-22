# Tasks — spec 80
- [x] T1 prompt pool (W1) — 52b09c9b
- [x] T2 collector + smoke — smoke 3 prompts 726 decode tok, 14.7 tok/s, verify_dump ALL PASS
- [x] T3 trainer + q-reproduction validation + sabotage (W2). Gate PASS on α: |Δα|=0.00075 (full 3154 cycles); sabotage fc=0 fails (|Δα|=0.018). CAVEAT: per-row mean|Δq|=0.22 (dump lacks prompt captures; BF16 vs served quant) — α agreement is aggregate, per-row q is NOT reproduced; trainer gains must be confirmed live (T6).
- [ ] T4 collection — PAUSED by the user (run at night, only when the user says). 9 prompts done, 378 MB; resumable 300k + held-out (coordinator, gpujob)
- [ ] T5 pilot training + gate α1≥0.78 held-out
- [ ] T6 (if pass) live A/B
