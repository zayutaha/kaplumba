# tasks — spec/ideas-25tps/52

- [x] T0 (evidence/t0, notes "T0 in-situ profile"; no engine change) In-situ per-op profile of the 4.8k paste on 1d92fa3 build (per-dispatch rows/shape); ranked recoverable-ms table.
- [ ] T1 MoE expert kernels at prefill row counts toward ~90% of peak (identity-gated, microbench + in situ).
- [ ] T2 Dispatch-serialisation: gather / per-subset load+combine / hyper-connection chains / conversions fused or batched.
- [ ] T3 Attention, GDN scan, block indexer vs their floors; fix those with >= 0.1 s recoverable.
- [ ] T4 Layer-47 dead post-mixer compute for non-final prompt rows.
- [ ] T5 End-to-end ABAB >= 3: paste 4.8k/8k pp/s, identity PASS + sabotage, footprint <= base, decode tg/s unchanged.
