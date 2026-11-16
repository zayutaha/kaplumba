# tasks — spec/ideas-25tps/52

- [x] T0 (evidence/t0, notes "T0 in-situ profile"; no engine change) In-situ per-op profile of the 4.8k paste on 1d92fa3 build (per-dispatch rows/shape); ranked recoverable-ms table.
- [ ] T2a Carried read-ahead in long expert-major commands (SPLASH_PREFILL_CARRY_AHEAD=1; ExpertStore.cpp). Test: expert-store --subset-loads with the env (sabotage: carried group staged from a wrong offset -> 5 FAILs), in-situ paste5k read counters, top-k identity + sabotage.
- [ ] T2b Lent staging growth (SPLASH_PREFILL_STAGING_PLACES=n; ExpertStore lendSlots/restoreLentSlots, Runtime sizePrefill) + 8-thread lend/restore copy. Test: paste5k ABAB, footprint <= base, identity.
- [ ] T1 MoE expert kernels at prefill row counts toward ~90% of peak (identity-gated, microbench + in situ).
- [~] T2 (carry read-ahead + lent staging done: engine 7671542, ident-t2 PASS, T5a/T5b; dispatch fusions not started) Dispatch-serialisation: gather / per-subset load+combine / hyper-connection chains / conversions fused or batched.
- [ ] T3 Attention, GDN scan, block indexer vs their floors; fix those with >= 0.1 s recoverable.
- [x] T4 (SPLASH_PREFILL_LIVE_LAST, engine 7671542, ident-t2 PASS + sabotage) Layer-47 dead post-mixer compute for non-final prompt rows.
- [~] T5 (T5a/T5b/T5c ABAB x2-3 done; staging 320 chosen) End-to-end ABAB >= 3: paste 4.8k/8k pp/s, identity PASS + sabotage, footprint <= base, decode tg/s unchanged.
- [ ] T2b Fuse the subset gather (moe_gather_rows_list, 0.47 s) into the m32 expert kernels' A-tile loads (rows by index), identity-gated.
- [ ] T7 (coordinator) Lend without the 7 GB plane copy (pools resized 0.49 s per long paste): lend whole slots in place / remap.
