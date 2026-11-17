# P2 R9b task checklist

- [ ] T1 Read P0 artifacts and current T11 source; record exact chunk vector, per-expert route counts, tile padding, T9 estimate recalculation, and route/scratch live-range table with page-rounded bytes. Files: `spec/ideas-25tps/58-prefill-800-exact/evidence/p2-r9b/route-ledger.md`. No build or GPU run.
- [ ] T2 Find the existing T10b per-route A/B probe and required pipelines; add/use a precompile step for only those variants. Compare candidate group tiling with chunked baseline using exact P0 chunk vector. Sabotage the actual gather/source selector. Files: existing probe and `evidence/p2-r9b/per-route/`. Validation: bitwise per-route outputs and sabotage mismatch; no model process.
- [ ] T3 If T1/T2 and scratch gate pass, implement the smallest group-level route/tile/gather change. Files: MoE-owned source paths only. Run all unit/kernel cases, per-route bitwise proof and sabotage. Update these tasks and commit before proceeding.
- [ ] T4 Interleaved ≥5-pair GPU kernel timing against current chunked implementation. Require median ≥3% faster and at least 4/5 faster; otherwise revert/keep opt-in off and stop. Record negative results.
- [ ] T5 After T4 and coordinator lease, run end-to-end identity/sabotage, paired model speed, paste8k/follow-up, and high-resolution `phys_footprint`. Accept only if every global gate passes.
