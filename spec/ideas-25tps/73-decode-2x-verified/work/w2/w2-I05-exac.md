verdict: SURVIVES

killing fact (if KILL): none — no code line forces a token/distribution change. The combine is a serial, fixed-order fp32 chain: moe_combine loops slot = 0..routes_per_row in ascending order (`runtime/metal/kernels/shared/moe.metal:466-474`), and route_rows are ordered descending-score/ascending-id ("the order the shape's routing and tie-break contract requires", moe.metal:13-14). Expert arrival/compute order is irrelevant to accumulation.

recomputed gain (physics angle): N/A — exact angle; gain arithmetic is the physics killer's job. An exactness-preserving scheduling change does not alter the claimed 20.3 / 23.1 tok/s (DERIVED, unverified here).

what would prove it offline (if SURVIVES/UNSURE):
1. Fix seeds; run greedy (T=0) + sampled decode with a per-arrival / second-queue build vs control on the same prompt; assert token-for-token equality and identical proposalProbabilities + accepted-token stream (hash both).
2. Sabotage: make per-arrival down accumulate via order-dependent atomic-add into a shared buffer; confirm the hash test FAILS (proves the test detects a 1-ulp drift) — per AGENTS.md test-coverage rule.
3. Race gate: run with Metal validation; remove one GPU-event wait and confirm a detected hazard / non-determinism.
4. Repeat ≥3 ABAB (fp32 logits near an argmax boundary) to rule out a rare tie flip.

notes:
- Matvec is batch-invariant: each (row,column) is a private compile-time-ordered register chain (moe_nm.h:12-18); each expert writes its own route-indexed slot — no atomics — so per-arrival compute is bit-identical to the current pass.
- moe_combine (moe.metal:451-476) is one serial, rank-ordered fp32 sum over slots; routing weights are fp32 by design (bf16 would round 19-20% of combine outputs, moe.metal:15-21). I05 must not touch router/format.
- Sampler, q, accept rule and verify row choice are untouched; residual resampling is fixed (sampling.metal:1649-1672). Cross-layer l+1 reads are prefetch-only (provisional lookahead, ExpertStore.cpp:4101-4116); exact pass re-reads its own union.
- The mechanism is largely already shipped: SPLASH_EXPERT_EXECUTION=overlap runs graph.hostDeferred + addRoutedResident (ExpertStore.cpp:4093-4117), exactness-proven (overlap 11.330 vs full 11.331 tok/s, IDEAS.md:92) — a history concern, not an exactness kill.
- KV/GDN state commits and stop-token / penalty state are untouched by read scheduling; no exactness surface there.
- Exactness HOLDS only if second-queue buffers are disjoint / event-serialized and the canonical combine stays rank-order; a buffer race would be a correctness bug, not inherent non-exactness.
