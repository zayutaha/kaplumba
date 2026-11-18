# Spec 59 tasks

- [ ] T0 Switch splash-chat to the spec 58 build. Back up `~/.kaplumba/bin/stack/` to
  `~/.kaplumba/bin/stack.bak-20261115/`, copy `wt-58-int/build-t6/{splash,*.metallib,*.config}` in. Test: one short
  chat turn through gpujob (via the T1 harness with the stack binary), output tokens match the build-t6 reference.
- [x] T1 (baseline: warm40 2.9-3.1 s, warm200 5.0-5.4 s, pause200 5.0 s) Harness `bench/ttft.py` (R1). Test: runs warm 40/100/200 and one pause rep on the reference build; prints a
  baseline table; sanity: TTFT of turn 1 matches the server log within 50 ms.
- [x] T2 (wt-59-fb 9e41d96; prefill = 99.9% of TTFT, SSD expert reads 1.7-3.0 s inside it) `SPLASH_TTFT_TRACE=1` phase breakdown (R2). Test: phases sum to TTFT within 5%; flag off = byte-identical
  output and no log lines. Deliver a breakdown table for warm 40/200 and pause 200. STOP and report.
- [ ] T3+ Fixes, one per task, added by the coordinator after T2.
- [ ] Tfinal Identity x3 + sabotage, ABAB x5, acceptance table; switch splash-chat to the accepted build.
- [x] T3a (Amendment 1) Feasibility. DONE 2026-11-17 (evidence/t3a/t3a_table.md): type-ahead made follow-ups SLOWER (TTFT 40w 3544 -> 4493 ms, 200w 5796 -> 6443 ms); max_tokens=0 rejected, max_tokens=1 emits and corrupts the kept lane (cached 415 -> 288); identity FAILS base vs type-ahead x3; sabotage gave the same 288 as type-ahead, so it did not isolate a fallback. Original spec text: with NO engine change: in the harness, after turn 1, send a prefill-only request
  (max_tokens 0 or 1, not shown) whose prompt is the final rendered template cut before the last word + suffix, then
  the real follow-up; measure real TTFT and check greedy identity vs no type-ahead (x3, + sabotage: corrupt the
  partial so the prefix mismatches and show identity still holds / TTFT rises). Report how much of the prefix the kept
  lane actually reused (cached_tokens) and the rewind granularity (page = 32 tokens?). STOP and report.
- [ ] T3b Engine/server support for prefill-only partial requests (only if T3a shows gaps).
- [ ] T3c splash-chat sends partials while typing (raw-mode line editor), behind a flag.
- [ ] T3d Harness typing simulation + gate.
- [x] T3b0 DONE (evidence/t3b0/t3b0_table.md; split-invariance: only d=32 matches S0 x3; d=64/96/128/37/382 change the answer; sabotage crashed the engine (503), not a clean identity fail; root cause only code-level candidates, no logits/token ids captured). Flag-off md5 == reference 082f22fa. Original text: Engine+server PREFILL-ONLY request behind SPLASH_TYPEAHEAD=1 (default off): prefills a
  prompt prefix into the kept lane, emits and commits NO token, is not added to history, and keeps lane state at its
  end (no rewind to a 32-token page). Then SPLIT-INVARIANCE experiment: follow-up answer with type-ahead (partial
  prefill ending at offsets k*64 and k*32 tokens from where the follow-up prefill starts, and at an arbitrary offset)
  vs no type-ahead; greedy tokens + first-token logits bitwise compare, x3, sabotage. Find which split points (if any)
  give identical output and why (GDN chunk grid, attention query tiles, MoE tiles, page snapshots). STOP and report.
- [x] T4a DONE (evidence/t4a/t4a_table.md). d=382: first diff layer 0 gdn_input_projection (K/V slices; 5-row call uses a different prefill GEMM path, LinearGguf.cpp:344-357, threshold 32 rows). d=64: first diff layer 4 gdn_gate_output (projections match); mechanism NOT yet identified (the 16-row GDN staging does not change per-token arithmetic; candidates: recurrent/conv state handoff at the call boundary, gate kernel). Flag-off md5 == reference. Original text: Isolate split-dependent ops: dump per-layer outputs (hidden state after each layer, first-token
  logits) for S0 (no split) vs d=64 and d=382 splits; find the first layer/op that differs; confirm against the code
  candidates (GDN 16-row blocks from local offset 0, gdn.metal:6,112-120; attention tile counts per call,
  PagedAttention.cpp:574-596; MoE tile choice per call, MoE.hpp:389-396; anything else). STOP and report with a fix plan.
- [ ] T4b Fix each split-dependent op so results depend only on absolute token positions, not call boundaries.
- [ ] T4c Gate: S0 vs all splits bitwise equal (x3, sabotage), cold full prompt vs cached follow-up equal, ABAB prefill/decode not slower.
- [x] T4a2 DONE (evidence/t4a2/t4a2_table.md). Layers 0-2 GDN match for all rows. Layer-4 GDN input (norm/projections) differs for rows 415-478 (the partial call), so the first divergence is UPSTREAM of layer 4 GDN: layer 3 (attention, not captured per row) or its MoE. Layer-4 recurrent+conv state differ at the boundary (478/479) as a consequence. Not yet a kernel-level cause; next: capture layer-3 attention and MoE outputs for all rows (suspect per-call attention split/tile counts, PagedAttention.cpp:244-260). Original text:: dump GDN recurrent + conv state at the call boundary (row 479) and the gate-kernel inputs
  for layers 0-4 (all rows of the follow-up, not only the last), S0 vs d=64; find the first differing tensor. STOP.
- [~] T4b1 FAILED GATE 1 (evidence/t4b1/t4b1_table.md): flagged bootstrap fixed (scratch sized from the flagged plan), but the 5-row layer-0 q/k/v/z slices still differ from S0 (beta/alpha equal). Gates 2-4 not run. Source change left UNCOMMITTED in wt-59-fb (RuntimeArenas.cpp, Linear.cpp, LinearGguf.cpp). Original text: (d=382 cause, LinearGguf.cpp:344-357): make the tile / K-reduction order independent of the call's
  row count for prefill (small calls use the same reduction order as large ones). Gate: S0 vs d=382 layer-0 projection
  bytes equal, then answer md5 for d=382; prefill timing for 5-row and 4.7k-row calls reported.
- [x] T3c (agy; installed with flag OFF 2026-11-17, backup ~/.kaplumba/bin/splash-chat.bak-20261117; 11/11 tests + sabotage pass, evidence/t3c) splash-chat type-ahead client behind SPLASH_CHAT_TYPEAHEAD=1 (default off): raw-mode line input that, while
  the user types, sends the server's prefill-only request (server flag SPLASH_TYPEAHEAD=1, T3b0 bfed887) with the
  history + typed text cut before the last word, at word boundaries / typing pauses; never blocks typing; cancels on
  edits; Enter sends the normal request. Tested with a fake local HTTP server (no model). Delivered as a copy, not
  installed.
- [~] T4d PARTIAL (2026-11-17, evidence/t4d/t4d_table.md): matrix built for GgufPrefill (12 formats), float GEMM, RMS norm only; sabotage gate FAILED (mutation-off not zero: quantized GEMMs already differ at splits 5/32); GDN, attention, MoE, hyper-connection, embeddings NOT covered; M=4699 chunked at Linear 2048-row budget. Original text: Op-level split-invariance matrix (replaces model dumps as the main tool): one standalone Metal test binary
  (dev/benchmarks or dev/tests in wt-59-fb) that, for EVERY prefill op in the production path (GgufPrefill GEMM all
  formats used, float GEMM, norms, hyper-connection combine/mix, GDN prep/conv/scan/gate, attention incl. sparse
  indexer score/select and PagedAttention split, MoE route/gather/expert tiles/combine, embeddings), runs real layer
  shapes on random inputs as ONE call of M rows (M in {4699, 387, 64, 5}) vs the SAME rows split into calls at offsets
  {5, 32, 64, 323} with the correct carried state, and reports per-row byte mismatches per op. Uses production
  dispatch code (no hand copies of kernels). Sabotage: a deliberately row-count-dependent tweak in one op must show up.
  Output: a table op x split -> mismatches. STOP and report.
- [~] T4e PARTIAL (evidence/t4e/t4e_table.md): GDN output+carried state and hyper combine/mix are invariant at splits 5/32/64/323 (M=4699/387/64); sabotage fixed (float GEMM mutation on -> mismatches, off -> zero). NOT run: PagedAttention, sparse indexer, MoE, embeddings. Original text: Extend the T4d matrix (fa9f3b5) to the uncovered ops: GDN prep/conv/scan/gate with carried state, PagedAttention
  + sparse indexer score/select, MoE route/gather/expert tiles/combine, hyper-connection combine/mix, embeddings —
  production dispatch, real shapes, splits {5,32,64,323}. Fix the sabotage: mutate an op that is otherwise invariant
  (e.g. float GEMM or RMS norm) to depend on row count, show it appears, revert. Finding so far: GGUF GEMM differs only
  when a piece has ≤32 rows (splits 5, 32), never at 64/323 — the staged small-row path (LinearGguf.cpp:344-357).
  The d=64 model difference (T4a2, after layer 3) is therefore NOT the GEMM; look for it in attention/MoE. STOP and report.
- [~] T4f PARTIAL (evidence/t4f/t4f_table.md, 2026-11-17): PagedAttention differs at every split (M=4699 all 4699 rows at splits 5/32/64/323; M=64 split 5 all rows); sparse indexer score differs at splits 5 and 323 (not 32/64); indexer select, MoE (route, gather, expert intermediate/output, combine) and embeddings invariant. Attention used all-causal masks, MoE fixture weights, synthetic embedding table; layer-3 two-call-vs-one model run NOT done. Original text: Cover the three ops T4e did not run, at splits {5,32,64,323}, M in {4699,387,64,5} (skip offset >= M):
  (a) PagedAttention incl. sparse indexer score/select, with the KV cache holding the earlier rows exactly as a follow-up
  sees it; (b) MoE route select, gather, expert tiles, combine, using the production staged tile setting
  SPLASH_MOE_TILE=staged; (c) embeddings. Production dispatch; if standalone driving is hard, drive through the real
  layer code (e.g. QwenTarget layer 3 only, two calls vs one) rather than skipping. Same sabotage rule (float GEMM
  mutation must show up and revert to zero). Files: dev/tests/engine/prefill_split_invariance_test.mm, evidence/t4f/.
  Goal: find the op whose split changes the d=64 model result (T4a2: divergence after layer 3). STOP and report.
- [x] T4g DONE (evidence/t4g/t4g_table.md, 2026-11-17): attention test deterministic (0 mismatches on repeat); row-0 change is from PagedAttention split-K plan (PagedAttention.cpp:236-243 prefillSplits(tiles), 249-255). Original 415-prefix d=64 run: first differing op = layer-3 attention output row 0 col 0. Long prefix (2364, QSA active): first differing op = sparse indexer score (BlockIndexer.cpp:117-127). Flag-off md5 of the dump-hook change NOT verified. Original text: Confirm the attention finding from T4f (fe6a33f4), then pin the d=64 cause. (1) Check the T4f attention test
  itself: run the same unsplit call twice and expect 0 mismatches (determinism). Explain why EVERY row differs, including
  row 0 of the first piece. With causal masking row 0 should not depend on later rows, so the cause is either the
  dispatch plan depending on total M (PagedAttention.cpp:236 tile/split plan) or a test bug (KV prefix/positions).
  Fix the test if it is wrong. (2) Run layer 3 through the real model code with production masks (indexer-selected),
  two calls (split 64) vs one, and dump the per-op outputs to find the first op that differs. Name the op, the path:line
  and the plan choice that depends on M. No fix yet; STOP and report.
- Causes found (T4d-T4g, 098d5c18): (1) GGUF GEMM staged small-row tile, ≤32 rows (LinearGguf.cpp:344-357);
  (2) PagedAttention KV split count is set from the call's row count (PagedAttention.cpp:236-255), so the merge order
  changes with the call; (3) sparse indexer score grid depends on the row count (BlockIndexer.cpp:117-127), only for
  prefixes over 2048 tokens. Note: the T4b1 GEMM fix (stash) was gated on a model run that also contained cause (2), so its
  "fail" may be the attention difference; re-check it with the op matrix.
- [~] T4h STOPPED at workspace gate (evidence/t4h/t4h_table.md, 2026-11-18): no code change. Fixed 32-way absolute split = 8192 slots for 2048 rows vs planner bound 256; workspace 50,724,864 -> 1,623,195,648 bytes (+1.46 GiB, formula-derived, verified: 49152 rows x 1032 B/row today; 1,572,864 rows x 1032 B fixed). Gates 1-5 not run. Needs a decision: a no-workspace design (one split per row, serial over absolute KV blocks) or a different memory budget. Original text: Attention fix (cause 2): make the KV split/merge order depend only on absolute KV positions (e.g. fixed-size
  KV blocks aligned to absolute position, merged in a fixed order), never on the call's row count, while keeping
  parallelism for small calls. Flag SPLASH_SPLIT_INVARIANT=1 (default off). Gates: T4f attention op matrix 0 mismatches
  at all splits (plus sabotage); layer-3 d=64 model dump no longer differs at attention; flag-off md5s unchanged
  (6 prompts, incl. a dump-hooks-off check); paste5k TTFT and decode tok/s not slower (ABAB x3); new reference md5s
  recorded (one-time reference shift approved). STOP.
- [ ] T4i GEMM fix (cause 1): re-test the stashed T4b1 change with the T4d op matrix; if it doesn't pass, make the staged
  path's K accumulation order equal to the regular tile's. Same gates. STOP.
- [ ] T4j Indexer score fix (cause 3), only if long follow-ups (>2048-token prefix) are in scope. STOP.
- [~] T4h2 FAILED GATE 1 (evidence/t4h2/t4h2_table.md, 2026-11-18): splits=1 under the flag does NOT make rows invariant: M=4699 4699/4699 rows mismatch at splits 5/32/64/323, M=387 387/387, M=64 64/64 at 5/32; row 0 still differs from the 2048-row reference. Tile count or another per-call input still matters. Gates 2-5 not run. Product change (runtime/ops/PagedAttention.cpp prefillSplits flag) left UNCOMMITTED in wt-59-fb. Original text: Attention no-extra-workspace design (replaces T4h's fixed 32-way split; user approved 2026-11-18, memory must not
  increase): under SPLASH_SPLIT_INVARIANT=1 (default off), prefillSplits = 1 for every call. Large (2048-row) calls already use
  1 split, so they are unchanged and use no more scratch. Check the op matrix (T4f attention section) shows every row
  invariant across calls; if the tile count still changes a row's KV order, make the tile grouping not change the per-row
  reduction order. Confirm whether decode uses this path (must stay unchanged). Gates: T4h gates 1-6 with the flag on;
  timing of small pieces (5/32/64 rows at KV 400-800) flag on vs off; warm40 follow-up TTFT flag on vs off; memory not higher.
  Files: runtime/ops/PagedAttention.cpp (prefillSplits / prefillPlan), dev/tests/engine/prefill_split_invariance_test.mm,
  evidence/t4h2/. STOP and report.
- [~] T4h3 STOPPED, no fix (evidence/t4h3/first_differing_stage.md, 2026-11-18): first differing stage is the gathered V at sparse step 0, token 3, dim 0 (-0.033203125 vs -0.103515625), sparse_attention_tile.h:353-357. Token 3 is in the committed 64-token prefix, whose host source and store are identical in both calls, so the V bytes change between the prefix store and the attention read. Leading suspect (NOT confirmed): the current-rows store (addPrefillStore, PagedAttention.cpp:459-475, chunk stride 32 vs 2048) overwrites prefix V. Gate 1 failed (4699/387/64 rows mismatch). Gates 2-6 not run. Uncommitted in wt-59-fb: splits=1 change plus T4H3 diagnostic kernel edits. Original text: Find what still makes attention differ per call with splits=1 (T4h2, 8a82f422: every row, first at row 0
  col 8). Bisect inside the kernel (paged_attention_tile.h ~298-302, 414-450) with per-stage dumps for row 0 in a
  5-row call vs a 2048-row call: Q*K scores, the per-page running max/scale, the P*V accumulation, the final normalise.
  Suspects: the KV loop bound or page list taken from the tile's or call's last row (row 0 then scans extra masked pages,
  and a finite mask value or rescale changes it); the sparse/dense block list built per call; padding rows in a partial
  tile; the per-call scale/offset constants. Report the first differing stage with path:line and the per-call input.
  Then implement the smallest fix that makes row reductions call-independent under SPLASH_SPLIT_INVARIANT=1 and pass
  gate 1. Run gates 2-6 only if gate 1 passes. STOP.
- [~] T4h4 DONE, decision (none of a/b/c) (evidence/t4h4/t4h4_table.md, 2026-11-18): fixture clean; prefix token 3 V bytes unchanged at all three points (head0 0xbd08, head1 0x3c90); T4h3 gather difference was a diagnostic race (missing barrier, sparse_attention_tile.h:355-356). Real matrix still fails 4699/4699. Flag-off: turn1 8e507bd1... matches the T2 REF; other 4 prompts recorded without a reference comparison. Original text: Check the store path (T4h3, 97815f88): prefix token 3's V reads differently in a 5-row call vs a 2048-row
  call. Dump V bytes for the prefix tokens right after the prefix is written, after the current-rows store
  (addPrefillStore, PagedAttention.cpp:459-475, chunk stride 32 vs 2048), and at the attention gather. Decide which:
  (a) a test-harness bug (the fixture writes the prefix differently per arm): fix the test and re-run gate 1;
  (b) a real overwrite of committed KV by the store: show it also happens with the flag off, in production, and STOP
  immediately (that would be a correctness bug in today's engine, so report before any fix);
  (c) a gather/page-mapping difference. Report with path:line. Commit the diagnostics only behind a flag, with the
  flag-off md5 checked. STOP.
- [~] T4h5 DONE, gate 1 FAILED, no fix (evidence/t4h5/t4h5_table.md, 2026-11-18): kernel variant, N=16, Blocks=4, RowsPerTile=8, split count and tile-0 step partition (18 entries, [0,18)) are identical for 5 and 2048 rows. First differing fields are the input rows and plan.tiles (1 vs 256, workspace/grid only). Global list stride differs (18 vs 528) but tile-0 list count and block IDs match: NOT yet shown to matter. Candidate to test next: whether the kernel indexes tile 0 with listStride. Gates 2-6 not run. Original text: Compare the dispatch for the 5-row and 2048-row calls before any more stage dumps (T4h4, d0759650): log the
  complete plan and kernel variant each call actually runs: pipeline name/function constants, the RowsPerTile,
  Tokens-per-step (N) and Blocks template values, Located vs not, list vs no list, splits, the per_split/begin/end
  step partition, first_position/active_rows per tile, dense paged_attention_tile vs sparse_attention_tile. Coordinator's
  reading of sparse_attention_tile.h:245-300: row 0's online-softmax result is fixed by the step partition (N tokens
  per step, starting at `begin`), so if N, Blocks or the variant changes with the call's row count, the max/rescale
  sequence changes and so does the rounding. Find the first plan field that differs, make it call-independent under
  SPLASH_SPLIT_INVARIANT=1, and run gate 1. Run gates 2-6 only if gate 1 passes. STOP.
- [~] T4h6 DONE, gate 1 still FAILED, no fix (evidence/t4h6/t4h6_table.md, 2026-11-18): row-0 diffs are large, NOT rounding (5 rows: max abs 3.1e-3, max rel 2.0, max ULP 30,084; 5,928/6,144 differ). Q bytes identical in all arms and test packing matches production (attention_qkv_prepare.h:42-46). List stride forced equal: output byte-identical, so not the cause. Kernel: gather->softmax->barrier(372)->PV ordering looks correct (sparse_attention_tile.h:353-397); tile-shared rescale flag (:382) is a candidate not yet tested. Original text: Find the input/layout mismatch behind the attention matrix failure (T4h5, e8ec8fb1). Gate 1 fails with 6,136 of
  6,144 columns differing for row 0, so the difference is probably not last-bit rounding. (0) Size of the row-0 differences:
  max abs, max relative, ULP distance, for 5-row vs 2048-row. (1) Dump the Q bytes the kernel reads for row 0 in each arm;
  check whether the query layout is head-major with an M-dependent stride, and whether the test packs it the same way
  production does. (2) List-stride test: force both arms to the same global list stride, and/or test a [block][tile]
  (column-major) list layout where the stride matters even for tile 0. Fix only if a layout or stride difference is proven
  and it is correctness-relevant; then gate 1 (0 mismatches at all splits, sabotage). Gates 2-6 only if gate 1 passes. STOP.
- [~] T4h7 STOP (correctness question, evidence/t4h7/t4h7_table.md, 2026-11-18): BOTH production-shaped arms (exact 5-row call and unsplit 2048-row chunks) differ from the fp32 CPU reference by max abs ~0.013, max rel ~10, ~34k elements >1e-2 rel (5-row exact: 19,608). Reference self-check with BF16 probabilities: max abs 4.2e-5, max rel 0.032, 1,475 elements. Synthetic fixture only; test has no sinks, scale 0.0625. Rescale flag ordering is correct (clear 312 -> barrier 313; set 205 -> barrier 372; read 382; barrier 391). Not fixed. Original text: Decide which arm is CORRECT before chasing the difference further (T4h6, 0f34cff9: row-0 diffs up to 2x
  relative and 30k ULP, so the arms compute different things, not different rounding). Add an fp32 CPU reference
  attention (same Q, K, V, prefix, causal mask, block list and scale) for rows 0-7 and a few later rows. Report each arm's
  max relative error against it: 5-row, 323-row, 2048-row and unsplit-repeat. If a production-shaped arm (the 2048-row
  call or the 5-row call as the engine issues it) is wrong against the reference, STOP and report immediately: that is a
  correctness bug in today's engine. Otherwise the wrong arm is a test artefact; fix the test and re-run gate 1. Also
  check how the rescale flag (sparse_attention_tile.h:382) is cleared between steps: is the reset ordered by a barrier
  against every thread's read? Report what you find. STOP.
- [~] T4h8 STOP per rule, but reference UNVALIDATED (evidence/t4h8/t4h8_table.md, 2026-11-18): real layer-3 (prefix 415, S2 split, 387 rows) engine vs corrected fp32 reference: per-head normalised error max 6.64 (row 483, head 16), median 3.05; BF16 reference noise max 0.0043. Normalised error >1 means the engine output is unrelated to the reference, which conflicts with coherent model answers: suspect the reference (indexing, INT8 dequant, token-to-page map) until checked against a known-good path. Reference was edited mid-run (local-current-row indexing fix); synthetic final matrix not rerun. Original text: Settle whether today's attention is wrong (T4h7, bd02f80b: both arms are ~0.013 abs from an fp32 reference,
  ~300x the reference's own bf16 rounding; relative error is not meaningful on near-zero outputs, so report the error
  divided by each row's output norm instead). (1) Make the reference match the kernel's real semantics: KV cache element
  type and its key/value scales (INT8?), attention sinks, the output gate, block-granular visibility,
  splash_attention_scale<HeadDim>, and P rounded to bf16 before P*V. Re-run, and list which semantic changed the error.
  (2) Decisive production check: from the real-model layer-3 dumps (T4g method, real prompt), take the real Q/K/V and
  compare the engine's attention output to the corrected reference. If the real engine is off by more than the
  reference's bf16 noise on real data, STOP and report it as a correctness bug, with numbers. If it agrees, the
  synthetic fixture was mis-specified: fix it and re-run gate 1. STOP.
- [~] T4h9 DONE, NOT settled (evidence/t4h9/t4h9_table.md, 2026-11-18): hand case (24Q/2KV dim 256, 4 tokens, nearest supported geometry): engine 6.3125 / 1.72656 vs hand 6.30519 / 1.72273 (max abs err 0.0073 / 0.0038, BF16-scale): reference agrees with hand. Row 483 decode vs reference: max 1.487 / median 1.000 normalised; prefill vs reference 1.441 / 1.286; decode vs prefill 2.893 / 1.190. Capture defect in the default-off cache dump (Runtime.cpp:3864, V token-major index) fixed: real S2 error 6.64 -> 1.73 max, 3.05 -> 1.25 median (BF16 noise 0.0025). Both engine paths still disagree with the reference, so this is NOT a confirmed prefill-only bug; remaining suspect is the captured input (Q or cache dump). Gate 1 still fails. Original text: Validate the T4h8 fp32 reference before escalating anything (e0eb08d8: normalised error 3-6 means the engine
  and the reference disagree completely; production text is coherent, so the reference is the main suspect).
  (1) A hand case: 1 KV head, 2 query heads, 4-8 tokens, values small enough to check by hand. Engine prefill attention
  vs reference vs hand result.
  (2) Engine decode attention (a separate kernel) for the same real layer-3 query row vs reference.
  (3) Check the reference's GQA head mapping (query head -> KV head), its row/position indexing (local vs absolute),
  scale, sinks and gate.
  If the reference agrees with decode and the hand case while the prefill output disagrees, report it as a confirmed
  production bug with numbers and STOP. Otherwise fix the reference, re-run T4h7/T4h8 and gate 1, and report. STOP.
- [~] T4h10 PARTIAL (evidence/t4h10/t4h10_table.md, 2026-11-18): synthetic arms only; real S2 row-483 kernel bytes NOT captured, so Parts 1-2 on real data not done (hard cap not reached). Q byte-equal. Visible K (0..64) byte-equal 5 vs 2048. FIRST differing stage (5 vs 2048) is V of token 64, row 0 own token (visible): -115 vs -113, value scale 0.003814 vs 0.003875, so the two arms store different V for the same token. Gathered K at absolute 69 differs (masked for row 0, not causal). Host V reference also differs from staged V at token 0 (28 vs -87). Next: check which arm matches the host source V for tokens 0 and 64 (fixture packing bug vs token-major store with chunk stride, PagedAttention.cpp:459-475). Original text: Validate the Q and KV captures against what the kernel really reads (T4h9, b1cb5c3e: decode and prefill both
  disagree with the reference on real data; the capture is the suspect). (1) Read the kernel's own staged Q, K and V back
  from inside the kernel under a default-off dump flag (not host-side copies), for the real S2 row 483 and the synthetic
  arms. (2) Recompute the reference from exactly those bytes and compare to decode and prefill. (3) HARD CAP: if decode,
  prefill and the reference still disagree after (1)-(2), stop the correctness hunt, write up exactly what is known, and
  return to the original goal. ORIGINAL GOAL: the 5-row vs 2048-row difference. Compare the two prefill calls against each
  other using the kernel's own staged inputs and find the first stage where they differ (Q stage, K stage, V stage, score,
  running max/sum, P*V, final normalise). STOP and report.
- [~] T4h11 DONE (evidence/t4h11/t4h11_table.md, 2026-11-18): Q1 FIXTURE PACKING BUG: test writes chunk values [head][row][dim] (prefill_split_invariance_test.mm:673-675), store reads [head][dim][row] (paged_store_row.h:38-41, index (head*HeadDim+dim)*stride+token). Token 64 head 0 dim 0: source -0.234375, staged -0.4375 both arms; kernel q8 -115 (5-row) vs -113 (2048). Keys use the row-major index and match. Q2: store scale = maxAbs/127 over ONE token/head row (paged_store_row.h:80-97; one threadgroup per row, paged_attention_store.metal:14-25, PagedAttention.cpp:471-474): NOT call-dependent. No store fix needed. Not verified: the production QKV producer writes chunk values dim-major. Fix = test-only (T4h12). Original text: Decide whether the KV store's V scale depends on the call (T4h10, 09d0007f: token 64 V staged -115 vs -113,
  value scale 0.00381397642 vs 0.00387549214 between 5-row and 2048-row arms). (1) For tokens 0 and 64, compare the staged V
  of each arm against the host source V: is the fixture packing wrong? (2) Find over which values the int8 V scale is
  computed in the store (PagedAttention.cpp:459-475 and its store kernel): one token's own head vector, a 4-token block, a
  page, or the rows written by this call. If the group membership depends on the call (stride, chunk, row count), that makes
  the KV cache content split-dependent, which is the likely cause of the d=64 model difference. Report the scale formula
  with path:line, which arm is correct, and the smallest call-independent fix as a default-off flag. Do NOT implement the
  fix. STOP and report.
- [~] T4h12 DONE, splits=1 does NOT fix attention (evidence/t4h12/t4h12_table.md, 2026-11-18): fixture V packing fixed to dim-major (prefill_split_invariance_test.mm:673); sabotage (row-major V) fails gate 1. Producer writes V dim-major (attention_qkv_prepare.h:60) = store layout, so the production producer is consistent. Gate 1 with the corrected fixture FAILS both ways: flag off M=4699 4699/4699 rows at splits 5/32/64/323, M=387 387/387, M=64 64/64 at 5/32; flag on the same counts (first differing row 0, column 1-8). Real-model layer-3 check not run (gate 1 failed). Diagnosis (fixture packing) was incomplete. Original text: Confirm or refute the fixture-packing diagnosis and test whether splits=1 really fixes attention (T4h11,
  4b81ed8a: fixture writes chunk values [head][row][dim] at prefill_split_invariance_test.mm:673-675; the store reads
  [head][dim][row] at paged_store_row.h:38-41). (1) Fix the fixture's V packing to dim-major (test only). Sabotage-check
  that a wrong V layout makes the matrix fail. (2) Check the production producer's V layout: who writes the current chunk's
  V and with which index (path:line). (3) Gate 1 with SPLASH_SPLIT_INVARIANT off (original row-count split plan) and on
  (splits=1). (4) If on passes and off fails, run the real-model layer-3 two-calls-vs-one check (T4g method, real dumps, not
  the cache capture) with the flag on. Report whether splits=1 really fixes attention. STOP.
- [~] T4h13 PARTIAL, results INVALID for flag-on (evidence/t4h13/t4h13_table.md, 2026-11-18). BLOCKER: gpujob does NOT pass env vars set on the gpujob.py command line (verified: SPLASH_SPLIT_INVARIANT=1 gpujob ... -> job prints unset). Every earlier flag-on gpujob run (T4h2 onward) ran with the flag UNSET, so "splits=1 does not fix attention" (T4h12) is not established. Flag-off results stand. Flag-on answer md5s equal flag-off (082f22... / 127f80...), consistent with unset. Fixture fix committed separately (test only): V staged dim-major at both store and attend sites; the attend site was missed in T4h12. Step 2 not run. Original text: Real-model check only (synthetic attention hunt stopped: the fixture is not trusted for attention). Using the
  T4g method (real prompt, prefix 415, follow-up split at 64 vs one call, the production layer-3 per-op dumps, NOT the cache
  capture): run with SPLASH_SPLIT_INVARIANT off and on. Report per layer-3 op whether two-call equals one-call, and the first
  differing op for each setting. If flag-on makes layer-3 attention match, report the first differing layer/op beyond layer 3
  with the flag on. Commit the T4h12 fixture fix separately as test-only, with its sabotage evidence. STOP and report.
- [x] T4h14 DONE, valid (evidence/t4h14/t4h14_table.md, 2026-11-18; jobs print the flag value). (1) Row-major V sabotage (flag unset) fails the matrix (M=4699/387 rows 0-4/0-31/0-63, first col 8); restored dim-major gives the flag-off matrix again. (2) Gate 1 synthetic: flag OFF mismatches at splits 5/32/64 (M=4699, 387; 5/32/64 rows) and 64 rows at 323 for M=387; flag ON zero mismatches at every valid split. (3) Real prompt, prefix 415, flag ON: layer-3 ops 0/387 mismatching rows for all 10 ops (attention output included). Answers: one call 082f22fad7840a996ef7e9937759e765, two calls 082f22fad7840a996ef7e9937759e765 (flag-off two-call was 127f80...). Layer 4+ NOT established: layer-4 dump files lack row counts and are not complete 387-row tensors. Original text: Valid flag-on re-run (T4h12/T4h13 flag-on results were invalid: gpujob drops env set outside the job command).
  Workaround verified 2026-11-18: `gpujob.py fb59 -- env SPLASH_SPLIT_INVARIANT=1 <cmd>` prints 1 in the job. Disk: 33 GiB free
  (no cleanup needed). (1) Re-run the fixed fixture's sabotage (row-major V must fail the matrix), flag unset. (2) Gate 1
  matrix with the flag off and on (flag on via the env workaround; confirm the value read by printing it in the output).
  (3) Real-model layer-3 one-call vs two-call (prefix 415, split 64, T4g method, production layer-3 dumps) with the flag
  on, confirmed in the server log or a printed flag value. If layer-3 attention matches with the flag on, find the first
  differing layer/op beyond layer 3. STOP and report.
- T4h14 result (6be2c0c5): with SPLASH_SPLIT_INVARIANT=1 really set (env inside the gpujob command), attention is
  split-invariant. The d=64 real-prompt answer now equals the one-call answer (082f22fa...), and that one-call answer
  equals the reference. Attention fix (cause 2) WORKS.
- [x] T4k (wt 97c38ac; evidence/t4k/t4k_table.md) flag on: d=5,16,31,32 differ, d=33..382 match, 2/2 reps; flag-off 6-prompt identity equal. Answer-level split matrix with the flag on (t3b0_split.py method, real prompt, prefill-only then the same
  greedy generation): split offsets d in {5, 16, 31, 32, 33, 64, 128, 200, 323, 382} plus the unsplit reference, x2.
  Report which d still give a different answer md5 (expected: the final call or the first call ≤32 rows, i.e. the
  GGUF staged small-row path, cause 1). Commit the uncommitted splits=1 change in wt-59-fb as its own commit (flag
  default off, flag-off md5s unchanged on the 6 ident.py prompts). STOP.
- [x] T4i (agy; wt agent/followup-59-t4i; evidence/t4i). Flag on: 84/84 microbench cases bitwise (sabotage 53/84 fail); split matrix d=5..382 x2 all equal S0 in answer, final logits and final hidden md5; flag-off 6/6 identical; decode 12.10 vs 11.97 tok/s (noise). COST: ≤32-row calls +67..147% (Q4K 0.58→1.44 ms at M=5), and tail-only final-layer pruning is disabled under the flag. GEMM small-row fix (cause 1), after T4k: under the same flag, make ≤32-row GGUF prefill calls use the same
  per-output K order as the regular tile (re-test the stashed T4b1 change first). Gates: the T4k matrix all-equal x2,
  the 6 ident.py prompts flag-on vs new reference, decode tok/s and small-call timing not slower beyond the spread,
  plus a sabotage. STOP.
- Coordinator note on T4k rep 1: d≤32 (a first piece of ≤32 rows) gives a different answer. d=33-382 match, including
  d=382, whose FINAL piece is only 5 rows. An equal answer md5 does not prove bitwise equality: a small rounding change
  in the last rows may simply not flip a greedy token. From T4i on, every split gate must ALSO compare, bitwise, the
  final prefill logits (full-vector hash) and the carried state (KV + GDN state hash) against the unsplit run, not only
  the answer md5.
- [x] T4m (agy; evidence/t4m). Flag adds +86..+156 ms to warm follow-up TTFT at remainder 5-64 (>50 ms trigger → T4n); remainder 1 was 316 ms FASTER with flag (unexplained); paste5k 12.50→12.26 s (noise); decode same. Swap grew 0.76→4.1 GB during run, so absolute TTFTs are inflated; deltas are ABAB. Cost of the split-invariant flag end to end (measure only): with SPLASH_SPLIT_INVARIANT=1 vs off, ABAB ≥5:
  (a) the final small prefill call of a warm follow-up, remainder 1, 5, 20, 32, 64 tokens (time to first token);
  (b) paste5k TTFT; (c) decode tok/s. If (a) adds more than ~50 ms, design a cheaper small-M kernel with the same
  per-output K order as the prefill tile (next task). STOP after measuring.
- [x] T4n step 1 NEGATIVE (dbd7d5c on agent/followup-59-t4i; evidence/t4n). 1-SG and 2-SG instantiations are bitwise equal
  to the 4-SG tile (120/120; sabotage 19/60 caught) but NOT faster: Q4K M=5 staged 245 us, 4-SG 459, 2-SG 414, 1-SG 489.
  Cause: fewer simdgroups means serial dequant; staged wins via split-K parallelism, which changes the K order.
- [x] T4n step 2 PASS (504d804; evidence/t4n2). N16-1SG (TileN 16, 1 simdgroup, 160 vs 40 threadgroups) is bitwise equal to the 4-SG tile
  (300/300; sabotage 19/60 caught) and 28-33% faster: Q4K M=5 423→286 us (staged 228, 1.26x), M=32 280 vs staged 271 (1.03x).
- [x] T4n step 3 DONE (1a254bd; evidence/t4n3). All gates pass: microbench 84/84 (sabotage 53/84), split matrix x2 all = S0, flag-off 6/6, decode
  neutral. Flag cost on warm follow-up fell to +58 / +35 / +5 ms at remainder 20 / 32 / 64 (was +112 / +94 / +86), but remainder 5 is
  STILL +169 ms and remainder 1 is -305 ms (flag faster). The kernel can't explain either. Absolute TTFTs (0.5-3.5 s for ≤64 new
  tokens) are far above the 300 ms goal, so the harness timing needs checking too.
- [x] T4o DONE (00964bb trace port; evidence/t4o).
  - Remainder-5 cost = small-M GGUF linears +122 ms, of which the HC Q8_0 down 320x10240 (242 calls) is 17.7 → 103.8 ms. N16-1SG
    gives only 20 threadgroups and a serial K=10240. Plus prefill attention splits=1: +10.6 ms.
  - Remainder-1 "benefit" is an ARTIFACT: flag off gives a different first token, which triggers a memory pause and delays emission.
    Not a real effect.
  - Absolute warm TTFT: SSD expert reads (140-180 ms at 1 token, ~360 ms at 5) + 6 prefill passes (63-285 ms GPU). 300 ms needs
    those cut too.
- [x] T4p DONE (07298be; evidence/t4p). N8-1SG (TileN 4 impossible: matmul2d needs N%8). HC down 320x10240 at M=5: staged 219 us, N16 492,
  N8 405. Routed narrow shapes (N≤640) to N8. Warm follow-up flag cost: remainder 20 → +46 ms (≤50 ✓); remainder 5 → still +150 ms.
  The HC down's serial K=10240 chain is latency-bound without split-K.
- [ ] T4r Fixed split-K as the NEW reference for narrow-N shapes (the one-time reference shift is approved): use a FIXED K partition
  (e.g. S splits, reduced in a fixed order) for HC down (and other N≤640 shapes) at EVERY M, prefill and small calls alike, so the
  per-output order is chunking-invariant AND the small calls regain split-K parallelism. The idea sweep's I1 #4 estimated big-M
  HC-down split-K saves ~0.17 s of paste5k too. Gates: microbench bitwise across M (split-invariance), the T4k split matrix x2,
  paste5k ABAB (new vs old reference), remainder 5/20 warm TTFT, decode unchanged. NOTE: flag-on answers change once vs today
  (approved shift); flag off stays identical.
- [x] (orig) T4p Narrow-N exact fix: for N ≤ 640 shapes (HC down 320x10240 q8_0 is the big one), instantiate the prefill tile at TileN 8 and 4
  (more threadgroups, same per-output K chain). Microbench M=1-32 bitwise vs 4-SG; ABAB vs staged and vs N16-1SG. Then route those
  shapes under the flag and re-run T4m(a) remainder 5/20.
- [ ] T4q Why 6 prefill passes for a 1-5 token remainder, and the 140-360 ms expert reads: can type-ahead pre-read the experts the
  final call will need (its routes are unknown until it runs, but the prefix's experts are likely reused)? Measure only.
- [x] (was) T4o Explain the remainder-5 (+169 ms) and remainder-1 (-305 ms) flag effects, and the absolute warm TTFT level: per-phase timing
  of the final call with the flag on/off (SPLASH_OP_TRACE). Which paths change for M≤8 (tailOnly, the decode-style path for 1 row,
  draft context)? Measure only.
- [x] (was) T4n step 3: under SPLASH_SPLIT_INVARIANT=1, dispatch ≤32-row prefill GGUF linears to N16-1SG. Gates: T4k split matrix
  x2 bitwise (answer+logits+hidden md5 = S0), flag-off 6/6 identity, re-run T4m(a) warm follow-up ABAB (target: flag cost ≤50 ms),
  decode unchanged.
- [x] (superseded) step 2 plan: more parallelism over N instead of K: the prefill tile with TileN 32 (and 16), so 2-4x more threadgroups,
  each output keeping the identical K chain. Microbench as step 1 (bitwise vs 4-SG, ABAB vs staged). If still >1.3x staged,
  stop and accept ~+0.1 s or rethink.
- [ ] T4n (original) Fast split-invariant small-M kernel (triggered by T4m). STEP 1 = microbench only: the existing prefill template with ONE
  simdgroup (RowsPerSG 32, TileN 64, KS 64, same epilogue; table init with 32 threads), one group per 64 columns, plus a
  2-group variant. Bitwise vs the prefill tile at M=1-32; timing vs staged and vs today's flag-on prefill tile. Do NOT
  use the 8x8 register kernel (different primitive + chain seeds). Source: spec 65 implementation_notes, Fable follow-up 5.
