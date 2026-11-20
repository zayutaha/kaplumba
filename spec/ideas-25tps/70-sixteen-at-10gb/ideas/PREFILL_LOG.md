# Prefill idea agents (20 agents, 2026-11-20)

Same hard rules as `LOG.md`: read-only, no shell/build/model/GPU, no edits, no new hardware, no higher memory,
no KV quant, no quality loss, O(L) working set. Goal: boost prefill speed / double it if possible.

**Central finding so far (expert-predict agent):** fresh paste5k is ~12.27 s = 46.3 GB of expert reads
(floor ≥6.0 s at the 7.71 GB/s ceiling) + 10.94 s GPU compute; expert-read wait is only 0.69 s. Read-ahead
can recover at most ~6%. Doubling cold prefill requires halving GPU compute — outside read-ahead.

**Important distinction (prefix-reuse agent):** user-visible TTFT can be >2× because work can move into typing
time. A measured typeahead run with a 382-token hidden prefill cut Enter TTFT 5.806 s → 0.706 s (8.2×) when
identity was still broken; with SPLASH_SPLIT_INVARIANT now bitwise at offsets ≥33, a safe version is plausible
at unchanged peak memory. Cold prefill work itself is not doubled.

---

## A — Expert prediction for prefill (ses_e072a21cfffeF2COFrQl8NOsKP)
Long prefill chunks touch nearly every expert (433/512 per layer), so identity-level prediction is nearly
useless; read-ahead value is ordering/start time/short prompts.
1. Cross-layer same-token route carry as early-start predictor (`ExpertStore.cpp:3599-3676`): align token
   positions across layers; GUESS −0.1–0.3 s of 0.69 s wait (1–2.5%), possibly 0. Falsify: top-k overlap of
   L→L+1 routes vs global popularity from census patch.
2. Full-prompt token→expert table at t=0 for L0–2 (`QwenTarget.hpp:459-465,513`, `ExpertStore.cpp:1945,3653`);
   mainly short prompts (127-token chat TTFT 15–18 s), ~0 on paste5k. Falsify: count distinct experts/layer
   at 127 vs 4,788 tokens.
3. EDF candidate reservations by first-use GEMM-tile position (`ExpertStore.cpp:3551-3562,3641-3676`); GUESS
   −0.1–0.2 s (~1%), bounded by 692 ms wait. Falsify: trace-sim GPU tile demand vs numeric read order.
4. Abolish speculative-vs-demand for prefill; stream known set with 64 readers / 4 MB coalescing; DERIVED
   byte-level 6 s→6 s, net prefill ≈0. Falsify: pread microbench sequential-4MB vs random-2MB; kill if <1.5×.
5. Exact cross-turn prefix route memoization (`QwenPrefillPrefetch` carries history); GUESS large TTFT on
   long-prefix/short-new-turn chats; moot if KV cache already suppresses prefix prefill. Falsify: compare
   routes at positions < common prefix across two turns.

## B — Dense kernels for prefill (ses_e0729cc2dffe2JdPXAwJhRX5gs)
No idea doubles prefill. Dense bucket = 4.95 s of 12 s; storage floor 6.0–8.7 s. Exact wins total <0.5 s (~2–5%).
1. Fixed split-K for HC Q8_0 down at every M (`LinearGguf.cpp:341-357,558-605`): DERIVED 0.173 s paste5k
   plus removes most of +150 ms remainder-5 TTFT; +8.5 MB partials; NOT bitwise vs today (requires approved
   answer shift; fixed order makes it chunk-invariant). Falsify: synthetic 320×10240 Q8_0 at M=1,5,20,32,64,1664
   with fixed S=4/8/16, require byte-identical across M.
2. Fold hyper_connection_norm_loaded/mix into Q8_0 down/input prologue: DERIVED 0.170 + 0.110 s, memory DOWN
   (−98/−24 MB), but h.normalized may have multiple consumers — recompute cost must be measured. Falsify:
   standalone shader test, byte-identical fused vs separate.
3. Multi-format fused prefill dispatch for GDN/attention input projections: DERIVED 0.149 s, 0 MB, exact
   (each tile keeps its own K chain). Falsify: synthetic Q6_K+Q4_K segments byte-for-byte.
4. Co-issue two HC down projections sharing h.normalized: GUESS 0.02–0.05 s, low confidence.
Killed: direct-register Q8_0 MMA, b2 barrier amortization, new Q8_0 prepack, register-vs-staged retune,
reduction/epilogue-last-arriver, prefill gate/up fusion.

## C — Verify attention during prefill (ses_e072ab90cffehI5q1f5t2Gfl4W)
Attention ~0.55 s of ~12.7 s; deleting it entirely is <2×.
1. Fuse always-redundant single-split reduce into split epilogue: prefillSplits=1 for chunks >256 rows
   (`PagedAttention.cpp:238-246`), yet reduce + ~100 MiB/layer partials always dispatched. DERIVED 5–20 ms.
   Falsify: attention_variants_metal_test bit compare with poisoned partials; sabotage (drop sink term) fails.
2. Per-row rescale bitset instead of global atomic (`paged_attention_tile.h:174-183,247-248`); GUESS 10–40%
   of attention when few rows' max grows, likely <1% of paste. Falsify: bit compare all variants.
3. Emit compact QSA tile lists directly from block_indexer_select (`block_indexer.metal:333-433`,
   `sparse_attention.metal:23-86`): one dispatch + MB traffic, ~1–5 ms. Falsify: attention_sweep digests.
4. FLAGGED memory-hostile: 2-way split-KV on sparse QSA could save 0.1–0.15 s but adds ≥48 MiB.

## D — Typeahead / prefix reuse (ses_e07289048ffe7jFSglabt0TmOT)
Follow-up TTFT is 99.9% prefill; SSD expert reads 1.67 s of 2.99 s; spilled-KV read is already 0 ms
(prefix KV reuse works). Re-computed: every new row ×48 layers, template tail, last ≤31 reply tokens, SSD union.
1. **RECOMMENDED** Type-ahead hidden prefill with cut so Enter remainder ≥33: DERIVED large — measured
   5.806 s → 0.706 s (8.2×) for d=382 hidden prefill when it broke identity; now split-invariant at d≥33 with
   flag tax only +35/+5 ms at remainder 32/64. Real ≈4–5 s off Enter at unchanged peak. Falsify: tokenizer-only
   assert cut token IDs are exact prefix of final IDs and remainder ≥33.
2. Exact-end GDN state + partial-page tail removal: GUESS ~1 s per follow-up; must reuse disposable replay
   boundary state (~118 MB) or it breaks memory cap. Falsify: CPU sim over prompt-length traces.
3. Commit template suffix in hidden prefill + fix template drift: DERIVED removes 140–360 ms SSD floor +
   63–285 ms GPU; restoring 127 dropped cached rows avoids ~2.2 s. Falsify: tokenization-only compare.
4. Reuse resident experts across turns for final small call: GUESS 0.14–0.36 s. Falsify: route-trace replay.
5. IDLE_REPLAY shadow-lane prefill for pause turns: GUESS up to ~4 s, TTFT contention risk. Falsify: status
   counters (idle_replays/cancels) + state-object count unchanged.

---

## E — Chunk geometry (ses_e072a81d0ffeDI3mbDxlAJhRxE)
1. Prefetch the ENTIRE final prompt during type-ahead (zero remainder), including template suffix, with kept-lane
   rollback on edits: post-Enter prefill work → 0. GUESS 706 ms → ~50–150 ms, ~2–4× overall and ~10× on the
   prefill component. Falsify: trace-only replay with SPLASH_TTFT_TRACE over synthetic typing trajectories;
   assert post-Enter prefill rows/passes = 0 and rollback works.
2. Raise GROUP_CHUNKS 3→4 for long pastes: row cap 6144→8192, paste8k groups 2→1 (~halves full expert reads,
   DERIVED, GUESS −25–40% paste8k TTFT); +129 MB scratch/chunk → more lent slots, must re-measure peak.
   Falsify: CPU arithmetic for rows {4699,6144,7179,8192,9000,14336} with chunks {3,4}.
3. Constrain type-ahead split points to tile-plan-preserving boundaries (multiples of kTileRows) so deeper
   prefetch stays bitwise; enables d≈382 (706 ms vs 5.8 s) at correct answers. Falsify: plan-printout
   enumeration in prefill_split_invariance_test.mm comparing tile/split counts to unsplit call.
4. Disable time-slice row-halving on single-user path; GUESS 0 (cold) to large (warm); bounded by extra commands.
Cold paste: no doubling. Follow-up TTFT: yes, plausibly >2× via idea 1+3.

---

## F — Lane parallel / scheduling (ses_e07290ce4ffd2ncAkWHp0f6XdW)
1. Command fan-in via prefill slot margin 32→8 — MEASURED, ALREADY DEPLOYED: rows/command 2→5, commands
   127/2=64 → 127/5=26, TTFT −29% (126 tok), −43% (250), **−47% (892 tok: 106.6→53.9 s, 1.98×)**.
   Same footprint. Falsify: route census + `ceil(rows/rowsPerCmd)` assertion.
2. Expert-major wave pipelining to lift row cap: double-buffer read(wave k+1) ‖ MoE(wave k), accumulate in
   baseline rank order; GUESS −3–5 s on cold 127 tok; risk GDN/attention split-sensitivity.
3. Kept-lane retention with epoch-guarded retirement: DERIVED ~1 s on ≤16-row follow-up, but bit-identity
   explicitly waived (0.16 dlogit drift) — not eligible under our no-quality-loss rule.
4. Idle-lane pool + prefix work stealing: GUESS 0.5–3 s on matching follow-ups; ~69 MB/lane — memory risk.
5. Host-step spin removal: DERIVED ≤1–2%, likely reject.
Cold 127 tok realistic exact ceiling ~1.3–1.6× (storage replay 8.613 s of 12.244 s ≤1.42×).

## G — QKV / epilogues (ses_e07299896ffdf5FrAUIOmBmMUw)
QKV already ONE dispatch; q/k norm+RoPE and residual-add already fused. Remaining small dispatches:
1. Fuse hyper-connection RMSNorm into hyper.down input prologue: DERIVED ~8 GB HBM ≈ 30 ms; HIGH risk
   (full-K reduction order must be bitwise). 2. Fold hyper_low silu into hyper.up staging: sub-percent.
3. Fold attention output gate into prefill attention store: low single-digit %. 4. Fuse PLE key+value projections:
   small. 5. Fuse QKV with q/k norm+RoPE: ambitious, net small, VERY HIGH risk. No 2×.

## H — Memory planning / scratch (ses_e0728b5d6ffe6IkzVMs2vMdwi2)
1. Right-size prefill scratch to actual command rows (not 128-row pad): DERIVED ~491.6 MB peak removed,
   TTFT GUESS 0–30 ms. 2. Delete ~308 ms restore from TTFT by lending into arena plane-tail holes in place:
   DERIVED ~0.32 s of 12.1 s (2.6%), zero peak delta. Falsify: geometry-only test enumerating 9 aligned holes.
3. Pre-size/hold CPU-matmul scratch for whole chunk sequence: mmaps once, no per-chunk churn; few ms.
4. Double-banked token/position staging ring to remove per-chunk GPU drain (Rust engine): +16 KiB, hazard.
5. Do NOT reuse cross-chunk SubsetPlan routes (merged-chunk experiment regressed +13.83 s, +69 GB prefetch).

## I — Reference mining for prefill (ses_e0727a8b7ffegzg616vKyXCwfe)
1. Exact block-chained prefix restore with revalidated hash chain (omlx prefix_cache.py:669-716,725-759,
   1186-1200; paged_cache.py:384-390,451-460; llama.h:885-900): DERIVED >2x effective prefill/TTFT if >50%
   transcript shared; zero on cold. Risk: SWA ring state, TOCTOU, identity in hash — silent wrong answers.
   Falsify: token-prefix matcher over chat dumps + hash-chain unit test (one-token change truncates at block).
2. Measured-transient adaptive chunking with fixed scratch (omlx prefill_transient_tracker.py:21-58):
   GUESS ~0% on hot case; value is 8k/16k staying in budget. 3. One fixed staging pool measured once:
   GUESS 0-5%, mainly O(1)-in-L scratch bound. 4. Prompt/cache-hit accounting as regression gate: 0% direct.
Only #1 can exceed 2× and only for warm multi-turn with long shared prefix (effective TTFT, not cold work).

---

## J — Profiling / attribution (ses_e0726f3f2ffelHM36C6DiSD46F) — 2x VERDICT
paste5k 12.27 s = 10.94 s GPU compute (actually wall span between expert waits, not pure kernel-busy) +
0.69 s expert wait + 0.64 s unassigned. Per-kernel census (different build): routed experts 4.475 s,
dense GGUF 4.945 s, slot-copy 0.652 s, attention 0.610 s, GDN 0.386 s, HC 0.389 s; GPU busy 11.888 s.
MoE rate 4.94 TFLOPS vs dense 7.0–7.2 (≈1.6 s headroom); "unexplained 1.9 s" decomposes into MoE inefficiency
(~1.6 s) + non-FLOP ops (~1.05 s). Measurement plan M1: unify E1+X3 in one build with SPLASH_GPU_OP_TIMES +
SPLASH_OP_TRACE, layer-labelled; kill if per-layer sums ≠ 10.94±0.3 s. M2: close 0.64 s offline; M3: fix
FLOP/byte census; M4: wait-bubble stamps (spec 58 found GPU window 99.9% busy).
Ideas: A raise MoE GEMM 4.94→7.0 TFLOPS (exact, GUESS 1.0–1.4 s); B remove slot-copy+gather from critical
path (0.652+0.126 s, GUESS 0.4–0.7 s); C zero-copy lend/restore (0.49+0.42 s, GUESS 0.4–0.9 s).
**2× impossible under standing rules:** compute floor 9.0–9.9 s and SSD floor ~9–9.7 s for 43–46 GB;
best stack ≈10 s (~480 tok/s) = ~1.2–1.25×. Dense already at 91–93% of tensor ceiling; ANE/CPU NO-GO.

---

## K — ANE / co-processor alternatives (ses_e0727e6c2ffeyv832VkJm5ACuC) — 2x KILL
ANE root cause MEASURED: no IEEE-754 FP32 pipe; ~17-bit fixed-point accumulator → 44% elements differ ≥1 ULP,
~5e-4 abs error; Q8_0/K have no exact ANE encoding; FP16 expansion 31.5 GB > 24 GB RAM. T5 NO-GO.
1. Different ANE route (private SPI/INT8 exact-sum/hi-lo EFT/GPU repair): KILL, 0 s — integer sum ≠ sequential
   fp32; EFT needs 12.3 TB DRAM; repair needs full GPU recompute. 2. GPU integer/FP16 spare pipes: KILL —
   matrix unit IS the fp32 ALU array; exact ceiling ~7.7 TFLOPS, no second exact order (t17 order_test).
3. CPU SME/NEON column split (T21b2): SURVIVES — GPU 83–85% columns, CPU trailing 15–17%, bitwise; MEASURED
   −0.59 s paste5k / −0.43 s paste8k; +0.27 s DERIVED for remaining projections; +42.8 MB scratch.
4. CPU MoE expert tiles: speculative — −0.706 s DERIVED, but shape efficiency unmeasured; must falsify first.
5. Secondary Metal queue overlap GDN with router/shared-expert: SURVIVES, −0.085 s DERIVED, ~32% overlap cap.
**Absolute floor:** 53.97 TFLOP matrix work / (GPU 7.74 + CPU 2.40 MEASURED TFLOPS) = 5.32 s + 1.71 s
non-matrix = **7.03 s (~668 tok/s)**; storage floor 8.6 s. 5.87 s (2×) needs 128% of all transistor peak.
Best exact reachable ~10.25 s (~458 tok/s).

---

## L — GDN state (ses_e0729f7eeffeJc0eiIVpvxUHYs) — CAVEAT: explored scratch/sushi Zig engine, NOT splash C++
Base: 48 GDN layers, Hv=48, Dk=Dv=128, state ~151 MB. Live state code is in scratch/sushi/src; the C++ paths
cited by earlier agents are not in that checkout. Treat as idea sources, not drop-in splash patches.
1. Stop materializing fresh state at checkpoints (`transformer.zig:9165-9179,11571-11583`): 3 dispatches/layer
   ×2 ×16 checkpoints ≈4,600 removed ≈30 ms, GUESS 0.5–1.5% TTFT, bit-identical. Risk: sharing a slice pins
   chunk parent (3.4× resident under-count). Falsify: fresh-vs-sliced unit test + sabotage.
2. Chunk-parallel GDN recurrence with carry scan (`gdn_pipelined.metal:5-8,75-97`): DERIVED critical path
   T→T/12; GUESS 1–3% TTFT; HIGH parity risk (already non-bit-identical), needs KLD gate + 32 KiB cap.
3. Extend fused GDN prework to every prefill arm (`transformer.zig:15238-15324,22627-22672`): DERIVED ~25 GB
   traffic ≈90 ms, GUESS 0–2%, LOW risk (fused path already bit-identical).
4. Ping-pong per-layer state buffers across chunks: 768 alloc/free pairs removed, sub-1%.
5. Move checkpoint copies to side stream: 0.3–1% TTFT.
No 2×: GDN is ~0.4–0.48 s of ~12 s; deleting all of it gives ~1.04×.

---

## M — Exact algebraic rewrites (ses_e07273445ffeQ5fpoXPp6r5vma) — no 2x
10.94 s = ~57 TFLOP fixed model math vs measured 7.74 TFLOPS exact ceiling → ~7.3 s matrix + ~1.7 s
non-matrix ≈9 s floor; halving needs deleting ~26 TFLOP = quality loss.
1. Run the 2 ungated shared-expert slices inside routed m32l grouped GEMM (MoE.hpp:40-50): GUESS 0.15–0.35 s;
   risk shared quant formats. Falsify: one-layer bitwise grouped-GEMM vs current path.
2. Concatenate-N prefill projections (GDN qkv+gate, attn q+k+v): GUESS 0.2–0.4 s dispatch saving, zero FLOP
   reduction. Falsify: CPU bitwise concatenated vs separate matmuls.
3. Offload exact dense projections to CPU under GPU expert GEMMs: DERIVED ≤0.9 s, realistic ~0.4 s; X2 harness.
4. Cross-chunk expert row merging: DERIVED ≤0.27 s, already killed once (+599 MiB, regression). Falsify first.
5. Offline exact-zero scan of dequantized EXL3 weights: GUESS ≤0.5 s only if ≥10% exact zeros; histogram test.
Rejected: fewer routed experts, storage compression, 2-queue GPU concurrency.

## N — Prior prefill negatives mining (ses_e072762c6ffeDs512W7ihElBe3) — no 2x
Recurring broken assumptions: bigger tiles help (false at 90–94% of peak), kernel wins transfer (false for glue),
skip/approximate work (false), merge chunks/add waits free (false on memory/graph).
1. Layout-equivalence zero-copy expert load (skip repack where bytes already match): up to 0.65 s DERIVED ×
   eligible fraction; falsify with 80 real experts byte-compare, kill if <30% eligible.
2. Bounded cross-chunk tail bundles from existing groupedInput scratch: 0.2–0.3 s GUESS, identity risk at
   scatter/combine (spec 49 broke here); kill if <5% row reduction.
3. Fuse repack into vectored preadv completion (iovec lands directly at slot-plane offsets): 0.4–0.65 s DERIVED;
   falsify with fake-arena byte compare + 8-reader copy-rate test; kill if >100 ns/4 KiB added.
4. Dual-issue dequant byte work on integer pipe while matrix pipe runs: 0.2–0.5 s GUESS; kill if overlap <0.5
   or bits differ. 5. Fold bf16→f32 conversion into producer epilogue: ~0.15 s GUESS, gate on DRAM bytes.

---

## O — Prefill MoE loads (ses_e072a5578ffeXkk0B0xHPZPgPl)
1. Coalesce prefill read-ahead into multi-expert groups (today one Group per expert, 3×~700 KB preads;
   `ExpertStore.cpp:2918-2934,2072-2078,1714-1769`): GUESS 3–8% TTFT; engine ~3.5 GB/s vs 4.888 sorted-range
   ceiling. Falsify: reconstruct extents count=1 vs N from frozen census, ABAB×5, kill if <5% rate gain.
2. Equal-work contiguous-run subset partition (`ExpertStore.cpp:3543-3554`): GUESS 1–4% TTFT; upper bound from
   per-expert tile counts. Falsify: CPU replay of request-tiles.txt.gz; require ≥3% and subset ≤capacity.
3. Promote carried read-ahead into free arena slots (`ExpertStore.cpp:3636-3668,2844-2873`): GUESS 5–10% TTFT
   max, needs ≥80% coverage. Falsify: route census + free-slot replay; kill if <80%.
4. Farthest-next-use eviction of carried staging groups: GUESS 1–4% TTFT; simulate re-read bytes, ship only if
   ≥10% fewer. No 2× — oracle offset-sorted replay still 8.613 s for 42.1 GB.

## P — Draft model prefill (ses_e07293519ffe6AnnqYBqOyIgFv)
Key fact: draft prefill produces NO draft logits/candidates over the prompt, only hidden projection, 4-bit window,
K/V rings (DFlashDraft.cpp:155-227); first token comes from target head (Runtime.cpp:1962-1976). So draft work can
be changed without changing sampled output — only acceptance/tg/s at stake.
1. Truncate/skip cache-hit draft-ring rebuild (2048 → R≈128–512 or 0) at Runtime.cpp:2887-2889,1752-1760,1894-1896:
   DERIVED ~100 GFLOP removed per hit (~30% of a 40-token continuation's prefill). Falsify: synthetic cached state,
   rows 2048/128/0, 32 tokens identical + finite K/V + active-row count.
2. Shorten sliding window 2048→512 (Model.hpp:601, ExecutionGeometry.h:18): 4× less draft work but trained at
   2048 → lower acceptance. Falsify: draft_context_plan_test.cpp scale assertions + byte accounting.
3. Drop materialization windows when no state published: cold 10K draft rows 4112→2064, ~1% total.
4. Fuse draft context pass into target captured-hidden production: GUESS 1–3%; byte-compare rings.
5. Skip 4-bit window store for rows no state needs: <1%.
No 2× end-to-end; idea 1 can approach 2× on the prefill portion of a very short cache-hit continuation.

## Q — SWA/window handling (ses_e072825b5ffeImKmI7N3R4BFjR)
Caveat: C++ checkout gone; splash claims cited via spec lines, Rust claims cite live files.
1. Clamp prefill key loop to live causal/window band (crates/kernels/src/attention.metal:1271,1243; gpu_cache.rs:257-261):
   DERIVED 2× on sliding-layer attention (half the key iterations); sliding is 24% of 24k attention FLOP →
   ~1.1× at 24k, up to ~1.2–1.3× at ≤4k. Bit-identical if range_end is threadgroup-uniform. Falsify: bit-compare
   positions 0..1023 at key_count=1024 + K-fragment-load counter halves; sabotage one slot too small must fail.
2. Key-split prefill flash reusing decode split+combine: GUESS 1.1–1.3× long context; naive BQ=2 was −2/−6.2%.
3. Last-layer dead-row elimination through windowed/sparse attention+indexer: GUESS ~0.14 s (~1.01×).
4. Window-aware KV page-store elision + read-only page-table marking: GUESS 1.05–1.15×; chunk boundary fragile.
5. Fuse QSA indexer window filter + share block list across chunk: GUESS 1.05–1.1×.
No 2× end-to-end; only sliding-attention slice itself is 2×.

---

## R — First-token path (ses_e0728689affe68G2I6yK1e3yyk)
1. Defer DFlash draft-context capture out of the first-token command (Runtime.cpp:2520 before :2564): GUESS
   10–60 ms/follow-up; risk: request stopping at token 1 must still capture; flag off default. Falsify:
   command-graph test, first-token logits bitwise equal + static audit no kernel reads window before decode.
2. Skip LM head for typeahead prefill-only sentinel request (Engine.cpp:2659-2663, Runtime.cpp:2389-2391):
   DERIVED ~1.27 GB weights ≈5 ms, GUESS 5–15 ms per hidden prefill. Falsify: dispatch-count unit test
   (flag+sentinel emits no addHeadBatch, normal score request still does), sabotage by removing gate.
3. Specialize first-token head to 1 row/lane instead of 8 (Runtime.cpp:1936-1987, Linear.cpp:34-38): GUESS
   1–3 ms, weight traffic unchanged. Falsify: shader test, all 248,320 logits bitwise vs 8-row path.
4. Fold greedy first-token argmax into head epilogue: GUESS 0.2–0.5 ms, upper bound <0.4 ms. Falsify: CPU
   tie/NaN test.
5. Use hidden request's discarded final-row logits to speculatively prefill next typed token with exact rollback:
   GUESS 0.12–0.36 s per matched token; kill if match rate ~0. Falsify: offline token replay over chat trajectories.
No cold doubling; only type-ahead ideas exceed 2× user-visible Enter TTFT.

---

## S — KV write path (ses_e072966afffeLVMVnu9d2tYoIq)
1. Publish the partial tail page (≤31 tokens) as length-tagged provisional block so next turn reuses it
   (`Cache.cpp:401-463,522-544`, `KvCache.hpp:99-116`): GUESS 0.2–1.0 s/follow-up; risk partial blocks lack
   pooled index key → sparse mask changes. Falsify: cache unit test insert 20-token tail, find 20+5 sequence
   → matched 20 / exactly 5 new pages; sabotage drop length tag must fail.
2. Split-invariant type-ahead hidden prefill with KV-page carryover — only >2× candidate (user-visible Enter
   TTFT), DERIVED 5.806→0.706 s measured with broken identity; now bitwise at d≥33 → ~4–5 s off Enter.
3. Defer KV spill demotion past command's attention: GUESS 0–0.1–0.5 s, zero when prefix KV already resident
   (spilled-KV read already 0 ms on follow-ups).
4. Contiguous-extent fast path in prefill KV store: small, page-table load removal.
5. Single-simdgroup scale reduction in int8 store: <1% of paste.
No cold doubling; prefix reuse already suppresses re-storing matched blocks.

---

## T — Host graph / command count (ses_e0728e123ffdIdxPkwp6txbw8w)
1. Intern pipeline identity, delete per-dispatch string/hash/sort work in prepare() (CommandGraph.hpp:34-51,125-137,
   MetalBackend.mm:1067-1077,1184-1212); paste5k = 8,814 dispatches. GUESS ≤0.5%; DERIVED ceiling ~0.5 ms/pass
   from TTFT_TRACE host_ms vs ~1000 ms/pass wall. Falsify: 8,814 synthetic add calls + find + sort of ~70k
   pointers; kill if <1 ms. NOTE: overlaps the VERIFIED host-dedupe generation stamp (SHORTLIST).
2. Memoize per-chunk plan recomputation (QwenTarget.cpp:373-382, PagedAttention.cpp:251-269): GUESS <0.2%.
3. Host-step wake/fence policy for prefill expert loads (prefill uses Idle, decode Awake; ExpertStore.cpp:4076-4081):
   GUESS 0.5–2%; risk 512-buffer cap (673 required with a Wait step). Falsify: spin microbench, kill if spin cost
   ≥ restart saving. 4. Remove /status full-JSON side effect during request: <0.5%, removes ~10 ms tail spike.
5. Pipeline prefill passes: DERIVED ≤0.5% (host_ms 0.25–0.75 ms/pass vs ~1000 ms/pass wall); do not build.
No 2×: measured non-GPU host gap is 0.25–0.75 ms/pass (0.05% of ~6.2 s TTFT).

=== ALL 20 PREFILL IDEA REPORTS LOGGED ===
