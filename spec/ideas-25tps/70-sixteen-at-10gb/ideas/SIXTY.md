# 60 ideas — 30 decode, 30 prefill (2026-11-20, coordinator)

Checked against LOG.md, PREFILL_LOG.md, EXTREME_LOG.md, SHORTLIST.md, README "dead" list, and specs 67/69, so none
should repeat a killed idea. Nothing here is measured. Every idea has a cheap kill test. Run each kill test first.
Tags: **[EXACT]** follows every standing rule. **[WAIVER]** needs the user to approve one named rule first.

## Why most past ideas failed (read first)
- **Decode** speed is set by how many bytes are read from disk per token (452 MB/token, 51% expert-cache hit at 10.7 GB).
  The one lever that has been proven is cache size: an arena of 4.95 GB gives 9.7 tok/s, and 8.9 GB gives 15.5
  (spec 69 T2). Host, kernel and prefetch ideas attack buckets of 5% or less. Cache-policy ideas are capped, because
  every causal policy captured only 0–0.5 points of the 21-point gap to Belady.
  So the work that can pay off is: (A) **free memory for the cache without raising the footprint**, (B) **more
  committed tokens per byte read**, and (C) keep the disk fully busy, which is capped at about 1.25×.
- **Prefill**: a cold paste5k measures 11.8 s. The exact floors are about 9.5 s on the GPU alone, about 6.5 s with
  GPU+CPU, and 6.0 s for the SSD. Doubling (5.9 s) is **below the floor**, so no kernel idea can double a cold paste.
  Doubling can only come from (A) removing work, (B) doing the work before Enter or reusing it, or (C) waivers.
- Facts from the GGUF census (scratchpad gguf_census.py): dense weights total 4.41 GB. **1.26 GB of that is BF16
  hyper-connection projections** (hc_attn/ffn_down/up). Router 0.126 GB BF16, ssm_out 0.60 Q8_0, output 0.52 Q6_K,
  attn_qkv 0.71. Experts: 51 GB, of which down = IQ4_NL 18.4 GB (≈45% of every expert's bytes). The PLE table
  (28.8 GB) is on disk.

---

# DECODE (30)

## A. Free memory for the expert cache, same 10.7 GB (each +0.5 GB ≈ +250 slots ≈ +3 hit-pts ≈ +6%)
1. **[EXACT] Lossless BF16 exponent coding (DFloat11-style) for 1.45 GB of BF16 dense** (HC 1.26 GB + router +
   indexer + ple_key). BF16 exponents usually carry about 2.6 bits of entropy out of 8, so expect about 30% smaller
   (≈0.45 GB to the arena). The GEMV kernel decodes them, and the weights stay bit-identical. *Kill:* first confirm
   the engine keeps these as BF16 rather than requantising them (Qwen4Exp loader). Then compute an offline Huffman
   size of the real tensors' exponents. Kill if it saves less than 20%.
2. **[EXACT] The drafter shares the target's embedding/LM head.** DFlash normally reuses the target's. If the
   0.523 GB drafter holds its own copy, that wastes up to about 0.3 GB. Output stays exact, because only q changes.
   *Kill:* byte/shape-compare the drafter tensors with token_embd/output.weight.
3. **[EXACT] Lower-bit drafter (4/3-bit).** The drafter's precision changes only acceptance, never the output. Give
   the freed bytes to the arena. *Kill:* use the spec-68 dataset on the CPU: τ with fake-quantised drafter logits vs
   bytes freed. Keep only if (hit gain) outweighs (τ loss).
4. **[EXACT] Shrink to the measured high-water mark.** Shrink runtime reserve (0.537 GB) and lane state (0.276 GB) to
   their real peaks and move the rest to the arena. *Kill:* log Metal allocation high-water over a 3-turn chat.
   Kill if slack is under 150 MB.
5. **[EXACT] Use only the lanes that are used.** splash-chat keeps 4 lanes. A single user may need 1–2. Each unused
   lane goes to slots. *Kill:* count live lanes per turn in existing /status traces.
6. **[EXACT] Right-size prefill scratch (VERIFIED −517 MiB peak), then lend the gap.** Then lend the remaining shared
   prefill arena to the cache during decode. The resting footprint stays ≤ today, because the peak dropped first.
   *Kill:* memory_plan arithmetic must show resting ≤ 10.70 GB.
7. **[EXACT] Make the arena and the page cache exclusive (victim cache).** Today about 1.9 GB of Cached Files can
   duplicate experts that are already in the arena. Read arena-bound experts with F_NOCACHE. On eviction from the
   arena, F_RDADVISE the victim so it lands in the page cache. Effective capacity rises by up to 1.9 GB.
   *Kill:* use mincore() to count arena∩page-cache overlap on a live run. Kill if the overlap is under 300 MB.
8. **[EXACT] Admit only experts to the page cache.** Check what fills Cached Files today: PLE table pages,
   token_embd stream, GGUF dense pages, KV spill. Keep only experts there. *Kill:* a per-file mincore census after a
   chat run. Kill if experts are already ≥90% of it.
9. **[EXACT] Byte-weighted eviction across quant layouts.** Experts range from 1.9 MB (IQ2_S layers) to 2.3 MB
   (IQ3_S layers). Rank by expected hits per byte, not per slot. *Kill:* replay routes.jsonl with real sizes and
   require at least +3 byte-hit points.
10. **[EXACT] Cache per projection.** Hold only the down part (45% of the bytes) for "half-hot" experts. This gives
   a finer knapsack fit, and a miss then reads only gate+up, so the wait is shorter. *Kill:* sim with
   projection-sized units vs whole experts at the same bytes.

## B. More committed tokens per byte (the only bucket with 2× headroom)
11. **[EXACT] Resident one-pass proofreader.** Run one target forward over the whole DFlash block using only resident
   experts. That costs 0 disk bytes and is one pass, not 8. It picks the candidate to verify at each position.
   Acceptance uses the transformed q', so the output stays exact. This is the cheap form of the spec-70 self-drafter.
   *Kill:* GPU-probe the time of a resident-only 8-row forward. Kill if it is over 25 ms, or if τ gains less than
   1.3× on 300 tokens.
12. **[EXACT] Training-free layer-skip self-draft (SWIFT) inside GPU idle time.** The GPU sits idle for about 75% of
   each ~160 ms cycle, waiting on the SSD. Use that time to draft the next block for the most likely outcome
   (PEARL-style "post-verify"). *Kill:* measure GPU idle ms per cycle and the acceptance of a 50%-layer resident draft.
13. **[EXACT] Abort rows mid-forward by their actual miss cost.** After each layer's router, drop trailing verify rows
   whose *new* misses cost more than their survival value. This differs from the rejected cost-min W (1.55%), which
   decides before the cycle. *Kill:* replay the slot trace + T7 τ data, comparing bytes saved with τ lost.
14. **[EXACT] Overlap-biased proposal q̃** (spec 32 V2, still OPEN, never killed). Reweight drafter candidates toward
   tokens that reuse the cycle's expert union. The verifier uses q̃, so the output stays exact. Upper bound: 87% of
   draft-only misses. *Kill:* live capture of candidate logits, then offline τ vs bytes.
15. **[EXACT] Sibling branches under a byte budget, pruned per layer.** A branch is optional. Drop it at the first
   layer where its new misses exceed the budget. This is not the same as free-riders, which had a zero budget.
   *Kill:* offline union-of-experts per layer for main+sibling rows.
16. **[EXACT] N-gram rows only where DFlash agrees.** For code and summaries: add prompt-lookup rows to the tree only
   when they match DFlash top-2. That gives free acceptance on copy-heavy replies, at about 0 cost on chat.
   *Kill:* offline on code/summary dumps.
17. **[EXACT] Draft the next block during the last layers' disk waits.** Assume full acceptance while layers 40–47
   wait. If the assumption holds, the next cycle starts at once. *Kill:* compute P(all accepted) from the T7 data.
   Kill if it is under 25%.

## C. Keep the disk busy (cap ≈1.25×)
18. **[EXACT] Check which cores the reader threads run on.** If they run on E-cores, reads complete late. agy shells
   run at nice 5, which puts them on E-cores. *Kill:* run `ps -M` / powermetrics during a live decode, then set
   QOS_USER_INTERACTIVE.
19. **[EXACT] Re-measure the SSD ceiling now.** Disk free space, file layout and QoS all differ from earlier runs, and
   the two notes conflict (4.8 vs 6.94 GB/s). Bucket C exists only if the true ceiling is ≥25% above 5.5 GB/s.
20. **[EXACT] Bundle the shortlisted VERIFIED small items and A/B them once.** The bundle is the generation-stamp
   prepare(), R-row sampling, and the GDN phase-B row bound. Expect about +2–5%. They are cheap and already proven
   exact.

## D. Needs a rule waiver (these are the realistic 2× routes)
21. **[WAIVER: Cached Files] Expert L2 in reclaimable page cache.** macOS drops clean file pages *first* under
   memory pressure, so this cache cannot freeze the Mac the way app memory can. Measured: +1.7 tok/s from the first
   step. Hit rate goes from 51% to about 75% with about +4 GB, which is about 1.6×.
22. **[WAIVER: memory] Memory-pressure-elastic arena.** Grow the arena when free RAM is above N GB, and shrink it
   immediately on a DISPATCH_SOURCE_TYPE_MEMORYPRESSURE warning. You get 15 tok/s when the Mac is idle, and
   10.7 GB otherwise.
23. **[WAIVER: approved for measuring only] Measure I1** (lend +0.8 GB prefill scratch during decode). Expect +8–10%.
24. **[WAIVER: drafter retrain] Bytes-aware drafter fine-tune.** The loss weights each token by the disk bytes its
   acceptance saves, not only by its probability.
25. **[WAIVER: drafter retrain] Drafter routing head.** An extra head on the drafter predicts the target's experts
   for each draft token, which feeds #14 and prefetch.
26. **[WAIVER: memory] Reach 4,464 slots by any mix of #1–#10 plus waivers.** Spec 69 shows this is ~15.5 tok/s.
   Stacked with B (τ 1.95→2.6) it gives about 20+.
27. **[WAIVER: Cached Files] Persist the hot set across restarts.** Write the LRFU scores + hot-set list to disk.
   After a restart, read the hot set back into the page cache, not the app arena. TTFT after a restart improves.
28. **[EXACT] Cost model to rank A vs B.** Before building anything, fit tok/s = f(slots, τ, rows) from the spec 69
   T2 sweep plus T(W). Then rank #1–#17 by predicted gain per day of work. This decides the order of everything else.
29. **[EXACT] Spend reclaimed bytes on slots in the layers with the most misses.** Do this when giving slots from #1–#10.
   Static, from the miss-per-layer histogram (fold into #9's sim).
30. **[EXACT] PLE gather fully off the critical path.** The n-gram hash depends only on tokens. Issue the layer-1 PLE
   row reads as soon as the draft tokens exist, before the cycle starts. *Kill:* check whether spec 25 already does
   this. Kill if the PLE wait is under 1 ms/cycle.

---

# PREFILL (30)

## A. Remove work, exactly
1. **[EXACT] Layer 47 keeps only K/V for rows that are not final.** Compute only the K, V and indexer-key columns.
   Skip the Q and gate columns, attention, o_proj, the FFN-side HC mix and the shared expert (the MoE part is already
   done). About −2% FLOPs. *Kill:* FLOP count in the plan, plus a bitwise logits test.
2. **[EXACT] Skip QSA indexer queries for rows at positions < 2048.** Below indexerTopBlocks×4 = 2048 tokens, QSA
   attends to every block, so scoring is dead work. Keys are still needed. *Kill:* grep whether the engine skips
   this already, then digest-compare.
3. **[EXACT] Persistent system-prompt/template KV + GDN snapshot on disk.** Every new chat would skip that prefill.
   *Kill:* measure splash-chat's system-prompt token count.
4. **[EXACT] Persistent document cache across sessions.** Use a hash chain of 2048-token blocks. Store KV + GDN
   state checkpoints (about 250 MB per 5k tokens). A re-pasted file then loads in about 40 ms instead of 11.8 s.
   *Kill:* hash-chain unit test (a one-token change truncates at its block).
5. **[EXACT] Save each chat's state to disk at the end of every turn.** Reopening an old chat or restarting the
   server then costs about 0.1 s, not a full re-prefill.
6. **[EXACT] Edit/regenerate reuse up to the divergence point.** Add a GDN checkpoint every 256 tokens. The
   recurrence blocks reuse past the last checkpoint. *Kill:* read today's checkpoint spacing.
7. **[EXACT] The drafter's context prefill does not affect the output.** Move it to the CPU/ANE, lower its
   precision, or run only its last 2048 rows. Only acceptance can change. *Kill:* draft-prefill GPU ms in the
   paste5k op profile. Kill if under 0.3 s.
8. **[EXACT] Fuse MoE combine into the down epilogue in fixed slot order.** This removes about 1 GB/layer of
   intermediate traffic (≈0.2 s). *Kill:* per-kernel bytes in the existing census.

## B. Do the work before Enter, or reuse it (the only routes to 2× user-visible time)
9. **[EXACT] Start typeahead on the first turn, at the paste.** Prefill starts when the text is pasted. Users need
   more than 10 s to type their question, so after Enter only the question + template remain (≥33 rows,
   split-invariant). *Kill:* read the web-harness/server trigger to see whether it fires on turn 1 and on paste.
10. **[EXACT] Prefill a long paste while it is still arriving or being edited.** Use 2048-row aligned chunks, so
   split-invariance holds.
11. **[EXACT] Pre-read experts at paste time**, using the layer-0 router on embeddings as a prior. It is speculative
   only, so the output is untouched. This warms the SSD stream before Enter.
12. **[EXACT] Background-prefill an attached file when it is attached**, not when the message is sent.
13. **[EXACT] Keep the prefix cache through a model reload** (fold into #4/#5).

## C. Compute faster
14. **[EXACT] Thermal/clock check.** Log powermetrics GPU MHz and Low Power Mode during paste5k. If clocks drop
   10–20%, that is free time to recover. *Kill:* one run with powermetrics.
15. **[EXACT] Use every matrix unit on the CPU.** Check that the CPU split uses the SME units of both P-clusters,
   plus the E-cluster's. *Kill:* microbench 1/2/3 threads pinned per cluster.
16. **[EXACT] The CPU takes whole layers of the next chunk's dense projections, instead of column splits.** That
   means one sync per layer and no partial merge. *Kill:* model it from the S2 timings.
17. **[EXACT] E-cores do the reads and repacks**, so the P-core SME units never stall.
18. **[EXACT] HC BF16 GEMMs at the dense-tile rate.** They are 1.26 GFLOP/token (≈6 TFLOP per paste5k ≈ 0.8 s floor).
   *Kill:* check where they sit in the op census and their achieved TFLOPS.
19. **[EXACT] Finish S1 (MoE GEMM 4.94→7 TFLOPS) and S3 (compute from staging).** These are already in flight and
   are the biggest exact compute items (≈1.4 s + 0.65 s).
20. **[EXACT] Overlap the last chunk's tail with decode warm-up** (drafter capture, first verify encode).

## D. Disk floor for paste5k (6.0 s from 46.3 GB)
21. **[EXACT] Read each expert once per layer for the whole prompt** at 5k–8k. The residual streams are 40 KB/token,
   so 8k = 328 MB, which fits the +500 MB cap. 16k does not fit (see #27).
22. **[EXACT] Use the decode arena's resident experts first while the reads stream.** Order the GEMMs as
   resident-first, then by arrival. *Kill:* trace-replay the stall time.
23. **[EXACT] Before a long paste, evict nothing useful.** Let prefill read around the arena's hot set, so decode
   afterwards starts warm (this fixes the −6.9-point first-64 gap from the prefill side).

## E. Needs a waiver
24. **[WAIVER: quality judgment] One level of Strassen-Winograd on the largest dense GEMMs** (attn_qkv, ssm_out).
   This uses −12.5% multiplies on those GEMMs, but the error bound is slightly worse. It would be a one-time
   reference shift, like the one approved for split-invariance.
25. **[WAIVER: Cached Files] Reclaimable page cache keeps a paste's experts**, so a follow-up on the same document
   avoids most of the 46 GB re-read.
26. **[WAIVER: memory] Raise the cap from +500 MB to +1 GB only while prefill runs.** It is released at Enter+1.
27. **[WAIVER: memory] Single group at 16k** (655 MB of residual). The reads drop from about 138 GB to 46 GB.
28. **[WAIVER: <2k rule] Apply #1/#2/#8 below 2048 tokens too.** They are exact, but the rule freezes short prompts.
29. **[WAIVER: one-time shift] Fixed split-K everywhere**, which unlocks chunk-size freedom for #9/#10 at any cut.
30. **[EXACT, decides order] Measure the gap to the floor first.** Run per-layer GPU + SSD + CPU on one timeline for
   paste5k/8k/16k (Profiling M1). Rank #1–#23 by the seconds they can actually remove.
