# 71 — shared agent instructions + 60 idea assignments

## COMMON RULES (apply to every agent)
You are a READ-ONLY idea-evaluation agent. You were given exactly one idea ID below (e.g. D01, P30).
- Do NOT edit, create, or commit any file. Do NOT run shell commands, builds, model loads, GPU/SSD/
  powermetrics tests. No new/external hardware. No increase to the ~10.7 GB memory budget, no KV
  quantisation, no quality loss, no Python in engine code.
- Read only. Use file reads / grep / glob to inspect code and offline data. Then return your report as
  your FINAL RESPONSE (the harness collects it). Do not write reports to disk.
- Engine source (C++/ObjC++/Metal, the code spec 70 targets): `~/.kaplumba/dev/splash-exact`
  (alias `~/.kaplumba/dev/wt-stack`). Rust engine (secondary): `~/coding/kaplumba/crates/`.
  Offline data: `~/.kaplumba/data/draft-proofreader/`, and `spec/ideas-25tps/*/evidence/` under the repo.
  Full idea list + prior negatives: `.../70-sixteen-at-10gb/ideas/{SIXTY,LOG,PREFILL_LOG,EXTREME_LOG,SHORTLIST}.md`.
- Your job: attempt your idea's stated "kill test" using ONLY read-only code/data inspection and
  offline arithmetic. If the kill test truly needs a live GPU/model/powermetrics run, do NOT run it —
  report `NEEDS-LIVE` with the exact command that would settle it. Never claim a measurement you did not make.
- Do not re-propose an idea already killed in the idea LOGs / SHORTLIST / specs 67/69. If your idea
  duplicates one, say so and KILL it.
- Cite evidence as `path:line` with a short quoted snippet. Stale line numbers without a snippet don't count.

## REPORT FORMAT (return exactly this, filling each field)
```
IDEA <your ID>: <one-line restatement>
TAG: EXACT | WAIVER:<rule>
VERDICT: KILL | SURVIVES-NEEDS-LIVE | WAIVER-REQUIRED
EVIDENCE: <path:line citations + snippets; file/data facts>
KILL TEST: <what you checked offline and the result; or "NEEDS-LIVE: <exact command>">
PAYOFF/COST: <MEASURED | DERIVED | GUESS — short rationale, and which metric: TTFT/tg/s/pp/s/memory>
```

---

# DECODE IDEAS (from SIXTY.md, decode 1–30)

## D01 — Lossless BF16 exponent coding (DFloat11-style)
[EXACT] Lossless BF16 exponent coding for 1.45 GB of BF16 dense (HC 1.26 GB + router + indexer + ple_key).
BF16 exponents usually carry ~2.6 bits of entropy out of 8, so expect ~30% smaller (≈0.45 GB to the arena).
The GEMV kernel decodes them; weights stay bit-identical.
Kill: first confirm the engine keeps these as BF16 rather than requantising them (Qwen4Exp loader). Then
compute an offline Huffman size of the real tensors' exponents. Kill if it saves less than 20%.

## D02 — Drafter shares the target's embedding/LM head
[EXACT] DFlash normally reuses the target's embedding/LM head. If the 0.523 GB drafter holds its own copy,
that wastes up to ~0.3 GB. Output stays exact, because only q changes.
Kill: byte/shape-compare the drafter tensors with token_embd/output.weight.

## D03 — Lower-bit drafter (4/3-bit)
[EXACT] The drafter's precision changes only acceptance, never the output. Give the freed bytes to the arena.
Kill: use the spec-68 dataset on the CPU: τ with fake-quantised drafter logits vs bytes freed. Keep only if
(hit gain) outweighs (τ loss).

## D04 — Shrink runtime reserve + lane state to high-water mark
[EXACT] Shrink runtime reserve (0.537 GB) and lane state (0.276 GB) to their real peaks and move the rest to
the arena. Kill: log Metal allocation high-water over a 3-turn chat. Kill if slack is under 150 MB.

## D05 — Use only the lanes that are used
[EXACT] splash-chat keeps 4 lanes. A single user may need 1–2. Each unused lane goes to slots.
Kill: count live lanes per turn in existing /status traces.

## D06 — Right-size prefill scratch, lend the gap
[EXACT] Right-size prefill scratch (VERIFIED −517 MiB peak), then lend the remaining shared prefill arena to
the cache during decode. Resting footprint stays ≤ today because the peak dropped first.
Kill: memory_plan arithmetic must show resting ≤ 10.70 GB.

## D07 — Arena/page-cache exclusive victim cache
[EXACT] ~1.9 GB of Cached Files can duplicate experts already in the arena. Read arena-bound experts with
F_NOCACHE; on eviction F_RDADVISE the victim so it lands in the page cache. Effective capacity +1.9 GB.
Kill: use mincore() to count arena∩page-cache overlap on a live run. Kill if overlap is under 300 MB.

## D08 — Admit only experts to the page cache
[EXACT] Check what fills Cached Files today: PLE table pages, token_embd stream, GGUF dense pages, KV spill.
Keep only experts there. Kill: a per-file mincore census after a chat run. Kill if experts are already ≥90% of it.

## D09 — Byte-weighted eviction across quant layouts
[EXACT] Experts range 1.9 MB (IQ2_S) to 2.3 MB (IQ3_S). Rank by expected hits per byte, not per slot.
Kill: replay routes.jsonl with real sizes and require at least +3 byte-hit points.

## D10 — Cache per projection (down only for half-hot)
[EXACT] Hold only the down part (45% of bytes) for "half-hot" experts. Finer knapsack fit; a miss then reads
only gate+up, so the wait is shorter. Kill: sim with projection-sized units vs whole experts at the same bytes.

## D11 — Resident one-pass proofreader
[EXACT] Run one target forward over the whole DFlash block using only resident experts: 0 disk bytes, one
pass not 8. It picks the candidate to verify at each position. Acceptance uses transformed q', so output stays
exact. Cheap form of spec-70 self-drafter.
Kill: GPU-probe the time of a resident-only 8-row forward. Kill if over 25 ms, or τ gains less than 1.3× on
300 tokens.

## D12 — Training-free layer-skip self-draft in GPU idle time
[EXACT] The GPU sits idle ~75% of each ~160 ms cycle, waiting on SSD. Use that time to draft the next block
for the most likely outcome (PEARL-style "post-verify").
Kill: measure GPU idle ms per cycle and the acceptance of a 50%-layer resident draft.

## D13 — Abort rows mid-forward by actual miss cost
[EXACT] After each layer's router, drop trailing verify rows whose new misses cost more than their survival
value. Differs from rejected cost-min W (1.55%), which decides before the cycle.
Kill: replay the slot trace + T7 τ data, comparing bytes saved with τ lost.

## D14 — Overlap-biased proposal q̃
[EXACT] (spec 32 V2, still OPEN, never killed.) Reweight drafter candidates toward tokens that reuse the
cycle's expert union. Verifier uses q̃, so output stays exact. Upper bound: 87% of draft-only misses.
Kill: live capture of candidate logits, then offline τ vs bytes.

## D15 — Sibling branches under a byte budget, pruned per layer
[EXACT] A branch is optional; drop it at the first layer where its new misses exceed the budget. Not the same
as free-riders (zero budget). Kill: offline union-of-experts per layer for main+sibling rows.

## D16 — N-gram rows only where DFlash agrees
[EXACT] For code and summaries: add prompt-lookup rows to the tree only when they match DFlash top-2. Free
acceptance on copy-heavy replies, ~0 cost on chat. Kill: offline on code/summary dumps.

## D17 — Draft next block during last layers' disk waits
[EXACT] Assume full acceptance while layers 40–47 wait. If the assumption holds, the next cycle starts at
once. Kill: compute P(all accepted) from the T7 data. Kill if under 25%.

## D18 — Check which cores the reader threads run on
[EXACT] If readers run on E-cores, reads complete late. agy shells run at nice 5, which puts them on E-cores.
Kill: run ps -M / powermetrics during a live decode, then set QOS_USER_INTERACTIVE.

## D19 — Re-measure the SSD ceiling now
[EXACT] Disk free space, file layout and QoS differ from earlier runs; notes conflict (4.8 vs 6.94 GB/s).
Bucket C exists only if the true ceiling is ≥25% above 5.5 GB/s.

## D20 — Bundle shortlisted VERIFIED small items, A/B once
[EXACT] Bundle = generation-stamp prepare(), R-row sampling, GDN phase-B row bound. Expect +2–5%; cheap and
already proven exact.

## D21 — Expert L2 in reclaimable page cache
[WAIVER: Cached Files] macOS drops clean file pages first under memory pressure, so this cache cannot freeze
the Mac like app memory can. Measured: +1.7 tok/s from first step; hit rate 51%→~75% with ~+4 GB (~1.6×).

## D22 — Memory-pressure-elastic arena
[WAIVER: memory] Grow the arena when free RAM is above N GB; shrink immediately on a
DISPATCH_SOURCE_TYPE_MEMORYPRESSURE warning. 15 tok/s when idle, 10.7 GB otherwise.

## D23 — Measure I1 (lend +0.8 GB prefill scratch during decode)
[WAIVER: approved for measuring only] Expect +8–10%.

## D24 — Bytes-aware drafter fine-tune
[WAIVER: drafter retrain] The loss weights each token by the disk bytes its acceptance saves, not only by its
probability.

## D25 — Drafter routing head
[WAIVER: drafter retrain] An extra head on the drafter predicts the target's experts for each draft token,
feeding D14 and prefetch.

## D26 — Reach 4,464 slots by any mix of #1–#10 plus waivers
[WAIVER: memory] Spec 69 shows ~15.5 tok/s. Stacked with B (τ 1.95→2.6) gives ~20+.

## D27 — Persist the hot set across restarts
[WAIVER: Cached Files] Write LRFU scores + hot-set list to disk. After restart read hot set into page cache,
not app arena. TTFT after restart improves.

## D28 — Cost model to rank A vs B
[EXACT] Before building anything, fit tok/s = f(slots, τ, rows) from spec 69 T2 sweep plus T(W). Rank D01–D17
by predicted gain per day of work. Decides the order of everything else.

## D29 — Spend reclaimed bytes on miss-heavy layers
[EXACT] When giving slots from #1–#10, target layers with most misses. Static, from miss-per-layer histogram
(fold into D09's sim).

## D30 — PLE gather fully off the critical path
[EXACT] The n-gram hash depends only on tokens. Issue layer-1 PLE row reads as soon as draft tokens exist,
before the cycle starts. Kill: check whether spec 25 already does this. Kill if PLE wait is under 1 ms/cycle.

---

# PREFILL IDEAS (from SIXTY.md, prefill 1–30)

## P01 — Layer 47 keeps only K/V for non-final rows
[EXACT] Compute only K, V and indexer-key columns for non-final rows. Skip Q and gate columns, attention,
o_proj, FFN-side HC mix, shared expert (MoE part already done). ~−2% FLOPs.
Kill: FLOP count in the plan, plus a bitwise logits test.

## P02 — Skip QSA indexer queries below 2048
[EXACT] Below indexerTopBlocks×4 = 2048 tokens, QSA attends to every block, so scoring is dead work. Keys
still needed. Kill: grep whether the engine skips this already, then digest-compare.

## P03 — Persistent system-prompt/template KV + GDN snapshot on disk
[EXACT] Every new chat would skip that prefill. Kill: measure splash-chat's system-prompt token count.

## P04 — Persistent document cache across sessions
[EXACT] Hash chain of 2048-token blocks; store KV + GDN state checkpoints (~250 MB per 5k tokens). A re-pasted
file loads in ~40 ms instead of 11.8 s. Kill: hash-chain unit test (a one-token change truncates at its block).

## P05 — Save each chat's state at end of every turn
[EXACT] Reopening an old chat or restarting the server then costs ~0.1 s, not a full re-prefill.

## P06 — Edit/regenerate reuse up to divergence point
[EXACT] Add a GDN checkpoint every 256 tokens; recurrence blocks reuse past the last checkpoint.
Kill: read today's checkpoint spacing.

## P07 — Drafter context prefill off critical path
[EXACT] The drafter's context prefill does not affect output. Move it to CPU/ANE, lower precision, or run only
its last 2048 rows; only acceptance can change. Kill: draft-prefill GPU ms in paste5k op profile. Kill if
under 0.3 s.

## P08 — Fuse MoE combine into down epilogue in fixed slot order
[EXACT] Removes ~1 GB/layer of intermediate traffic (≈0.2 s). Kill: per-kernel bytes in the existing census.

## P09 — Start typeahead on first turn, at the paste
[EXACT] Prefill starts when text is pasted. Users need >10 s to type their question, so after Enter only the
question + template remain (≥33 rows, split-invariant).
Kill: read the web-harness/server trigger to see whether it fires on turn 1 and on paste.

## P10 — Prefill long paste while it is arriving/edited
[EXACT] Use 2048-row aligned chunks, so split-invariance holds.

## P11 — Pre-read experts at paste time
[EXACT] Use the layer-0 router on embeddings as a prior. Speculative only, so output untouched; warms the SSD
stream before Enter.

## P12 — Background-prefill attached file on attach
[EXACT] Prefill when the file is attached, not when the message is sent.

## P13 — Keep prefix cache through a model reload
[EXACT] Fold into P04/P05.

## P14 — Thermal/clock check
[EXACT] Log powermetrics GPU MHz and Low Power Mode during paste5k. If clocks drop 10–20%, that is free time
to recover. Kill: one run with powermetrics.

## P15 — Use every CPU matrix unit
[EXACT] Check the CPU split uses SME units of both P-clusters plus the E-cluster's.
Kill: microbench 1/2/3 threads pinned per cluster.

## P16 — CPU takes whole layers of dense projections
[EXACT] Whole layers of the next chunk's dense projections instead of column splits: one sync per layer, no
partial merge. Kill: model it from the S2 timings.

## P17 — E-cores do reads and repacks
[EXACT] E-cores do the reads/repacks so P-core SME units never stall.

## P18 — HC BF16 GEMMs at dense-tile rate
[EXACT] HC projections are 1.26 GFLOP/token (≈6 TFLOP per paste5k ≈ 0.8 s floor).
Kill: check where they sit in the op census and their achieved TFLOPS.

## P19 — Finish S1 + S3
[EXACT] S1 (MoE GEMM 4.94→7 TFLOPS) and S3 (compute from staging) are in flight; biggest exact compute items
(≈1.4 s + 0.65 s).

## P20 — Overlap last chunk tail with decode warm-up
[EXACT] Overlap with drafter capture and first verify encode.

## P21 — Read each expert once per layer for the whole prompt
[EXACT] At 5k–8k, residual streams are 40 KB/token so 8k = 328 MB, which fits the +500 MB cap. 16k does not
fit (see P27).

## P22 — Use decode arena's resident experts first
[EXACT] While reads stream, order GEMMs resident-first then by arrival. Kill: trace-replay the stall time.

## P23 — Before long paste, evict nothing useful
[EXACT] Let prefill read around the arena's hot set so decode afterwards starts warm (fixes the −6.9-point
first-64 gap from the prefill side).

## P24 — One-level Strassen-Winograd on largest dense GEMMs
[WAIVER: quality judgment] On attn_qkv, ssm_out: −12.5% multiplies but slightly worse error bound; a one-time
reference shift like the one approved for split-invariance.

## P25 — Reclaimable page cache keeps a paste's experts
[WAIVER: Cached Files] So a follow-up on the same document avoids most of the 46 GB re-read.

## P26 — Raise cap +500 MB → +1 GB only while prefill runs
[WAIVER: memory] Released at Enter+1.

## P27 — Single group at 16k
[WAIVER: memory] 655 MB of residual; reads drop from ~138 GB to 46 GB.

## P28 — Apply P01/P02/P08 below 2048 tokens too
[WAIVER: <2k rule] Exact, but the rule freezes short prompts.

## P29 — Fixed split-K everywhere
[WAIVER: one-time shift] Unlocks chunk-size freedom for P09/P10 at any cut.

## P30 — Measure the gap to the floor first (Profiling M1)
[EXACT, decides order] Run per-layer GPU + SSD + CPU on one timeline for paste5k/8k/16k. Rank P01–P23 by the
seconds they can actually remove.
