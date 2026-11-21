All facts below are for the shipped 10.7 GB config (`EXPM=4950M`, shared pool, page-cache flags on) unless tagged `@15GB`. The 12.19 tok/s anchor is the median of the four `tg4` turns in `t9/tenGB/BASE_1` (12.16/12.22/12.87/11.56), not a different run.

| fact | value | label | source path:line |
|---|---|---|---|
| Idle `phys_footprint`, T1-lelder run (the source of "10.43") | 10,428,338,568 B = 10.428 GB | MEASURED | spec/ideas-25tps/69-ten-gb-no-loss/evidence/t3/pcache/pc4950_1/result.json:525 |
| Idle / steady / peak footprint, **shipped 12.19 run** | 10,599,453,088 / 10,703,360,488 / 11,612,098,568 B = 10.599 / 10.703 / 11.612 GB | MEASURED | .../evidence/t9/tenGB/BASE_1/result.json:387,6379,6378 |
| Peak footprint, T1-ledger run (source of "11.48") | 11,479,224,376 B = 11.479 GB | MEASURED | .../evidence/t3/pcache/pc4950_1/result.json:7852 |
| Expert arena — **MOVABLE** (it is a cache: misses reread SSD, output unchanged; speed cost is large, 53% hit at 2362 slots; floor 4711 MiB, ~27 MiB below current) | 4,968,955,904 B = 4738.8 MiB, 2362 slots, 2.006 MiB/slot | MEASURED | .../t9/tenGB/BASE_1/result.json:555,557; 69/implementation_notes.md:23,25,130 |
| Expert staging — **FIXED** (needed: shrinking forces >4-verify-row cycles into two SSD rounds) | 220,200,960 B = 210 MiB | MEASURED | .../t9/tenGB/BASE_1/result.json:556; 48/implementation_notes.md:7 |
| `memory_actual.current` (Metal allocations, idle) | 10,197,991,424 B (t9) / 10,078,617,600 B (pc4950) | MEASURED | .../t9/tenGB/BASE_1/result.json:491; pc4950_1/result.json:616 |
| Non-arena footprint = idle fp − arena (4.83/5.46 GB across the sweep is this quantity) | 5,459,382,664 B = 5.459 GB (pc4950) / 5.630 GB (t9) | DERIVED | 69/implementation_notes.md:54; above JSONs |
| Other Metal (current − arena − staging): dense+draft+state+KV+scratch | 4,889,460,736 B = 4.889 GB (pc4950) / 5.009 GB (t9) | DERIVED | above JSONs |
| Non-Metal residual (footprint − Metal current: host heap, driver, page tables) | 349,720,968 B = 0.350 GB (pc4950) / 0.401 GB (t9) | DERIVED | above JSONs |
| Peak−idle delta; Metal portion of it | +1.05 GB (pc4950), +1.01 GB (t9); Metal peak +0.547 GB | DERIVED | above JSONs (:492, :617) |
| Dense target weights, **FIXED** (all tensors needed every token), total @15GB | 3,622,797,312 B = 3.623 GB | DERIVED | splash-memory-trim-r9/evidence/t1_breakdown.tsv (1284 rows) |
|  — attention incl. `hc_attn_*` Q8_0 + indexer @15GB | 1,920,178,592 B = 1.920 GB | DERIVED | same TSV, `attn_*`+`indexer` rows |
|  — GDN/SSM `ssm_*` @15GB | 468,201,600 B = 0.468 GB | DERIVED | same TSV |
|  — hyper-connection FFN `hc_ffn_*` Q8_0 @15GB (4 groups × 167.1 MB across 48 layers = 668 MB, not 167 MB/layer) | 351,068,160 B = 0.351 GB | DERIVED | same TSV; r9/implementation_notes.md:38 |
|  — embeddings/lm_head: only `output.weight` Q6_K resident; `token_embd` streamed (banked 287 MiB) @15GB | 526,438,400 B = 0.526 GB | MEASURED | same TSV:2; 34/implementation_notes.md:15-17 |
|  — shared expert `ffn_down_shexp` @15GB | 146,360,320 B = 0.146 GB | DERIVED | same TSV; r9/implementation_notes.md:47 |
|  — router `ffn_gate_inp` BF16 @15GB | 125,829,120 B = 0.126 GB | DERIVED | same TSV; r9/implementation_notes.md:41 |
|  — PLE (small) @15GB; 26.8 GiB PLE table is **not** resident (`--ple-memory 24 MiB`) | 66,334,720 B = 0.066 GB | DERIVED | same TSV; 24/implementation_notes.md:8 |
| Draft weights — **MOVABLE** (draft-only: int8 codebook −125 MB / af4g64 −190 MB, greedy-identical; gate rejected, not deployed) | 523,436,032 B = 0.523 GB | MEASURED | .../t9/tenGB/BASE_1/result.json:422; 34/implementation_notes.md:23-25 |
| KV at idle — **FIXED for context**: extent 108,527,616 B; 11.287 GB `kv_capacity` is a *budget cap*, not resident | 0.109 GB resident vs 11.287 GB cap | MEASURED | .../t9/tenGB/BASE_1/result.json:825,456 |
| Lane state — **FIXED** (double-buffered GDN parity for rollback + draft ring); single decode lane | state 276,496,384 B = 0.276 GB; `decodeLaneCount()→1` | MEASURED | .../t9/tenGB/BASE_1/result.json:424,839; wt-59-t4i/runtime/model/RuntimeArenas.hpp:40-46 |
| State write staging — **MOVABLE only by dropping the SSD state-cache tier** (`--max-cache-disk 0`, −133 MB footprint, feature loss) | 118,751,232 B = 0.119 GB | MEASURED | .../t9/tenGB/BASE_1/result.json:431; 48/implementation_notes.md:11 |
| Prefill scratch — **MOVABLE / PEAK-only**: budget 788.8 MB but per-command, freed after prefill; cutting to 318.4 MB moved steady fp only 10.69→10.65 GB (noise) | 788,807,680 B = 0.789 GB budget | MEASURED | .../t9/tenGB/BASE_1/result.json:425; 72/implementation_notes.md:129-133 |
| Shared decode + decode scratch — **FIXED** | 90,430,472 + 14,467,072 B ≈ 0.104 GB | MEASURED | .../t9/tenGB/BASE_1/result.json:426; r9/implementation_notes.md:53 |
| Pipeline + runtime-overhead **budget reserves**, not confirmed live allocations (plan items) | 268,435,456 + 536,870,912 B = 0.805 GB | MEASURED | .../t9/tenGB/BASE_1/result.json:427-428 |
| Plan `target_weights` = arena + dense; `ExpertDecodeBudget` overrides are **absolute bytes** (`SPLASH_EXPERT_DECODE_BYTES` not an increment) | 9,064,894,736 B = 9.065 GB | MEASURED/DERIVED | .../t9/tenGB/BASE_1/result.json:421; wt-59-t4i/runtime/model/ExpertDecodeBudget.hpp:48-62; 72/implementation_notes.md:134 |

Notes (conflicts / NOT FOUND):
1. The assignment's "10.43 idle / 10.7 steady / 11.48 peak" mixes two runs: 10.43 & 11.48 are `pc4950_1`, 10.7 steady is `t9 BASE_1` (whose own idle/peak are 10.60/11.61 GB). I give all four numbers explicitly rather than merging them.
2. Reconciliation closes exactly: arena 4.969 + staging 0.220 + other-Metal 4.889 + non-Metal 0.350 = 10.428 GB idle (pc4950); with t9's 5.009/0.401 it sums to 10.599 GB.
3. Cross-check: r9's independently measured non-arena Metal at @15GB = 3.623 (dense) + 0.523 (draft) + 0.598 (state/scratch) + 0.109 (KV) = 4.852 GB, within 37 MB of the pc4950-derived 4.889 GB — supports the decomposition despite different binaries.
4. Conflict: 24-audit "dense 4.43 GiB" (GGUF as-stored, hc as BF16, `embed/lm_head` 0.81 GB incl. streamed token_embd) vs r9 resident 3.623 GB (hc converted to Q8_0 at load, token_embd not resident). Both are right for their measurement point; use r9 for the decode ledger.
5. `@15GB` dense groups are arena-size-invariant (same tensors, different expert arena); no per-image breakdown exists at 10.7 GB — `memory_breakdown` key is absent from all `t9` results, so tagging them DERIVED from the @15GB TSV.
6. r9's prose table line "167116800 each | 48" reads as per-layer; the TSV shows it is the per-*group* total across 48 layers (3,481,600 B/layer). Trust the TSV.
7. NOT FOUND: a direct per-component attribution of the ~0.35–0.40 GB non-Metal residual. Spec 48 found ~173 MB "Malloc Large" + ~102 MB unmapped graphics unattributed @15GB; not re-measured at 10.7 GB.
8. `experts/staging` 210 MiB is stable across every config measured (r9 T1 @15GB, t9 @10.7 GB) despite `SPLASH_EXPERT_STAGING_LANES=1` — the "4-lane staging" premise is stale (r9/implementation_notes.md:25).
9. `kv_spill` block cache, index and history-stream staging are all zero bytes at idle in the shipped config — KV spill is not part of the 10.7 GB steady footprint (t9 status_idle fields).
10. Dead-list check: arena cut (69 sweep), lane cut (72 D05), reserve/lane-state trim (D04, never run), prefill-scratch trim+lend (72 D06 KILL), draft-codebook quant (34 C2 / r9 R2, exact but below gate), state-staging removal (48 C, needs feature waiver) — no untried output-safe shrink of a FIXED component was found.
