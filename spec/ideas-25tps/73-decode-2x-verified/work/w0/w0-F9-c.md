## F9 — Offline datasets (read-only extraction; every number re-verified against source)

### D1 — `routes.jsonl`, spec 69 t3 oracle (the main cache-trace dataset)
| fact | value | label | source path:line / command |
|---|---|---|---|
| path | `spec/ideas-25tps/69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl` | MEASURED | `stat` |
| size | 81,850,844 B (78.0 MiB) | MEASURED | `stat -f %z` |
| lines | 28,418 = 1 `begin` + 28,416 `routes` + 1 `end` | MEASURED | `wc -l` + json-parse script |
| `begin` | version 1, pid 32335, `limit_bytes` 2,147,483,648 | MEASURED | line 1 |
| `end` | routes 28,416, dropped 0, truncated false | MEASURED | last line |
| shape | 592 decode cycles × 48 blocks; exactly 592 records per block | DERIVED (28,416/48; verified min=max=592) | json-parse script |
| config | shipped 10.7 GB: EXPM 4950M, 2362 slots / 4738 MiB, shared pool 8 readers, packed experts, `--verify-rows auto`, SSD cache off, oracle `prefetch=0 all=0 evict=1` | MEASURED | `oracle49_1/server.log:7-15`; `result.json` `"expert_memory":"4950M"` |
| per-record keys (27) | type, number, block, timestamp_ns, phase, rows, tile_rows, experts, top_k, hidden, expert_intermediate, dominant_format, register_formats, router_tile, expert_tile, shared_slices, policy, column_tiles, formats, verify_rows, selected, inverse, row_contexts, weight_bits, tiles, live_grouped_routes, pipelines | MEASURED | json-parse script |
| constants (all 28,416) | phase=decode, rows=8, tile_rows=8, experts=512, top_k=10, hidden=2560, expert_intermediate=640, dominant_format=12, shared_slices=1, policy=staged, router_tile=0, expert_tile=8, column_tiles=0, register_formats=false | MEASURED | json-parse script |
| `selected` | len 88 = 8 rows × 11 slots; each row = 10 routed-expert ids followed by **512**; 512 sits at slots 10,21,…,87 in 28,416/28,416 records | MEASURED | json-parse script |
| what 512 means | SHARED expert sentinel (ids 0–511 are the routed experts); "always resident, not an arena-slot consumer" — so it is a marker, not a 513th routed expert | MEASURED (definition) | `bench/analyze_routes.py:15` |
| `inverse` | len 88; valid count = 10·verify_rows + 8; 0xFFFFFFFF marks routed slots of non-verified rows (shared slots stay valid). Counts: vr=1→18 (3,840 rec), 2→28 (11,568), 3→38 (5,808), 4→48 (2,400), 5→58 (1,776), 6→68 (1,056), 7→78 (672), 8→88 (1,296) | MEASURED | json-parse script |
| verify_rows by cycle | 1:80, 2:241, 3:121, 4:50, 5:37, 6:22, 7:14, 8:27 cycles (sum 592; constant within a cycle) | DERIVED | counts above ÷48 |
| key space | 19,785 distinct `(block, expert)` pairs (48 blocks, ~412 each); all 512 expert ids appear; per-record union of routed experts = 15–79 (mode 39–44) | MEASURED/DERIVED | json-parse script; cf. `implementation_notes.md:172-176` |
| `formats` | 6-int array; 37 distinct tuples; leading value ∈ {1,7,9,12}, 5th ∈ {2,43}; used for per-format byte accounting | MEASURED | json-parse script |
| `row_contexts` | 8 × [u64,0,0,row_id]; u64 = 2⁶⁴−111 for rows 1–8, 2⁶⁴−122 for rows 72–79 (request/context ids) | MEASURED | json-parse script |
| `weight_bits`, `tiles`, `live_grouped_routes`, `pipelines` | 88 float32 bit patterns; `[expert_id,count]` list ending `[512,8]`; 88 index perms; kernel names (e.g. `moe_expert_gguf_m8_gate_up_mixed`) | MEASURED | json-parse script |

**Answers:** cache hit % under any policy keyed `(block,expert)` (LRU/Belady sims already built: `bench/analyze_routes.py:61-120`, `sim_policy.py`, `sim_hybrid.py`); row-expert union and sibling overlap across the 8 verify rows; format mix/byte-per-expert; expert popularity skew; lookahead/prefetch timing via `timestamp_ns`; verify-width effect on which slots are read (via `inverse`).

### D2 — `~/.kaplumba/data/draft-proofreader/` (spec 68; multi-candidate dataset)
| fact | value | label | source path:line / command |
|---|---|---|---|
| files / bytes | `chunk-00000.bin` 162,397,064 B; `draft_reference.bin` 4,302,120 B; `proofreader_probe.pt` 5,622,308 B; `index.json` 1,180 B | MEASURED | `stat -f %z` |
| chunk size check | 64 + 6,275 × 25,880 = 162,397,064 (exact) | DERIVED | `index.json:13-19,32`; `stat` |
| draft size check | 64 + 3,154 × 1,364 = 4,302,120 (exact) | DERIVED | `index.json:25,29`; `stat` |
| chunk format | magic SPDF; header 64 B; per record: req_id u64, pos u64, tok_id u32, stage u16, res u16 (24 B) + 5 layers [5,15,25,35,45] × 2560 bf16 features (25,600 B) + 32 top-k token ids (128 B) + 32 top-k probabilities (128 B) = 25,880 B; probs are verifier post-filter p | MEASURED | `index.json:5-13`; `verify_dump.py:14-17,52,71,81-82` |
| cycles/tokens | 6,275 committed decode tokens (all decode, 0 prefill), 3,154 drafter cycles, 19 requests, 3 domains | MEASURED | `index.json:15-18,29`; `68-draft-proofreader/tasks.md:2`; `t3-report.md:21` |
| draft format | magic SPDR; header 64 B; per cycle req_id u64, anchor_pos u64, cand_cnt u32=112, then 7 positions × 16 candidates of (token id, raw logit, q) @12 B = 1,364 B | MEASURED | `verify_dump.py:123-145`; hexdump of first 128 B; `index.json:21-29` |
| config recorded at | **not** shipped config: `--expert-memory 9200M`, `--ple-memory 25165824`, sampled preset, overlap execution, packed experts, `SPLASH_VERIFY_ADAPTIVE_SAMPLED=1`, SSD_READERS=8 / AHEAD_READERS=4, lrfu | MEASURED | `68-draft-proofreader/tools/collect.py:28-48,166-167` |
| acceptance by position | α₁=69.91%, α₂=58.87%, α₃=56.86%, α₄=58.22%, α₅=67.54%, α₆=60.92%, α₇=64.16%; rejected token in top-16 65.7–86.0% | MEASURED | `t3-report.md:33-39,43` |
| oracle bounds (full 3,154) | top-8 τ=3.641@W5 → 21.15 tok/s, τ=4.234@W8 → 17.79; top-16 τ=3.901@W5 → 22.67; full-oracle τ=7.945@W8 | DERIVED | `t3-report.md:66-68` |
| probe | `proofreader_probe.pt`, 1,403,810 params, held-out 16.64 tok/s vs as-is 16.81 → NO-GO | MEASURED/DERIVED | `t3-report.md:86,109-110,154-159` |

**Answers:** τ under multi-candidate / verify-width sweeps W=2,3,5,8; oracle-vs-learned proofreader ceiling; conditional per-position acceptance; rejection distribution and entropy from raw logits + q; no-GPU reranking experiments (spec 70 T7 `multicand_bound.py` reads this).

### D3 — `cycles.jsonl` (splash-exactness-recheck)
| fact | value | label | source path:line / command |
|---|---|---|---|
| files | `evidence/T/cycles.jsonl` 4,562,858 B / 4,054 cycles; `evidence/auto/cycles.jsonl` 2,417,207 B / 1,743 cycles; `evidence/T2/cycles.jsonl` 121 B / 0 cycles | MEASURED | `wc -l`, `stat`, json-parse |
| format | `begin`{type,version=2,pid,limit_bytes=268435456}; `cycle`{…}; `end` | MEASURED | file lines 1–2 |
| `cycle` fields (35) | type, request, cycle, position, moe_cycle, rng_counter, restored_tokens, prompt_tokens, generated_before, request_flags, token_budget_before, maximum_retained, verified, retained, accepted, end_drafts, constrained, command_wall_ns, gpu_command_span_ns(+valid), host_wait_ns(+valid), host_spin_gpu_ns(+valid), seed, top_k, temperature_bits, top_p_bits, min_p_bits, presence_bits, frequency_bits, repetition_bits, history_before_first_cycle, input, proposals, candidates, output, uniform_bits, proposal_probability_bits | MEASURED | json-parse script |
| τ helper numbers | `auto`: mean verified 2.847, retained 2.448, accepted 2.255 per cycle (retained 4,266 / 1,743); `T` (target-only): verified=retained=1.000, accepted=0 | DERIVED | json-parse script |
| config recorded at | **not** shipped config: 4,385 slots / 8,989 MiB arena (vs 2362/4738 MiB), `--verify-rows auto`, SSD KV cache on (up to 19.7 GiB) | MEASURED | `evidence/T/server.log:9-13`; `evidence/runs.jsonl` |

**Answers:** per-cycle τ and acceptance (`verified`/`retained`/`accepted`), speculation candidate lists, sampling state (seed, temp/top-p/min-p bits), GPU/host timing split, exactness across verify-width arms — but at a non-shipped arena size.

### D4 — spec 17 simulator trace (evidence survives, raw file gone)
| fact | value | label | source path:line |
|---|---|---|---|
| source trace | `~/.kaplumba/scratch/deep-oracle/trace-b0/routes.jsonl` — **NOT FOUND on disk** (`stat` failed); historically 105 MB, 40,560 route records, 468 decode cycles, 4 request ids, `verify_rows=[3]` constant | MEASURED (current) / historic | `17-cache-policy-simulator/implementation_notes.md:5-8,12` |
| surviving evidence | `evidence/results-93.tsv` (899 B), `sensitivity-and-sabotage.txt`, `run1-raw-stderr-stdout.txt` | MEASURED | `stat`, `cat` |
| results @93 slots/layer | LRU 75.0% (layer) / 76.2% (global); Belady 87.6% / 89.0%; LFU 53.5/54.2%; hot-pin23 67.5/68.7%; MB/decode-cycle 1127.4/1073.7 | MEASURED | `results-93.tsv:3-14` |
| replay command | `ruby tools/sim17.rb <trace> 93`, ~5 min; Sabotage: inverted Belady → 0.03% | MEASURED | `implementation_notes.md:32-38,26` |

**Answers:** Belady ceiling at a fixed arena, policy ranking (LFU/hot-pin lose 7–20 pts), +3-slots sensitivity (+0.9 pt) — but at 93 slots/layer, not 2362 globally.

### D5 — predictor/prefetch pairs (`splash-iq3-expert-prefetch-50tps/.../pairs.jsonl`)
| fact | value | label | source path:line / command |
|---|---|---|---|
| size / records | 23,967,666 B; 517 `pair` records, 4,136 rows, 11 decode cycles + 2 warmup; sha256 c0766a76… | MEASURED | `join-report.json:1`; `stat`; json-parse |
| fields | pair: type, schema=1, number, producer_block, demand_block, feature_timestamp_ns, demand_timestamp_ns, experts=512, top_k=10, verify_rows=[8], rows[]; row: request_id, cycle, lane, logical_position, active, score_bits[512 f32 bit patterns], labels[] | MEASURED | first line; `test/iq3_cold_byte_transfer_test.rb:22-29` |
| config | 86 slots per pool (not shipped), replayed against a 1,603,595-event slot trace | MEASURED | `t4-predictor-cache-heldout-20261102/report.md:10,43` |
| resulting numbers | row-wise top-10: 61.53% known-miss byte recall, 54.75% conditional byte precision; Belady capacity proxy at 86 slots reduces 13.261 GB → 6.848 GB | MEASURED (trace-derived) | same report:15,43 |

**Answers:** can one block's router scores predict the next block's experts (prefetch hit@k, lead time from the two timestamps); Belady capacity sensitivity — but at 86 slots/pool.

### D6–D8 — other saved datasets (smaller / narrower)
| dataset | path, size, format | config | questions it answers | label/source |
|---|---|---|---|---|
| 58 route-trace | `ideas-25tps/58-prefill-800-exact/evidence/p2-r9b/route-trace.jsonl`, 425,825 B, 144 `routes` (= 3 cycles), same schema as D1 but `dominant_format=2` | 256 MiB trace limit, verify_rows 2 (96 rec) / 3 (48 rec) | early cross-format route comparison; too small for policy fitting | MEASURED (`wc -l`, json-parse) |
| SSD samples | `splash-iq3-read-ahead-42-47tps/evidence/ssd-attribution-20261103/disk-samples.jsonl`, 148,122 B; header has device `APPLE SSD AP0512Z`, system-wide Bytes(Read), `process_attribution:false` | prior SSD config | read volume/ceilings, not per-expert attribution | MEASURED (`head -1`, `stat`) |
| decode-cycle traces (t73e/t73f/t6r1 etc.) + `tokens.jsonl`/`topk.jsonl` in `splash-iq3-expert-prefetch-50tps/` and `splash-moe-nonmma-decode/evidence/ident/` | 58–190 KB each; `cycle`/`token`/`topk` jsonl | prior prefetch configs | service-deadline/drain replay, greedy-identical checks, top-k stability | MEASURED (`find`, `stat`, `head`) |

**Notes / caveats (≤10 lines):**
1. Only D1 is at the shipped 10.7 GB config; D2 (9200M), D3 (8989 MiB arena), D5 (86 slots/pool), D4 (93 slots/layer) must be labelled `@other-config` in FACTS; mixing their hit rates with 12.19 tok/s numbers is invalid.
2. The 512 in `selected` is conclusively the shared-expert sentinel (`analyze_routes.py:15`), not a routed expert; any cache simulation must drop it and key on `(block, expert)` (`implementation_notes.md:172-176`) or it falsely reports 100% hits.
3. D1 `verify_rows` is a per-cycle constant (1–8); `inverse` valid-count = 10·vr+8 shows the 8 shared slots are always read even when only 1 row is verified — directly relevant to "what is wasted on rejected rows".
4. D1 has no committed-token count; τ must come from D2/D3 or live `/status`, not from `verify_rows`.
5. spec 17's raw trace is gone from disk; only its TSV/notes survive — re-running that simulator needs a fresh capture.
6. `formats` and `weight_bits` are captured but no analysis script in-repo interprets `weight_bits`; treat as uninterpreted float32 bit patterns.
7. D5's byte recall/precision are proxy replay numbers, explicitly "not SSD traffic or a prediction of throughput" (`report.md:15`).
8. No file under `~/.kaplumba/data` other than draft-proofreader exists; no `cycles.jsonl` under the shipped `splash-chat` config was found.
