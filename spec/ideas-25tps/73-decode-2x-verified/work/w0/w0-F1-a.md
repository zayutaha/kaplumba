# F1 — Shipped config and the 12.19 measurement

Abbreviations used in the source column:
- `SC` = `/Users/zayaantaha/.kaplumba/bin/splash-chat`
- `R`  = `spec/ideas-25tps/69-ten-gb-no-loss/evidence/t9/tenGB/BASE_1/result.json` (values read via `jq`)
- `SL` = `spec/ideas-25tps/69-ten-gb-no-loss/evidence/t9/tenGB/BASE_1/server.log`
- `IN` = `spec/ideas-25tps/69-ten-gb-no-loss/implementation_notes.md`
- `FP` = `spec/ideas-25tps/69-ten-gb-no-loss/evidence/t9/tenGB/BASE_1/footprint-idle.txt`

All numbers below are read from files already on disk (no model loaded, no binary run).

## A. Shipped config — ENGINE_ENV, paths, CLI

| fact | value | label | source path:line |
|---|---|---|---|
| launcher | Python chat wrapper; starts engine via `lockf` then OpenAI-compatible API | MEASURED | SC:1-20 |
| python | `~/.kaplumba/splash-runtime/.venv/bin/python` | MEASURED | SC:17 |
| server package (PYTHONPATH/cwd) | `~/.kaplumba/dev/wt-stack`, `-m server.server` | MEASURED | SC:16,73 |
| binary run (`--binary`) | `~/.kaplumba/bin/stack/splash` (frozen copy of `wt-stack/build/splash` + metallibs) | MEASURED | SC:18,74 |
| binary on disk | 4,699,080 B, dated 20 Nov 14:02; md5 `9a8f96470f6dc1d03b3aae62656c0b0d` — byte-identical to `~/.kaplumba/dev/wt-59-t4i/build-wt-59-t4i/splash` (same md5) | MEASURED | shell `ls`/`md5 -q` (shown); matches IN:91 |
| shipped binary's source tree / commit | `/Users/zayaantaha/.kaplumba/dev/wt-59-t4i`, HEAD `dfcca31f5a0717bd2bdc5a33027d2091542550ef` (2026-11-20 08:26:47 +0530, "spec/expert-stream-all: update handover with fixed-row proof") | MEASURED | `git -C …/wt-59-t4i log -1` (shown) |
| model dir / id | `…/models/.selections/67b829a2f5d4acfe96c1a0de207fee7f56b1906c5ddd3c9ea6105e585c9808d3` / `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S` (model type `qwen4_exp`) | MEASURED | SC:19-20; SL:2-3 |
| ENGINE_ENV core | `SPLASH_FORCE_LOAD=1`, `SPLASH_EXPERT_EXECUTION=overlap`, `SPLASH_WEIGHT_NOCACHE=1`, `SPLASH_MOE_TILE=staged`, `SPLASH_EXPERT_STAGING_LANES=1`, `SPLASH_EXPERT_ISOLATE_BLOCKS=0`, `SPLASH_EXPERT_READ_AHEAD=baseline` | MEASURED | SC:26-28 |
| ENGINE_ENV packed/expert I/O | `SPLASH_EXPERT_PACKED=~/.kaplumba/models/splash-iq3-packed/experts`, `SPLASH_EXPERT_EARLY_AHEAD=1`, `SPLASH_EXPERT_PREFETCH_LIMIT=10`, `SPLASH_SSD_READERS=8`, `SPLASH_AHEAD_READERS=6`, `SPLASH_EXPERT_DEFER_AHEAD_WAIT=1`, `SPLASH_EXPERT_CACHE_POLICY=lrfu` | MEASURED | SC:29-32 |
| ENGINE_ENV page-cache flags | `SPLASH_EXPERT_READ_CACHE=1`, `SPLASH_WEIGHT_SELECTIVE_CACHE_BYTES=unbounded` (the +1.72 tok/s compiled into this binary) | MEASURED | SC:34-35; IN:94-96,113 |
| ENGINE_ENV sampling/verify | `SPLASH_DRAFT_MATCH_SAMPLER=1`, `SPLASH_VERIFY_ADAPTIVE_SAMPLED=1`, `SPLASH_KEEP_LANE=1`, `SPLASH_IDLE_REPLAY=1` | MEASURED | SC:37 |
| ENGINE_ENV lookahead | `SPLASH_LOOKAHEAD_PARTIAL=1`, `SPLASH_LOOKAHEAD_REUSE_DOWN=1` | MEASURED | SC:39 |
| ENGINE_ENV prefill/warmup | `SPLASH_PREFILL_SLOT_MARGIN=8`, `SPLASH_WARMUP_ALLOC_ONLY=1`, `SPLASH_SKIP_COMPOSITE_WARMUP=1` | MEASURED | SC:43-44 |
| typeahead-injected env (default ON) | `SPLASH_TYPEAHEAD=1`, `SPLASH_SPLIT_INVARIANT=1` | MEASURED | SC:69-72 |
| CLI flags (exact) | `PY -m server.server MODEL_DIR --model MODEL_ID --port <port> --binary BIN --expert-memory 4950M --ple-memory 25165824 --max-context <ctx=16384> --kv-format int8 --state-format fp32 --verify-rows auto`, run under `/usr/bin/lockf -k -t 0 LOCK` | MEASURED | SC:73-75,465 |
| sampling preset used for the measurement | `nothink` (recommended): temperature 0.7, top_p 0.8, top_k 20, min_p 0.0, presence_penalty 1.5, repetition_penalty 1.0; harness uses `PRESETS["nothink"]` and `enable_thinking=False` | MEASURED | SC:60-64; `bench/run69.py:162,165`; SL:18-28 ("effort none · enable_thinking false") |
| PLE streamed from file | `per_layer_token_embd.weight`: 27,465 MiB stays on SSD, row cache 63,608 rows in 23 MiB | MEASURED | SL:9 |
| token embedding streamed | 322 MiB on SSD, resident 35 MiB (row cache 8,192 rows, staging 10 MiB), banked 287 MiB | MEASURED | SL:10 |
| routed-expert arena | 2,362 slots for 24,576 experts (9%) in 4,738 MiB; shared SSD read pool 8 readers; packed 73,728 projections | MEASURED | SL:7,11 |

## B. The 12.19 tok/s measurement

| fact | value | label | source path:line |
|---|---|---|---|
| headline | **12.19 tok/s** = BASE arm, shared pool, EXPM 4950M, page-cache flags, ~2,362 slots, 10.7 GB steady | MEASURED (stated) / DERIVED (= median of 4 turn tgs, see below) | SC:40-41; IN:383-385 |
| where measured | `spec/ideas-25tps/69-ten-gb-no-loss/evidence/t9/tenGB/BASE_1/` (`result.json`, `server.log`, `footprint-idle.txt`); harness `bench/run69.py`, scenario selector `.scens=["tg4"]` | MEASURED | R (jq `.bin`,`.scens`); IN:383-385; `run69.py:4,341` |
| harness / scenario | `run69.py OUTDIR 2 --scen tg4`: 4-turn multi-turn chat ("tg4"), 384 output tokens/turn; sampled `nothink` preset | MEASURED | `run69.py:4,295,341,162`; SL:19-28 |
| per-turn tgs (BASE_1) | tg_turn1 12.16, turn2 12.22, turn3 12.87, turn4 11.56 (out 384/384/225/384) → median **12.19**, mean 12.20, range 11.56–12.87 (spread 1.31) | MEASURED (on disk) + DERIVED (median) | R (jq `.steps[].tgs`); SL:19,22,25,28 |
| reps | **1 rep per arm** in t9/tenGB (`BASE_1`, `TOK_1`); harness default is 2 but only `_1` dirs exist | MEASURED | `find …/t9` (shown) |
| rejected arm | TOK arm (`SPLASH_EXPERT_TOKEN_TABLE=3`) median **11.91** (turns 12.28/11.54/12.93/11.54), slower → rejected; `splash-chat` rewired to BASE | MEASURED + DERIVED | `…/TOK_1/result.json`; IN:384-386; SC:41 |
| footprint idle / steady / peak | 10.599 GB / 10.703 GB / 11.612 GB (decimal; `fp_idle` 10,599,453,088; `fp_steady` 10,703,360,488; `fp_peak` 11,612,098,568) | MEASURED | R (jq `.fp_idle/.fp_steady/.fp_peak`); FP "phys_footprint" |
| memory split at idle | IOAccelerator (GPU/Metal) 10,209,050,624 B dirty; Malloc Large 247,496,704 B; Malloc Small 93,093,888 B | MEASURED | FP |

## C. Per-token metrics of the BASE_1 (shipped) run — sum over 4 turns

Counts are MEASURED from `R` (jq, `status_delta`); ratios marked DERIVED are my arithmetic on those counts. Totals: 1,377 output tok, 670 decode batches, drafted 875 / accepted 704, routed 563,300 / read 270,591, read_bytes 650,761,175,040, source_bytes 692,015,448,064, decode_wall 112,714 ms, decode_cycle 113,371 ms, decode_gpu 112,523 ms.

| fact | value | label | source path:line |
|---|---|---|---|
| expert reads/token | 270,591 / 1,377 = **196.5** (turn1 only 191.2) | DERIVED | R (`streamed_experts.decode.read`, `.usage.completion_tokens`) |
| routed experts/token | 563,300 / 1,377 = 409.1 (matches IN:44 "412") | DERIVED | R (`streamed_experts.decode.routed`) |
| MB/token (expert read) | 650.76 GB / 1,377 = **472.6 MB/token** (turn1 461; spec-69 sweep 452 @9.5 tok/s — IN:23,41) | DERIVED | R (`streamed_experts.decode.read_bytes`) |
| source MB/token | 692.02 GB / 1,377 = 502.6 MB/token | DERIVED | R (`expert_cache_status.read_pipeline.source_read_bytes`) |
| hit % (experts) | (routed−read)/routed = **52.0%** (spec-69 table 51% — IN:23) | DERIVED | R (`streamed_experts.decode.routed/.read`) |
| hit % (streamed table rows) | 34,532 / 85,760 = 40.3% | DERIVED | R (`streamed_table.decode.hit_rows/.requested_rows`) |
| draft acceptance | accepted/drafted = 80.5% (turn1 `metrics.draft_acceptance_rate` 0.811) | DERIVED / MEASURED | R (`metrics.accepted_draft_tokens/.drafted_tokens`) |
| τ (committed tok/cycle) | **2.3–2.4 tok/cycle** (engine-reported per turn: 2.3, 2.4, 2.4, 2.4) | MEASURED | SL:19,22,25,28 |
| τ (counter cross-check) | out_tok / decode_batches = 1,377/670 = 2.06 — conflicts with 2.3–2.4 above; `scheduler.decode_batches` likely counts sub-stages, not commits. Prefer server.log figure. | DERIVED | R (`scheduler.decode_batches`) |
| cycle ms | decode_cycle_ms / batches = 113,371/670 = **169.2 ms/cycle** (turn1 165.8). Consistent with 1000×(τ/tgs)=1000×2.055/12.19≈168 ms | DERIVED | R (`metrics.decode_cycle_ms`, `scheduler.decode_batches`) |
| verify rows | `--verify-rows auto` (adaptive sampled verify); engine: "verify the rows the verify budget chooses" — greedy/seeded can differ run to run; table requests ≈85,760/670=128 rows/cycle. Mechanics → F6. | MEASURED | SC:75,37; SL:12; R (derived) |
| SSD GB/s (decode) | read_bytes/decode_wall = 650.76 GB / 112.71 s = **5.77 GB/s**; using source_bytes = 6.14 GB/s; demand 267.26 GB, prefetch 383.50 GB, unused prefetch 80.78 GB | DERIVED | R (`decode.read_bytes`, `decode_wall_ms`, source/prefetch bytes) |
| GPU share of wall | decode_gpu / decode_wall = 112,523/112,714 = **99.8%** (matches IN:45,48-49) | DERIVED | R (`model_timing.decode.total_gpu_ms`, `metrics.decode_wall_ms`) |
| lookahead | `used=32746 late=26 wait=166.4 us/use depth=1 rows=8` | MEASURED | SL:30-31 |

## Notes (conflicts / NOT FOUND)

- Two arms only, one rep each; the "12.19" is a **single-rep, 4-turn median**, not an ABAB median — spread is the across-turn range (11.56–12.87), not a rep spread. No second rep (`*_2`) exists in t9/tenGB.
- `status_delta` ratio fields (`hit_rate`, `draft_acceptance_rate`, `decode_tokens_per_second`, `last_gpu_ms`) are meaningless deltas of ratios and are negative/garbage in turns 2–4; I recomputed all ratios from count fields instead.
- τ conflict: engine logs 2.3–2.4 tok/cycle vs counter-derived 2.06; flagged above, prefer the logged value.
- The shipped binary is byte-identical to the `wt-59-t4i` build (md5 match) — so "wt-stack frozen copy" in SC:18 actually contains the wt-59-t4i code that implements the page-cache flags (IN:87-98).
- @15GB context (rejected by user, NOT the shipped config): t8/full15 14.45 tok/s median @15.10 GB steady; t8/final15 14.84 @15.91 GB (IN:367-374,378-389).
- SSD GB/s here (5.77–6.14) is DERIVED from byte counters / wall time; it is not a directly logged SSD-busy figure. F7 covers the dedicated SSD ceiling measurements.
- NOT FOUND: no explicit commit hash recorded in the t9 evidence itself; the hash comes from the live `git log` of the binary's source tree (shown).
