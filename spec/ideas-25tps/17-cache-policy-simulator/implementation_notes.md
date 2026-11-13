# implementation notes — 17 cache-policy-simulator

## Data source (T1, no model run)
- Used existing log `~/.kaplumba/scratch/deep-oracle/trace-b0/routes.jsonl` (105 MB, 40,560 `routes` records, 10 Nov).
  Each record: `block` = MoE layer 0..47, `phase`, `rows`, `top_k`, `selected[]` (per-row expert ids, shared slot 512 dropped), `row_contexts`.
- Decode records have rows=8 for every layer-cycle; 468 decode cycles (block 0 count); 4 request ids.
- `verify_rows` is a constant `[3]` in 467/468 cycles, so it does NOT encode committed tokens. Tokens per cycle is therefore an assumption (2.46, from `~/.kaplumba/scratch/draft-ft/data200k/full_run.log`).
- Other logs found and not used: `scratch/bogus0/trace1k/routes.jsonl` (same format, older), `scratch/bogus0/trace3`, `scratch/pinning/*.rb` (earlier LRFU/pin replays, CAP=93 per layer, LRU-like decode hit 0.77 on an older trace), `splash-expert-cache-99-research/evidence/t1-*` (references a trace archive path that no longer exists).
- Slot count: 93 per layer. Derived from production `--expert-memory 9200M` (ideas-25tps/06 notes) divided by 48 layers at ~2.08 MB per (layer,expert) (`models/splash-iq3-packed/experts.bin` 51,153,731,584 B / 24,576). 9200 MiB / 2.08 MB / 48 = 96.6, minus reserves, so 93 is consistent with the older pinning replay.

## Simulator (T2)
- `tools/sim17.rb` (Ruby, not Python). Run: `nice -n 19 ruby tools/sim17.rb <routes.jsonl> 93`; about 5 min (the global layer-aware scan is O(cache) per miss, 250 s).
- Scopes: `layer` = one pool per layer of 93 slots (engine arena model); `global` = one pool of 93*48 slots.
- Demand unit = one routes record (union of experts across its 8 rows, which is what the engine loads per layer per cycle). Prefill accesses warm the cache unscored.
- Policies: LRU; LFU (global lifetime count, tie LRU); layer-aware (evict the expert whose layer is farthest ahead of the current layer, tie LRU; scan-based); hot-pin (top-23 / top-46 by prefill count per layer, LRU over the rest); Belady (offline, next-use from full sequence, lazy min-heap).
- Scoring: decode accesses only. MB per decode cycle = scored misses * 2.08 MB / 468.

## Results (93 slots/layer) — see evidence/results-93.tsv
| policy | layer scope hit | MB/token (assumed 2.46 tok/cycle) | global hit | MB/token |
|---|---|---|---|---|
| LRU | 75.0% | 458 | 76.2% | 437 |
| LFU | 53.5% | 853 | 54.2% | 840 |
| layer-aware (07) | 75.0% | 458 | 75.8% | 444 |
| hot-pin 23 | 67.5% | 596 | 68.7% | 574 |
| hot-pin 46 | 51.5% | 888 | 50.3% | 910 |
| Belady | 87.6% | 227 | 89.0% | 202 |

## Findings and gotchas
- Layer-aware in per-layer pools is identical to LRU by construction (the layer distance is constant inside one pool). In the global pool it is -0.4 points, i.e. no gain.
- Hot-pinning by prefill frequency hurts: pinning the top 23 per layer drops the hit rate 7.5 points. Prefill-hot experts are not decode-hot. LFU is much worse for the same reason (lifetime counts go stale).
- Belady headroom is +12.6 (layer) / +13.8 (global) points over LRU, but no realistic policy tested captures any of it.
- The LRU baseline here is 75.0%, while the live engine reports ~82%. Trust the deltas, not the absolute levels. The trace may be a harder workload (8-row verify batches, 4 requests).
- Sensitivity: +3 slots/layer (+144 slots, about 300 MB) gives LRU 75.0 -> 75.9% and Belady 87.6 -> 88.2%.
- Sabotage check (AGENTS.md section 3): inverting the Belady eviction order in a /tmp copy gives hit 0.03% and 4506 MB/cycle, against 87.6% for the control. The Belady code path can fail.
- Not modelled: prefetch and idle time (idea 14), and the KV budget trade-off (idea 16). The simulator cannot score them.

## Commands
- `cd spec/ideas-25tps/17-cache-policy-simulator/tools && nice -n 19 ruby sim17.rb ~/.kaplumba/scratch/deep-oracle/trace-b0/routes.jsonl 93`
- Filters: `SCOPES=layer ONLY=lru,belady ruby sim17.rb <file> 96`
