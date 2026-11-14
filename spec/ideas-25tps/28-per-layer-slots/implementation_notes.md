# implementation notes — 28 per-layer slots

## Setup (no model load, no engine build; drafter training running)
- Trace: `~/.kaplumba/scratch/deep-oracle/trace-b0/routes.jsonl` (40,560 routes records; 22,464 decode = 468 cycles x 48 layers; 18,096 prefill).
- Decode records arrive in block order 0..47 each cycle (checked in sim28.rb, `order_ok=true`), so cycle splitting by block-0 count is valid.
- Ruby 2.6.10 (`/usr/bin/ruby`). Always `nice -n 19`.
- Copy of spec 17 sim: `tools/sim28.rb` started as a byte copy of `spec/ideas-25tps/17-cache-policy-simulator/tools/sim17.rb`, then rewritten.

## T1 — stack-distance miss curves + uniform baseline (R1, R3)
- Method: per layer, Fenwick tree over access positions; reuse distance d = distinct keys accessed in the layer since the key's previous access (prefill included, so warm state is exact). LRU with C slots hits iff d < C. One pass gives all C in 40..160.
- Runtime: 3.8 s for the full trace (`nice -n 19 ruby tools/sim28.rb <routes> 93`).
- Output: `evidence/t1-stack-distance.txt` (raw stdout; `curve` rows = 48 layers x 121 capacities, `baseline` rows).
- R3 result: uniform 93/layer, LRU, layer scope: 253,498 scored misses / 1,013,398 = **hit 0.7499**, **1127.4 MB per decode cycle**. Matches spec 17 `evidence/results-93.tsv` (layer lru 0.7499, 1127.4) exactly.
- Curves are non-increasing in C for every layer (0 violations).
- Sabotage (AGENTS.md section 3): off-by-one in the miss count (`c..FAR` -> `(c+1)..FAR`) in a /tmp copy gives hit 0.7530, 250,338 misses, 1113.4 MB/cycle. The baseline check therefore fails on a wrong curve (0.7499 expected).

## T2 — greedy allocation, train/eval split (R2)
- Method: start every layer at 40 slots (1920), then 2544 single-slot steps, each to the layer with the largest train-half miss reduction m_l(c)-m_l(c+1), capped at 160. Total fixed at 93*48 = 4464. Train = decode cycles 0..233, eval = 234..467 (held out).
- Eval misses are exact LRU counts from stack distances over the full per-layer sequence (warm state from the train half and prefill).
- Cross-check: direct per-layer LRU replay (Hash-based, `replay()` in sim28.rb) reproduces every stack-distance count, both uniform and greedy (`check` lines, match=true).
- Command: `nice -n 19 ruby tools/sim28.rb ~/.kaplumba/scratch/deep-oracle/trace-b0/routes.jsonl 93 > evidence/t2-run.txt`. About 4 s.

| allocation | split | hit | misses | MB/decode cycle |
|---|---|---|---|---|
| uniform 93 | train (in-sample) | 75.33% | 125,327 | 1114.8 |
| uniform 93 | eval (held-out) | 74.64% | 128,171 | 1140.1 |
| greedy | train (in-sample) | 76.40% | 119,910 | 1066.6 (-4.3%) |
| greedy | eval (held-out) | 75.71% | 122,755 | 1091.9 (-4.2%) |

- Greedy allocation range 58..152 slots per layer (sum 4464). Full table in evidence/t2-run.txt (`alloc` line).
- The in-sample gain (-4.3%) and held-out gain (-4.2%) agree, so there is no visible overfit to the train half.
- Held-out hit +1.07 points over uniform. Not yet converted to tg/s (T4).

## T3 — sabotage checks (R4)
- Inverted allocation (`allocate(train_c, -1)`: each slot goes to the layer with the SMALLEST train-half miss reduction, same 4464 total, same 40..160 bounds):
  - in-sample hit 56.32% (221,897 misses); **held-out hit 57.37% (215,450 misses), vs uniform 74.64% (128,171)**. Inverted is far worse than uniform, so R4 passes (the allocator's direction is what drives the gain).
  - Replay cross-check of inverted also matches stack-distance counts.
- Sabotage of the cross-check itself (/tmp copy, `replay()` eviction at `h.size >= cap + 1`): every `check` line flips to `match=false` (uniform eval 126,568 vs stack 128,171). So the replay check does detect a wrong capacity.
- Command: `nice -n 19 ruby tools/sim28.rb <routes> 93 > evidence/t3-run.txt` (full output includes all R2/R4 rows; the `sabotage_check` line is the R4 verdict).
