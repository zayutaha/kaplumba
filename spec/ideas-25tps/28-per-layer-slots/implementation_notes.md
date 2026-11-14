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
