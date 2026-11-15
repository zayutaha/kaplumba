# implementation notes — 38

## 2026-11-15 implementer
- Engine worktree ~/.kaplumba/dev/wt-precise (branch agent/precise from agent/latetrace 6c43173 = agent/stack + spec36 trace fields). Build `make -j8` (~2 min cold). Harness bench/ssd_run.py = spec36 copy, port 18971, + prod env (KEEP_LANE, IDLE_REPLAY, LOOKAHEAD_REUSE_DOWN, SLOTS_BY_LAYER=optimal).
- Existing infra found: SPLASH_MOE_TRACE routes.jsonl (+ SPLASH_EXPERT_PREDICTOR_TRACE baseline-router scores), ExpertOracle (SPLASH_EXPERT_ORACLE_ROUTES/PREFETCH: clairvoyant, diagnostic upper bound), lookaheadCompare (PARTIAL=log precision per depth).
- R1 capture added: runtime/model/PreciseTrace.hpp, env SPLASH_PRECISE_TRACE=<path>, binary records X (exact routes/row), E (per-exact-expert class resident/source-ready/predicted-late/unpredicted), P (each depth's prediction routes+weights+fp16 full router scores), I (issued plan). Off => one static load.
## Offline eviction-side next-use predictors (coordinator extras (2),(3),(5)), ~/.kaplumba/scratch/r38/sim38.rb, evidence/sim38-evict.tsv
Held-out hit %, 93 slots/layer, baseline lrup (LRU+current-batch protection) 76.74 on both traces; Belady 87.5.
| policy | trace-b0 | trace1k |
| (2) prefill-topic prior (never routed in prompt => evict first) | 75.44 | 75.82 | WORSE (-1.3/-0.9)
| (3) co-activation partner score (sum co-counts with current batch / (1+freq)) | 77.37 | 77.59 | +0.63 / +0.85
| (5) hazard idle gap>N (N=20/50/100/200, evict least-freq among overdue) | 73.7/74.2/76.9/77.0 | 74.1/74.6/77.2/77.0 | best +0.25/+0.43 at N=100-200; short N hurts
| (2)+(5)N=50 | 72.5 | 73.2 | worse
| (2)+(3) | 76.18 | 76.65 | worse than (3) alone
Verdict: only (3) co-activation helps (+0.6..0.9 pt, ~3% fewer misses); nothing approaches Belady 87.5. Eviction cannot reach 95; consistent with spec 37.
