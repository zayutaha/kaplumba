Path key for citations: `W/` = `/Users/zayaantaha/.kaplumba/dev/wt-59-t4i/`, `C/` = `/Users/zayaantaha/.kaplumba/bin/splash-chat`. Every value below is a direct source/config read at the cited line; no live model run was performed (forbidden), so all are labelled DERIVED.

| fact | value | label | source path:line |
|---|---|---|---|
| Proposal block size (positions per lane per cycle) | 7 tokens | DERIVED | W/runtime/model/Model.hpp:604; W/runtime/metal/abi/ExecutionGeometry.h:6 |
| Draft query rows per lane (anchor + 7 proposals) | 8 | DERIVED | W/runtime/model/Model.hpp:603,619-620 |
| Target physical verify rows (7 proposals + 1 bonus) | 8 | DERIVED | W/runtime/model/Model.hpp:605,609,621-622 |
| Speculative scratch tokens | 7 (= verify rows − 1) | DERIVED | W/runtime/model/Model.hpp:609; W/runtime/metal/abi/ExecutionGeometry.h:12-13 |
| Candidates retained per proposal position | 16 | DERIVED | W/runtime/metal/abi/ExecutionGeometry.h:46 |
| Selector candidate workspace | positions × 16 | DERIVED | W/runtime/ops/DraftSelector.cpp:60 |
| Selector dispatch chain | `draft_select_top16_sharded` → `draft_select_edges` → `draft_select_dflash` | DERIVED | W/runtime/ops/DraftSelector.cpp:134-151 |
| Proposal rows occupy selector rows 1..7 (row 0 = anchor) | 1..7 | DERIVED | W/runtime/ops/DraftSelector.cpp:111-113 |
| Proposal confidence = largest candidate probability (softmax at T=1) at that position | definition | DERIVED | W/runtime/metal/abi/Sampling.h:205-208 |
| Draft selector codebook rank | 256 | DERIVED | W/runtime/metal/abi/ExecutionGeometry.h:48 |
| Shipped `--verify-rows` flag | `auto` | DERIVED | C:75 |
| Shipped sampled adaptive verify flag | `SPLASH_VERIFY_ADAPTIVE_SAMPLED=1` | DERIVED | C:37 |
| Sampled lane verify-row cap `kSampledMaxRows` | 4 rows (anchor + ≤3 proposals) | DERIVED | W/runtime/model/VerifyBudget.hpp:77; W/runtime/model/Runtime.cpp:2755-2757 |
| Sampled cap override env (1..8, else default) | `SPLASH_VERIFY_SAMPLED_MAX_ROWS`, default 4 | DERIVED | W/runtime/model/VerifyBudget.cpp:115-123 |
| Greedy verify rows | budget-chosen 1..8 per lane | DERIVED | W/runtime/metal/kernels/decode/sampling.metal:1532-1549,1572-1607 |
| Verify-row objective | maximize (expected accepted tokens)/(cost of total rows), rows always a prefix | DERIVED | W/runtime/metal/kernels/decode/sampling.metal:1594-1607; W/runtime/metal/abi/Sampling.h:203-218 |
| Acceptance model used for row choice | logit(p) = slope·logit(confidence) + intercept[position] | DERIVED | W/runtime/model/VerifyBudget.hpp:8-16; W/runtime/metal/kernels/decode/sampling.metal:1580-1585 |
| Greedy prior | slope 0.7, intercepts [0, −0.35, −0.8, −0.75, −0.75, −0.85, −0.45] | DERIVED | W/runtime/model/VerifyBudget.hpp:86 |
| Sampled prior | slope 0.7, intercepts [0, −2, −3, −3.5, −3.5, −3.5, −3.5] (≈2 rows/lane at start) | DERIVED | W/runtime/model/VerifyBudget.hpp:88-92 |
| Model refit | every 64 cycles, over last 4096 labels, damped IRLS | DERIVED | W/runtime/model/VerifyBudget.hpp:63-64; W/runtime/model/VerifyBudget.cpp:263-268 |
| Forced exploration | every 32 cycles verify every row | DERIVED | W/runtime/model/VerifyBudget.hpp:65; W/runtime/model/VerifyBudget.cpp:207-211 |
| Cycle cost model | a + b·R fit online, decay 0.97, seed kSeed{0.60…1.0} | DERIVED | W/runtime/model/VerifyBudget.hpp:18-21,66; W/runtime/model/VerifyBudget.cpp:20-25,189-205 |
| Cost clamp on observation | 0.5×–2× fitted value | DERIVED | W/runtime/model/VerifyBudget.cpp:230-234 |
| Sampled acceptance rule | accept draft token iff `u · q < p` (u = acceptance uniform) | DERIVED | W/runtime/metal/kernels/decode/sampling.metal:1649-1672,1661-1668 |
| q in that rule | draft's probability of the chosen token, looked up among its 16 candidates | DERIVED | W/runtime/metal/kernels/decode/sampling.metal:1661-1663,1612-1620 |
| p in that rule | target's `draft_probability` recorded for that drafted row | DERIVED | W/runtime/metal/kernels/decode/sampling.metal:1664,925-926 |
| Correction on rejection | draw from residual distribution (kept mass minus draft candidates' probability × kept mass) | DERIVED | W/runtime/metal/kernels/decode/sampling.metal:690-700,758-760 |
| Greedy acceptance rule | accept while draft token == target token | DERIVED | W/runtime/metal/kernels/decode/sampling.metal:1825-1837 |
| Retention | retained = min(accepted + 1, remaining), truncated at first stop token | DERIVED | W/runtime/metal/kernels/decode/sampling.metal:1631-1642,1670-1671 |
| Kernel retention clamp | remaining = min(per-lane budget, verify_rows[lane]) | DERIVED | W/runtime/metal/kernels/decode/sampling.metal:1853 |
| Bonus token | verify row 7 (after all 7 proposals), undrafted, drawn from the whole filtered distribution; kept only if all 7 accepted | DERIVED | W/runtime/metal/kernels/decode/sampling.metal:879-882,908-926; W/runtime/metal/abi/Sampling.h:14-15 |
| Sampling uniform layout | initial=0; proposals=1..7; acceptance=8..14; correction=15; 16 uniforms/lane | DERIVED | W/runtime/metal/abi/Sampling.h:18-24 |
| Max step token output | 9 (8 retained rows + terminal anchor without a KV row) | DERIVED | W/runtime/model/Model.hpp:610-612 |
| Routes per row | top_k routed + shared-expert slices | DERIVED | W/runtime/metal/kernels/shared/moe.metal:191-192 |
| Expert read union across verify rows | one tile per expert holds all rows routed to that expert (count then group by expert) | DERIVED | W/runtime/metal/kernels/shared/moe.metal:175-201,217-221,231-244 |
| Rows past a lane's verify rows | excluded from MoE grouping and reads | DERIVED | W/runtime/metal/kernels/shared/moe.metal:164-173,196-201,234-237 |
| Verified-row grouping kernel | `moe_group_routes_verified` / `_s2` (reads verify_rows per lane) | DERIVED | W/runtime/metal/kernels/shared/moe.metal:304-320,325-330 |
| When exact routes become known | per layer, when the host step reads the router's `selected`/`count`/`descriptors` and calls `route()` | DERIVED | W/runtime/model/ExpertStore.cpp:3390-3397,3436 |
| Demand reads issued | in `stage()` after routing; ahead reads halted before staging | DERIVED | W/runtime/model/ExpertStore.cpp:3447-3466 |
| Wasted work (structural) | all verified rows' expert reads, MoE/attention/sampling run before acceptance; acceptance keeps only prefix through first rejection (+bonus), remainder discarded | DERIVED | W/runtime/model/Runtime.cpp:3291-3299 vs 3336-3339; W/runtime/metal/kernels/decode/sampling.metal:1649-1672; W/runtime/model/Runtime.cpp:3117-3121,3146-3147 |
| Physical graph shape | fixed 8-row verify tile even when fewer rows are budgeted/retained | DERIVED | W/runtime/model/Runtime.cpp:4076-4079,2958-2961 |
| Rejected rows are not entirely wasted | they still train the token→expert table | DERIVED | W/runtime/model/ExpertStore.cpp:3247-3257 |
| Waste measurable offline via trace fields | `verified` vs `accepted` vs `retained` per cycle | DERIVED | W/runtime/model/DecodeTrace.hpp:52-56; W/runtime/model/Runtime.cpp:3153-3162 |
| Shipped lookahead mode | `SPLASH_LOOKAHEAD_PARTIAL=1` → On | DERIVED | C:39; W/runtime/model/ExpertLookahead.hpp:49-58 |
| Lookahead depth default | 1 layer | DERIVED | W/runtime/model/ExpertLookahead.hpp:20-25 |
| Chain mode default | `router` (only each skipped layer's FFN mix before its router) | DERIVED | W/runtime/model/ExpertLookahead.hpp:120-133 |
| 1-layer lookahead mechanism | while layer L's missing experts load, run L's resident-only output through L+1's mixers+router; predicted routes drive L+1's read-ahead; exact pass rewrites all provisional buffers | DERIVED | W/runtime/model/ExpertLookahead.hpp:3-8 |
| Source-comment cost of chain mode | router 15.7 vs full 14.6 tok/s, ~20 MB/token more (comment's own measurement, not reproducible here) | DERIVED | W/runtime/model/ExpertLookahead.hpp:123-126 |
| Lookahead chain rows default | 8 | DERIVED | W/runtime/model/ExpertLookahead.hpp:33-36,107-117 |
| Lookahead ring slots | 7 (= MAX_DEPTH 6 + 1); prediction for block b at slot b mod 7 | DERIVED | W/runtime/metal/abi/MoE.h:247-248; W/runtime/model/ExpertStore.cpp:1179-1187 |
| Deep-lookahead defaults | limit 8 experts, in-flight cap 16 | DERIVED | W/runtime/model/ExpertLookahead.hpp:26-30,77-101 |
| Shipped early-ahead flag | `SPLASH_EXPERT_EARLY_AHEAD=1` | DERIVED | C:30 |
| Early-ahead action | start next block's predicted reads while current block's demand reads run; two blocks in flight | DERIVED | W/runtime/model/ExpertStore.cpp:1076-1077,3451-3464 |
| Shipped prefetch limit | 10 | DERIVED | C:30; W/runtime/model/ExpertStore.cpp:3517 |
| Cycle dispatch order | rope tables → draft embed/mask → draft forward + 7×16 selection + verify-row choice → verify input/embed → target 8-row forward with per-layer expert loads → target sampling + acceptance + state/draft commits | DERIVED | W/runtime/model/Runtime.cpp:4093-4134 |
| Command split | target forward submitted before acceptance/commit; constrained lanes wait for host masks between the two | DERIVED | W/runtime/model/Runtime.cpp:3291-3299,3310-3339 |

Notes:
1. Shipped sampled preset has temperature ≠ 0 (C:49-51), plus `SPLASH_VERIFY_ADAPTIVE_SAMPLED=1` (C:37) and `--verify-rows auto` (C:75), so the metric config verifies **≤4 rows/lane**; greedy batches remain budget-chosen up to 8. No conflict with the assignment's "kSampledMaxRows=4".
2. "Union" nuance: an expert is read once for the tile, but a row routed to k experts still occurs in k grouped tiles (moe.metal:231-244). Dropping happens only for rows past a lane's verify rows, never for rows past the first rejection — acceptance runs in a later command.
3. Waste is therefore: expert bytes + MoE/attention/sampling compute for every verified row up to verifyRows, while only `accepted + 1` tokens are committed. Quantify from trace `verified − accepted` offline; I did NOT extract a per-cycle MB count in F6 (see F4/F9).
4. Exactness of the row choice: prefix selection is a stopping time on draft confidences only, independent of target outputs/draws (VerifyBudget.hpp:125-135; Runtime.cpp:2751-2754), and sampled acceptance is rejection sampling with exact residual draws, so fewer rows cannot change the output distribution.
5. Bonus row is row index 7, `drafted = index < drafted_rows` with drafted_rows=7, so it draws from the full filtered distribution and is retained only when all seven proposals are accepted (sampling.metal:908-926,1635).
6. Greedy lanes use `accept_greedy_lane` (token equality); sampled lanes use `accept_sampled_lane`; the kernel dispatches on `sampling_mask` (sampling.metal:1859-1870).
7. NOT FOUND in F6: a commit hash for the W tree, and any live τ / MB-per-token / hit-% figures — those belong to F1/F4/F9 and are not in the engine source.
