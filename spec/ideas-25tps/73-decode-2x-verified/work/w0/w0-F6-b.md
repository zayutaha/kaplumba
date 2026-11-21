All `path:line` below are relative to `E = /Users/zayaantaha/.kaplumba/dev/wt-59-t4i` unless stated. "MEASURED" = read directly from the shipped source/streamed trace; no model was loaded.

| fact | value | label | source path:line |
|---|---|---|---|
| Cycle order | rope → draft embed + DFlash decode (7 proposals + confidences) → `draft_verify_rows` → verify-input stage → target embed → target verify forward (8 rows/lane) → policy draws → acceptance + commits | MEASURED | runtime/model/Runtime.cpp:4098-4133, 2946-2957 |
| Shipped flag | `--verify-rows auto` (also the default) | MEASURED | /Users/zayaantaha/.kaplumba/bin/splash-chat:75; runtime/engine/NativeArguments.hpp:80 |
| Auto semantics | budgeted rows on a MoE target; every row on dense. Qwen3.8-Flash-Next is `SparseMoe` → budgeted | MEASURED | runtime/model/Runtime.cpp:4701-4705; runtime/model/ModelFactory.hpp:109-120 |
| Target verify tile | 8 rows/lane (`SPLASH_TARGET_VERIFY_ROWS`), retention-limited | MEASURED | runtime/metal/abi/ExecutionGeometry.h:7; runtime/model/Runtime.cpp:2652 |
| Draft block | 7 proposal tokens (`SPLASH_DRAFT_PROPOSAL_TOKENS`) = 1 anchor + 7; 8 physical rows | MEASURED | runtime/metal/abi/ExecutionGeometry.h:5-6; runtime/ops/DraftSelector.cpp:119-121 |
| Candidates per position | 16 (`SPLASH_DRAFT_CANDIDATES`); selector codebook rank 256; 16×16 edge table per position | MEASURED | runtime/metal/abi/ExecutionGeometry.h:46,48; runtime/ops/DraftSelector.cpp:17,118 |
| Proposal policy | top-16 per position, each scored by edge from previous position's choice, walk 7 positions greedily (sampling lane draws at its temperature); confidence = largest candidate prob | MEASURED | runtime/ops/DraftSelector.hpp:64-70; runtime/metal/kernels/decode/sampling.metal:1359-1369 |
| Match sampler | `SPLASH_DRAFT_MATCH_SAMPLER=1` in shipped config | MEASURED | splash-chat:37; runtime/ops/DraftSelector.cpp:24-30 |
| Verify-row selection | GPU kernel `draft_verify_rows`, 1 thread; per-lane rows from confidence via `logit(p)=slope·logit(conf)+intercept[pos]`, argmax of expected-survival / cost | MEASURED | runtime/metal/kernels/decode/sampling.metal:1537-1614; runtime/ops/DraftSelector.cpp:154-196 |
| Greedy acceptance model | slope 0.7, intercepts {0,−0.35,−0.8,−0.75,−0.75,−0.85,−0.45}; refit every 64 cycles over 4096 labels | MEASURED | runtime/model/VerifyBudget.hpp:63-64,86 |
| Sampled adaptive ON | `SPLASH_VERIFY_ADAPTIVE_SAMPLED=1` shipped → sampled batches use a second, sampled-only model | MEASURED | splash-chat:37; runtime/model/VerifyBudget.cpp:97-98 |
| Sampled prior | slope 0.7, intercepts {0,−2,−3,−3.5,…} → ≈2 rows/lane before labels | MEASURED | runtime/model/VerifyBudget.hpp:88-92 |
| Sampled row cap | `kSampledMaxRows=4`; `SPLASH_VERIFY_SAMPLED_MAX_ROWS` unset in shipped → 4 (of 8 rows) | MEASURED | runtime/model/VerifyBudget.hpp:77; runtime/model/VerifyBudget.cpp:101,115-124; runtime/model/Runtime.cpp:2755-2757 |
| Exploration | every 32 cycles verify all rows, adaptive disabled | MEASURED | runtime/model/VerifyBudget.hpp:65; runtime/model/VerifyBudget.cpp:207-216 |
| Prefix exactness | "Verifying a prefix of the draft block is exact under rejection sampling, so the rows chosen never change the output distribution" | MEASURED | runtime/model/VerifyBudget.hpp:43-46 |
| Expert reads = union | grouping counts routes per expert over all active rows, emits expert tiles; rows past a lane's verify rows excluded (`moe_unverified_route`) | MEASURED | runtime/metal/kernels/shared/moe.metal:167-172,178-270,307-320 |
| Read-ahead union | `rankedExperts` sums routing weights +100 per expert across verified rows, stable-sorts descending → prefetch list | MEASURED | runtime/model/ExpertStore.cpp:2225-2249 |
| 1-layer lookahead | `SPLASH_LOOKAHEAD_PARTIAL=1`, `SPLASH_LOOKAHEAD_DEPTH` default 1: during layer L's expert load, L's resident-only output is carried through L+1's front half; returned router-input rows name L+1's experts for read-ahead; exact pass rewrites all provisional buffers | MEASURED | splash-chat:39; runtime/model/ExpertLookahead.hpp:3-25,63-74; runtime/model/Qwen4ExpTarget.cpp:645-654,703-757; runtime/ops/MoE.hpp:448-456 |
| Lookahead chain | default `router` (FFN mix only); `full` runs whole front half | MEASURED | runtime/model/ExpertLookahead.hpp:120-135 |
| Early ahead | `SPLASH_EXPERT_EARLY_AHEAD=1`: next block's predicted reads start while this block's demand reads run — two blocks in flight | MEASURED | splash-chat:30; runtime/model/ExpertStore.cpp:1076-1082,3453-3464 |
| Prefetch limit | `SPLASH_EXPERT_PREFETCH_LIMIT=10` shipped (engine default 6, clamp 0-16) | MEASURED | splash-chat:30; runtime/model/ExpertStore.cpp:2146,2264,2394 |
| Routes timing — exact | layer L's verify-row routes are computed by its router after L's front half, on draft-proposed tokens | MEASURED | runtime/model/Qwen4ExpTarget.cpp:660-701 |
| Routes timing — early | L+1's routes known ~1 layer early via lookahead chain → read-ahead before L+1's exact pass | MEASURED | runtime/model/Qwen4ExpTarget.cpp:648-653; runtime/model/ExpertStore.cpp:4027-4036 |
| Routes timing — cycle start | token table seeds block 0's reads from draft `inputTokens` (host-readable once draft ran) | MEASURED | runtime/model/ExpertStore.cpp:1054,1060,3277; runtime/ops/MoE.hpp:440-443 |
| Acceptance (sampled) | accept iff `u·q < p`; q = draft prob of chosen token (sparse lookup over 16), p = target prob | MEASURED | runtime/metal/kernels/decode/sampling.metal:1649-1672 |
| Acceptance (greedy) | accept while `draft_token == target_token` | MEASURED | runtime/metal/kernels/decode/sampling.metal:1825-1837 |
| Acceptance bound | `remaining = min(params.remaining[lane], verify_rows[lane])` — never past verified rows | MEASURED | runtime/metal/kernels/decode/sampling.metal:1853 |
| Bonus token / correction | `retained = min(accepted+1, remaining)`; last row's target draw is the bonus, rejected row keeps its draw as correction, accepted rows overwritten with draft token | MEASURED | runtime/metal/kernels/decode/sampling.metal:1631-1647,1645-1648 |
| Waste on rejection | each verified MoE row routes its own experts; a rejected row's expert reads are for nothing | MEASURED | runtime/model/ModelFactory.hpp:117-120 |
| Trace verify_rows histogram | 1:3840, 2:11568, 3:5808, 4:2400, 5:1776, 6:1056, 7:672, 8:1296 of 28416 `routes` records | MEASURED | spec/ideas-25tps/69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl (streamed count) |

Notes:
1. Greedy batches also use adaptive rows: `shouldUseAdaptiveRows` is true for any non-target-only batch, sampled or not (runtime/model/VerifyBudget.cpp:213-216).
2. `SPLASH_VERIFY_SAMPLED_MAX_ROWS` and `SPLASH_VERIFY_SEQUENTIAL_SAMPLED` are absent from shipped ENGINE_ENV → cap 4 and argmax variant (not sequential stopping). `SPLASH_VERIFY_PRIOR` absent → model prior kPrior.
3. Trace conflict: `verify_rows` reaches 8, above the shipped sampled cap of 4, and `begin.limit_bytes=2147483648` (2 GiB); the histogram is therefore NOT the shipped sampled config — illustrative only. F9 owns this dataset.
4. Code comment claims router-vs-full chain 15.7 vs 14.6 tok/s (runtime/model/ExpertLookahead.hpp:123-126) — config unstated, not a 10.7 GB measurement; treat as @unspecified.
5. `SPLASH_LOOKAHEAD_CHAIN_MOE` default on, `SPLASH_LOOKAHEAD_REUSE_DOWN=1` shipped; `MOE_MAXIMUM_LOOKAHEAD_DEPTH=6` (runtime/metal/abi/MoE.h:247).
6. `--verify-rows all` (not shipped) verifies every row for greedy/seeded repeat runs (runtime/engine/RuntimeResources.mm:428-433).
7. NOT FOUND: code-level MB/token or ms attributed to rejected-row waste, and any live A/B of sampled row cap on the shipped config — F2/F4 domain.
8. No dead-list re-proposals made; this section is fact extraction only.
