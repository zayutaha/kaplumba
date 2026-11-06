# Prefill TTFT research (read-only)

Paths: R = /Users/zayaantaha/.kaplumba/dev/wt-packed/runtime, S = /Users/zayaantaha/.kaplumba/scratch/harness/coldscore/server, E = /Users/zayaantaha/.kaplumba/scratch/bogus0/za_1. No builds or model runs.

## Key finding

The 127-token cold prefill is cut into **7-row commands** by one rule, and every command pays a full 48-layer SSD round trip. 127 rows / 7 = 19 commands minimum; 22 were measured.

- Cap: `R/model/Runtime.cpp:3716-3723` sets `prefillGroupRows = (minSlots - 32) / expertsPerToken`. Per-block cache pools hold **93 slots** each (E/status-after.json `streamed_experts.cache_pools`, 48 pools, slots 93). So (93-32)/8 = 7 rows.
- The scheduler obeys it: `R/engine/Scheduler.cpp:391` (`budget = min(budget, prefillGroupRows - planned)`) and `:435` (`prefillBudget` returns `uncontendedRows` for pass-based commands).
- Each command runs one pass per layer (`Runtime.cpp:3734`, `prefillPasses = layers` when experts stream), so 22 commands = 22 x 48 = 1056 expert loads (status: `prefill.loads` delta 1056).
- Measured per command: 12333 ms / 22 = 560 ms = **11.7 ms per layer-load**. Within it: 13.6 SSD reads (14370/1056), 28.5 MB (30.07 GB/1056), 6.4 ms with reads in flight (`reader_timing.elapsed_ns` delta 6.83 s / 1065 batches).
- So SSD is busy ~55% of prefill wall time at ~4.4 GB/s while reads run (30.07 GB / 6.83 s). The 2.44 GB/s average is a duty-cycle loss, not a slow disk. Reader service concurrency = 55.4 s / 6.83 s = 8.1, so the 8 readers are saturated during reads.
- Serialization is the cause: each layer's routing is known only after the previous layer's GPU work, and the next expert read starts only then (see Q1). The remaining ~5.3 ms per layer-load is GPU work plus host-step handoffs.
- Reader count is not the lever: same-prompt runs (`/Users/zayaantaha/.kaplumba/scratch/bogus0/z_driver.log`) gave TTFT 10.6 s at 16 readers, 10.8 s at 12, 10.6 s at 8.

## Q1. Chunking and expert read issue

- Chunk size is not fixed: `Scheduler::planPrefill` (`R/engine/Scheduler.cpp:331-385`) bounds rows by `prefillBudget` and `prefillGroupRows` (`uncontendedRows`, `:48-57`).
- Batch count: `Scheduler::commit` counts pass 0 only (`Scheduler.cpp:556`). 22 vs 19 expected is unexplained (maybe replay, `Scheduler.cpp:98-106`).
- Union per layer: yes. The load routes the union of experts over the command's rows (`ExpertStore::addLoad`, `R/model/ExpertStore.cpp:2790-2888`). Measured `routed` = 36134 over 1056 loads = 34 unique experts per 5.8-row command (not 46 pairs).
- Read issue: demand only, per round, in a host step. `ExpertStore.hpp:19-24` describes FullAfterLoad: the host step reads each missing expert, then the GPU repacks, then the full expert pass. Default execution is `FullAfterLoad` (`R/model/ExpertExecution.hpp:50-53`).
- Queue depth: 8 readers (log line "Shared SSD read pool: 8 readers", `R/engine/RuntimeResources.mm:383`), set by `SPLASH_SSD_READERS=8`. The source default is 32 (`R/model/SsdReaders.hpp:58`, `SsdReaders.cpp:15-23`), so the default differs from what ran.
- Layer L+1 overlap with compute L: none in FullAfterLoad. Next-block read-ahead runs only for a **long chunk** (`ExpertStore.cpp:807-812`, rows*8 >= 1536, i.e. >= 192 rows; `readBlockAhead` at `:2884-2887`). Prediction is decode-only (`:2502-2504`). Measured: 27 prefetched experts for the whole request.
- `SPLASH_EXPERT_EXECUTION=overlap` (`ExpertExecution.hpp:45-53`) overlaps only the resident-expert passes with reads. Not yet measured for prefill.

## Q2. Prefetch, prediction and env vars

- No cross-layer prefill prefetch exists. Predictor admission (`SPLASH_EXPERT_PREDICTOR_ADMISSION`) is off by default. Cold-score checkpoint (`SPLASH_EXPERT_COLD_SCORE_CHECKPOINT`) is unset. `ExpertStore::addPrefetch` (`ExpertStore.cpp:2889`) has no caller in the engine.
- Prefill-relevant env vars (all read in the files shown):
  - `SPLASH_SSD_READERS` (1..64; default 32): `SsdReaders.cpp:15-23`
  - `SPLASH_AHEAD_READERS` (default 8, max 32): `ExpertStore.cpp:248, 2162`
  - `SPLASH_EXPERT_READ_AHEAD` (off/baseline/bounded:N; default baseline): `ExpertReadAhead.hpp:53-58`
  - `SPLASH_EXPERT_EXECUTION` (full/serial/overlap; default full): `ExpertExecution.hpp:45-53`
  - `SPLASH_EXPERT_DEFER_AHEAD_WAIT` (=1): `ExpertStore.cpp:1504`
  - `SPLASH_EXPERT_EARLY_AHEAD` (=1; decode only, `phase == Decode`): `ExpertStore.cpp:2455-2458`
  - `SPLASH_EXPERT_CACHE_POLICY` (arc/lru/lrfu; default **lru**, `ExpertCachePolicy.hpp:26`; the run used lrfu), `SPLASH_EXPERT_LRFU_HALF_LIFE` (128)
  - `SPLASH_EXPERT_SLOTS_BY_LAYOUT`: fixed slot table, `ExpertStore.cpp:300-320, 557-562`
  - `--expert-memory BYTES` (CLI, `R/engine/NativeArguments.cpp:179`): sets the budget that yields slots

## Q3. KV prefix reuse across turns

- Match granularity: block = 32 tokens (`kv::kPageTokens`; status `block_tokens: 32`). Matching walks chained full-block hashes from the root (`R/engine/KvCache.hpp:50-60`, `Cache.cpp:215-233`). Token-exact, block-aligned.
- "cached N" is not the KV match alone. `Cache::stateTokens` (`R/engine/Cache.cpp:233-239`) returns the deepest matched block that **also holds a composite state**. The GDN recurrent state is what makes a resume legal, so cached = deepest state-bearing block.
- Server side: `PromptTokenizer.encode` (`S/tokenization.py:92-125`) re-tokenizes the rendered prompt and reuses cached tokens only up to a literal chat marker, with `MIN_PREFIX_CHARS = 4096` (line 28). The engine then compares token IDs, so any re-tokenization difference breaks the chain at that block.
- Template rendering of prior assistant turns (`/Users/zayaantaha/Library/Application Support/Splash/models/.resolved/df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3/tokenizer/chat_template.jinja`):
  - line 108: `content|trim` (generated content is trimmed; leading/trailing newlines are dropped, which changes tokens).
  - line 119: `preserve_thinking` undefined means the `<think>\n{reasoning}\n</think>\n\n` block is rendered for **all** assistant turns. If the client drops `reasoning_content`, turn 2 renders `<think>\n\n</think>` while turn 1 generated `<think>\n{reasoning}...`. That mismatch at the first assistant turn kills reuse for everything after it.
  - The server accepts `reasoning_content` or `reasoning` echoed by the client (`S/api_shapes.py:158-163`). It does not reconstruct it.
  - Thinking off (as in za_1) renders `<think>\n\n</think>\n\n` in both the generation prompt and history, which matches.
- Generation-prompt tail is excluded on purpose: `Engine::promptReplayBoundary` (`R/engine/Engine.cpp:664-668`) subtracts it, because later requests may render it differently (`S/chat_templates.py:20-33`).

## Q4. Recurrent (GDN) state restore points

- Checkpoints are planned at multiples of `kPrefillCheckpointTokens = 2 * 2048 = 4096` (`R/engine/Engine.hpp:24-28`, `plannedCheckpoints` at `Engine.hpp:118-128`), each at least one chunk from either end.
- Also planned per request: the replay boundary, `latestReplayBoundary` (`Engine.cpp:1269-1290`), which is `floor32(prompt - genTail)` for the prompt and `floor32(replayTokens-1)` for generated history (`Engine.cpp:656-662`). Its state is marked **disposable** when it is not the prompt boundary (`configureDraftStatePlan`, `Engine.cpp:1282-1287`), so memory pressure can drop it.
- Granularity: states exist only at 32-token block boundaries, so a follow-up turn resumes at floor32 of the previous end. The tail (up to 31 generated tokens, plus the new user message and the generation prompt) is recomputed through the expert path.
- Exact-end resume is not possible today. Measured: 1 state, 118 MB (`status.state`).

## Q5. Per-request costs at start

- `shrinkExpertArena` (`R/model/Runtime.cpp:521-549`) returns immediately: `expertShrinkBeforePrefill` (`Runtime.cpp:529`, `ModelFactory.hpp:154`) defaults false and has **no producer** in the tree. Cost 0 ms in production. Status `prefill_shrinks: 0`.
- `ensurePrefillArena` (`Runtime.cpp:514-520`) re-creates the 1.99 GB shared prefill arena (`memory_plan.shared_prefill_bytes`) when it was released. It is released after every final prefill command (`Runtime.cpp:3511-3512`, `RuntimeArenas.hpp:315-325`), so every request pays an allocation (`PrefillArena` at `RuntimeArenas.hpp:224-236`). Cost not measured. Upper bound from the whole non-prefill gap: 12536 - 12333 = **~200 ms** for admission, tokenization, template and arena together.
- No expert cache flush on the request path (`decode_grows: 0`). KV extent allocation max 15.4 ms (status `kv`).

## Q6. Ranked ideas for follow-up TTFT (lossless)

Cost model: misses per layer ~= 0.4 x unique routed experts, unique ~= 512(1 - e^(-8R/512)) for R new rows (uniform routing; measured skew makes it ~0.8x), 2.09 MB per read, 48 layers, 4.4 GB/s SSD. Hit rate 60% measured on a cold run; follow-up hit rate unknown.

| new rows R | misses/layer | bytes | SSD floor |
|---|---|---|---|
| 5 | ~15 | 1.5 GB | ~0.35 s |
| 10 | ~30 | 3.0 GB | ~0.7 s |
| 20 | ~55 | 5.5 GB | ~1.25 s |
| 40 | ~95 | 9.5 GB | ~2.2 s |

A follow-up adds the tail (0-31 rows, avg ~16), the user message (~10-60 rows) and the generation prompt (5-7 rows). So <500 ms is not reachable losslessly with the current 93-slot cache unless the total new rows are ~5 or hit rate rises well above 60%.

1. **Exact-end state + tail removal** (saves the tail: avg ~16 rows, ~1 s by the table). Needs a GDN state at the exact replay point and the partial page kept by the lane. High complexity. Lossless.
2. **Speculative prefill of the typed message** (idle-time prefix prefill while the user types, only complete blocks). Moves the user-message cost off the critical path. Lossless only if chunked prefill is bit-identical across chunk splits (verify before relying on it). Pairs with 1.
3. **Lift the 7-row cap with wave-wise expert FFN** (process experts in slot-sized waves within a command). Cuts the 1056 layer-loads to ~48 x waves and the serialized host handoffs. Bytes do not drop much (cross-chunk cache reuse already gives ~60% hits). Estimate 3-5 s off the 12.3 s cold prefill (unmeasured). Large change in ops::MoE / ExpertStore.
4. **`SPLASH_EXPERT_EXECUTION=overlap` A/B** (env only, no code). Overlaps resident-expert passes with reads. Expected small. Cheap to measure.
5. **More expert residency** (`--expert-memory` or `SPLASH_EXPERT_SLOTS_BY_LAYOUT`). Each +1 slot per block is ~48 slots (~100 MB) and cuts misses. Budget: headroom 2.9 GB, `growth_allowed: false`, 1051 denied reservations. Risky; measure hit-rate sensitivity first.
6. **Keep the prefill arena between turns**. Saves an unmeasured allocation (<200 ms total non-prefill gap). Costs 1.99 GB of headroom. Low priority.
7. **Template check** (cheapest, do first): if follow-up `cached` is far below the prior prompt+output, fix the `content|trim` and reasoning echo mismatch. Reader count is a null result: do not pursue.

## Open items

- 3 unexplained commands (22 vs 19); follow-up hit rate (run used lrfu, default lru); GPU vs host split of the ~5.3 ms non-read time per layer-load; bit-identity of prefill across chunk splits.
