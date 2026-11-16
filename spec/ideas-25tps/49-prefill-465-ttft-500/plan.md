# plan — spec/ideas-25tps/49

## Code base

Splash engine source: worktree base `~/.kaplumba/dev/wt-harvest` (branch `agent/harvest`:
eb38354 prefill margin env, de2a4f3 footprint-guard false-positive fix, 39b4c0e
SPLASH_LOG_ALLOCS). Create a new worktree `~/.kaplumba/dev/wt-prefill` on branch
`agent/prefill` from `39b4c0e`, own build dir. Production binary: `~/.kaplumba/bin/stack/splash`
(eb38354 build) launched by `~/.kaplumba/bin/splash-chat` (ENGINE_ENV includes
`SPLASH_PREFILL_SLOT_MARGIN=8`, `SPLASH_EXPERT_SLOTS_BY_LAYER=<optimal table>`).

## Current data flow (prefill over streamed experts)

```text
Scheduler (engine/Scheduler.cpp:23,172,435)  splits a prompt into commands of
   prefillGroupRows() rows  = (minSlots − margin) / 10  = (58−8)/10 = 5 rows
Runtime::prefillGroupRows (model/Runtime.cpp:4039), slotLimitedPrefillRows (RuntimeArenas.hpp:111)
   each command runs in prefillPasses() = 48 passes (one per layer, Runtime.cpp:4060, passLayers :1282)
   per layer: route rows → ExpertStore acquires every routed expert into a slot
   (model/ExpertStore.cpp) → moe kernel (metal/kernels/shared/moe*.metal) → next layer
```

The 5-row bound exists because *every* routed expert of the command's rows must be in a slot
at once. Result: a 40-token follow-up = 8–9 commands × 48 serial layer steps; a 5k paste =
1000 commands, each re-reading most experts of each layer (≈ one decode-like SSD round per 5 tokens).

## Target data flow (expert-major)

```text
command = up to kPrefillRows (2048) rows (scratch already sized by kPrefillRows/prefillChunks —
          verify memory of qwen-shared-prefill / prefill-scratch at the new row count; if larger,
          bound rows so footprint does not grow)
per layer:
   1. route all rows (exact router, unchanged)
   2. U = unique experts routed in this layer; order: resident first, then missing
   3. split U into sub-batches of ≤ S experts (S = layer slots − margin), double-buffered:
        read sub-batch k+1 from SSD  ║  GPU: moe kernel over rows routed to sub-batch k
   4. per-row output accumulated in the SAME order the current kernel sums the 10 experts
      (if the current kernel sums in routing-rank order, accumulate per (row, rank) into a
      [rows × 10 × hidden] staging or keep per-row partials and do the final weighted sum in
      rank order after the last sub-batch → bit-identical)
   5. next layer
long paste (R4): above a row threshold, sub-batches may use the whole layer arena (evicting
   decode-resident experts; user approved); afterwards the recycler re-warms normally.
```

Exactness: the hidden-state math per row is unchanged if the final per-row weighted sum keeps
the existing order and dtype. The router, attention and GDN/SSM state updates are unchanged; only
the grouping of rows per command changes. GDN chunked-scan with more rows per command must
already be exact (prefillTokenBudget 2048 path exists for non-streamed models) — verify with the
identity test, do not assume.

## Follow-up TTFT (R5)

Budget for 40 tokens, after expert-major:
```text
48 layers × [route ~0.1 ms + read missing sub-batches + compute]   + sampling + server overhead
```
T0 measures missing bytes for 40-token follow-ups (unique experts/layer minus resident). If
missed bytes / SSD rate > 0.5 s, A2 is physically unreachable without breaking rules → report.
Also measure fixed costs: per-request `qwen-shared-prefill` (389.7 MB) + `qwen4-prefill-scratch`
(101.9 MB) allocations logged each request in server.log (first-touch page zeroing), server-side
tokenization/template, HTTP. Removing allocation must not raise idle footprint (e.g. reuse a
transient buffer already alive at that moment, or allocate lazily only the rows needed).

## Touchpoints

| File | Now | Change |
|------|-----|--------|
| model/RuntimeArenas.hpp:111 `slotLimitedPrefillRows` | rows = (minSlots−margin)/10 | expert-major path returns unbounded rows (env `SPLASH_PREFILL_EXPERT_MAJOR=1` for A/B; default after acceptance) |
| model/Runtime.cpp:4039 `prefillGroupRows` | slot-bounded | as above |
| model/Runtime.cpp encodePrefillGraph (:2289, :3570) / model/Qwen3_6Moe.cpp | one moe dispatch per layer, all experts resident | sub-batched dispatch with read/compute overlap |
| model/ExpertStore.cpp | acquires all routed experts of a command | sub-batch acquire API (acquire set, release set), prefill claims evictable after use |
| metal/kernels/shared/moe*.metal | sums 10 experts per row | per-sub-batch partial output with deterministic final ordering (only if needed for identity) |
| engine/Scheduler.cpp | commands of prefillGroupRows | larger commands |

## Harness

- `bench/ttft_followup.py` (new, from spec 48 `bench/r95.py` / spec 42 `bench/ttft.py`): production
  env, one server per rep, ABAB; turn 1 short, turn 2 a fixed ~40-token follow-up; records server
  "Done · input · cached · TTFT" line, wall from send to first SSE token.
- `bench/paste.py`: 5k and 8k-token distinct pastes (fresh text per rep so no prefix cache hit;
  `cached 0` must show in server log), `--max-new-tokens 1`-equivalent; pp/s = input/prefill wall.
- Identity: greedy (temperature 0) 4 prompts incl. 4-turn chat and a 5k paste, md5 of tokens,
  base vs new; sabotage (e.g. drop one sub-batch's accumulation) must FAIL it.
- SSD bytes: engine stats or `iostat -d -w 1` / `fs_usage` during prefill; GPU busy via
  `KAPLUMBA_GPU_PROFILE`-equivalent Splash trace if present, otherwise command-buffer timestamps.
- Footprint: `/usr/bin/time -l` peak + ProcessFootprintGuard samples.
- Keep caffeinate (`caffeinate -ims`) around runs (spec 48: maintenance sleep caused guard kills).

## Sequencing

T0 baseline/floor → go/no-go per target → T1 sub-batch acquire API → T2 expert-major kernel
dispatch + identity → T3 overlap → T4 lift row bound / scheduler → T5 long-paste arena takeover →
T6 follow-up fixed costs → T7 ABAB + footprint → T8 deploy.

## Risks / fallbacks

- GDN state / attention exactness with larger commands: identity test; fall back to the largest
  row count that is identical.
- Scratch memory grows with rows: cap rows by current scratch size (no footprint increase).
- SSD rate for sub-batches lower than decode-measured 4.3–4.8 GB/s: measure; use more reader
  threads / larger queue depth (SsdReaders) — software only.
- If follow-up floor > 500 ms by bytes: report floor; no rule bent.

## Requirement → task map

R1→T0; R2→T1,T2,T4; R3→T3; R4→T5; R5→T6; R6→T2,T7; R7→T7,T8.
