# implementation notes: spec/splash-token-prefetch-table
(append as work proceeds)

## Environment / facts
- Engine worktree: ~/.kaplumba/dev/wt-token-table (branch agent/token-table, repo splash-exact). Build: `cd ~/.kaplumba/dev/wt-token-table && make -j8 build/splash build/splash.metallib` (BUILD is the worktree-local build/). Baseline build from scratch ok.
- Decode cycle = ONE command graph: draft -> verify-input -> embedding -> target forward -> commit. Draft proposals are produced on the GPU; the CPU only knows the cycle's input tokens once the draft finished, i.e. at the earliest host step (block 0 route). Anchor token alone is CPU-known earlier but anchor-only lookup recall is .12 vs .35 for all rows.
- Trace schema: routes record `selected` = rows x (10 routed + 512 shared marker); row_contexts[r] = [request, cycle, 0, position]; decode.jsonl cycle record has `input` (8 tokens), `verified`, `retained`, `accepted`.
- Replay data: scratch copies in ~/.kaplumba/scratch/tt/*.pkl (regenerate with bench/token_table_load.py).
- K1 caveat honoured: trace3/trace1k/run1-req1 are one text; replay reports run1 only as a single-session in-sample reference, headline numbers are from the 192 distinct chat/explanation/coding requests of cache-reduction-live-20261104.

## T2 (table + tests)
- Build/test: `make build/engine-tests/token-expert-table && ./build/engine-tests/token-expert-table <parity scripts>`; scripts from `bench/token_table_script.py out layers entries permille pkl...` (scratch pkl in ~/.kaplumba/scratch/tt). Parity: big (no eviction), 256-entry x 12 layers, 8-entry x 3 layers (heavy eviction) all identical.
- Sabotage run (each rebuilt, then reverted): `>=`->`>` in the threshold: 13 failures; evict newest instead of oldest: 13; halving disabled: 12 (unit test line 64); replacing the wrong pair at the 12-pair cap: 12. Restored copy passes.
- Table entry = 36 B (token u32, stamp u32, 12 x u16 pairs, n u8). 3 layers x 1024 entries = 108 KB; 8 layers 288 KB.
- The 4-way/12-pair/halving C++ table is a bit worse than the idealised unbounded Python dict (chat L0-2 recall .325 vs .347); replay-gate.txt now uses the twin.

## T3-T6 (engine integration), commit 26ed7da in wt-token-table
- Flag `SPLASH_EXPERT_TOKEN_TABLE=<K blocks>` (+ `_ENTRIES` 1024, `_PERMILLE` 600, `_LIMIT` 10 = cap of experts per covered block incl. router prediction). Off by default: `tokenTable` null, every new branch guarded.
- Plumbing: `MoeBuffers.inputTokens` (DecodeTensor::InputTokens slice, set from Runtime::encodeTargetVerifyBatchForward -> QwenTargetVerifyBuffers.inputTokens -> MoE::add in both QwenTarget and Qwen4ExpTarget; the Flash-Next model uses Qwen4ExpTarget). `PartTiles` carries `scratch.selectedExperts` and the tokens. Row r of the MoE input == tokens[r]; live rows = row%8 < verifyRows[lane].
- Learning is done in `Impl::tokenTableObserve` at round 0 of each covered block's decode load: scores the table (predicted vs routed vs missed) BEFORE learning that cycle, then learns every live row (accepted or not).
- Use: `tokenTableSeed` puts table experts first in the next-block candidate list, both in the `early` path and the post-stage path (router one-layer prediction fills after). Block 0: new virtual `MoeExpertStream::addCycleStart` -> plain `graph.host` step right after HyperConnection::addInit (Qwen4ExpTarget::addVerify) -> `tokenCycleStart` reads the input tokens, plans block 0 from the table, startAheadLocked. The old recentRouted block-0 rule is disabled while the flag is on.
- /status gets `streamed_experts.token_table` (bytes, evictions, per-layer cycles / predicted / predicted_routed / routed / routed_predicted / missed / missed_predicted / issued / issued_routed).
- Gotcha: `/status` read right after a request is stale for a few seconds in this harness; tt_ab.py sleeps 8 s first.
- Gotcha: another agent's engine runs often; tt_ab.py now waits for `pgrep -x splash` to be empty (the lockf in front of the server still serializes).
- Gotcha: engine stderr does not reach server.log; debug via a file.
- First live check (256 tokens, cold table, wt-token-table build 26ed7da, flag 3): L0 predicted 950 (precision .84), recall of misses .19; L1 .60/.10; L2 .67/.10; table 110,604 bytes. Cold start explains the low recall (replay at 256 tokens is similar).
- engine-tests `expert-store` could not be run: "missing Metal function: moe_expert_gguf_sg" with build/splash.metallib (not investigated; not caused by this change as the test never enables the flag).
